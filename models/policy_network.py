"""
Policy and value networks for the GNN-based RWA agent.

The policy network scores K candidate paths using GNN-produced edge embeddings,
outputting a probability distribution over which path to select. The value
network estimates the state value for PPO's advantage estimation.

Architecture:
- GNN encoder produces edge embeddings for the current network state
- Path embeddings are computed by aggregating edge embeddings along each candidate path
- Policy head: path embeddings → scores → masked softmax → action distribution
- Value head: global graph embedding → scalar state value
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Optional
import numpy as np

from .gnn_encoder import GNNEncoder, MLPEncoder


class PolicyNetwork(nn.Module):
    """Actor-Critic policy network with GNN encoder for RWA.

    Combines:
    1. GNN encoder for network state → edge embeddings
    2. Path scoring head (policy/actor)
    3. State value head (value/critic)

    Args:
        num_wavelengths: Number of wavelengths (W) — determines edge feature dim
        k_paths: Number of candidate paths (K)
        hidden_dim: Hidden dimension for GNN and heads
        embedding_dim: Edge/path embedding dimension
        num_gnn_layers: Number of GNN message-passing layers
        dropout: Dropout rate
    """

    def __init__(
        self,
        num_wavelengths: int = 8,
        k_paths: int = 3,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        num_gnn_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_wavelengths = num_wavelengths
        self.k_paths = k_paths
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim

        # Edge feature dim: W (wavelength bitmap) + 1 (utilization) + 1 (norm length)
        edge_feature_dim = num_wavelengths + 2

        # GNN encoder
        self.gnn_encoder = GNNEncoder(
            edge_feature_dim=edge_feature_dim,
            node_feature_dim=4,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            num_gnn_layers=num_gnn_layers,
            dropout=dropout,
        )

        # Policy head: takes path embeddings, outputs score per path
        self.policy_head = nn.Sequential(
            nn.Linear(embedding_dim + 2, hidden_dim),  # +2 for path length & availability
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # Single score per path
        )

        # Value head: takes global graph state, outputs scalar value
        self.value_head = nn.Sequential(
            nn.Linear(embedding_dim + 1, hidden_dim),  # +1 for global utilization
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        num_nodes: int,
        candidate_path_edge_ids: list,
        path_lengths: torch.Tensor,
        path_masks: torch.Tensor,
        node_features: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Forward pass: compute action distribution and state value.

        Args:
            edge_index: (2, num_directed_edges) graph connectivity
            edge_attr: (num_directed_edges, edge_feature_dim) edge features
            num_nodes: Number of nodes
            candidate_path_edge_ids: List of K lists of edge IDs per candidate path
            path_lengths: (K,) normalized path lengths
            path_masks: (K,) boolean mask — 1 if path has available wavelength
            node_features: Optional (num_nodes, 4) node features

        Returns:
            action_dist: Categorical distribution over K paths (+ block action)
            state_value: Scalar state value estimate
        """
        device = edge_attr.device

        # Step 1: GNN encode network state
        edge_embeddings = self.gnn_encoder(
            edge_index, edge_attr, num_nodes, node_features
        )

        # Step 2: Compute path embeddings by aggregating edge embeddings
        path_embeddings = []
        for path_edges in candidate_path_edge_ids:
            path_embed = self.gnn_encoder.encode_path(
                edge_embeddings, path_edges, edge_index
            )
            path_embeddings.append(path_embed)

        # Pad if fewer than K candidates
        while len(path_embeddings) < self.k_paths:
            path_embeddings.append(
                torch.zeros(self.embedding_dim, device=device)
            )

        path_embeddings = torch.stack(path_embeddings)  # (K, embedding_dim)

        # Step 3: Augment path embeddings with extra features
        # Normalize path lengths
        max_len = path_lengths.max().clamp(min=1.0)
        norm_lengths = (path_lengths / max_len).unsqueeze(-1)  # (K, 1)

        # Number of available wavelengths (from mask, as a proxy)
        avail = path_masks.float().unsqueeze(-1)  # (K, 1)

        path_features = torch.cat(
            [path_embeddings, norm_lengths, avail], dim=-1
        )  # (K, embedding_dim + 2)

        # Step 4: Score each path
        path_scores = self.policy_head(path_features).squeeze(-1)  # (K,)

        # Apply mask: set blocked paths to very negative score
        mask_bool = path_masks.bool()
        if not mask_bool.any():
            # All paths blocked — return uniform over block action
            # Add block action score
            all_scores = torch.cat([
                path_scores,
                torch.tensor([0.0], device=device)  # block action
            ])
            # Mask everything except block
            mask_extended = torch.cat([
                torch.zeros(self.k_paths, device=device),
                torch.ones(1, device=device)
            ]).bool()
            masked_scores = all_scores.masked_fill(~mask_extended, -1e9)
        else:
            # Add block action with a learnable penalty (low score)
            block_score = torch.tensor([-2.0], device=device)
            all_scores = torch.cat([path_scores, block_score])

            # Mask unavailable paths
            mask_extended = torch.cat([
                mask_bool.float(),
                torch.ones(1, device=device)  # block is always "available"
            ]).bool()
            masked_scores = all_scores.masked_fill(~mask_extended, -1e9)

        # Softmax → action distribution
        action_dist = Categorical(logits=masked_scores)

        # Step 5: Compute state value from global graph embedding
        global_embed = edge_embeddings.mean(dim=0)  # Mean pool all edge embeds
        global_util = edge_attr[:, self.num_wavelengths].mean().unsqueeze(0)  # Avg util
        value_input = torch.cat([global_embed, global_util])
        state_value = self.value_head(value_input).squeeze(-1)

        return action_dist, state_value

    def act(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        num_nodes: int,
        candidate_path_edge_ids: list,
        path_lengths: torch.Tensor,
        path_masks: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple:
        """Select an action given the current state.

        Args:
            edge_index, edge_attr, num_nodes: Graph state
            candidate_path_edge_ids: Candidate path edge lists
            path_lengths: Path lengths tensor
            path_masks: Path availability mask
            deterministic: If True, select argmax instead of sampling

        Returns:
            action: Selected action index
            log_prob: Log probability of selected action
            value: State value estimate
            entropy: Distribution entropy
        """
        action_dist, value = self.forward(
            edge_index, edge_attr, num_nodes,
            candidate_path_edge_ids, path_lengths, path_masks
        )

        if deterministic:
            action = action_dist.probs.argmax()
        else:
            action = action_dist.sample()

        log_prob = action_dist.log_prob(action)
        entropy = action_dist.entropy()

        return action.item(), log_prob, value, entropy

    def evaluate_action(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        num_nodes: int,
        candidate_path_edge_ids: list,
        path_lengths: torch.Tensor,
        path_masks: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple:
        """Evaluate a previously taken action (for PPO update).

        Args:
            Same as forward() plus:
            action: The action that was taken

        Returns:
            log_prob: Log probability of the action under current policy
            value: Current state value estimate
            entropy: Current distribution entropy
        """
        action_dist, value = self.forward(
            edge_index, edge_attr, num_nodes,
            candidate_path_edge_ids, path_lengths, path_masks
        )

        log_prob = action_dist.log_prob(action)
        entropy = action_dist.entropy()

        return log_prob, value, entropy


class MLPPolicyNetwork(nn.Module):
    """Flat MLP policy network for ablation study.

    Uses hand-crafted features instead of GNN embeddings to demonstrate
    the value of graph-structural awareness in the GNN approach.

    Features per path:
    - Normalized path length
    - Average link utilization along path
    - Maximum link utilization along path
    - Fraction of available wavelengths on the path

    Args:
        k_paths: Number of candidate paths
        feature_dim: Dimension of hand-crafted features per path
        hidden_dim: Hidden layer dimension
    """

    def __init__(
        self,
        k_paths: int = 3,
        feature_dim: int = 4,
        hidden_dim: int = 64,
    ):
        super().__init__()

        self.k_paths = k_paths
        self.feature_dim = feature_dim

        # Policy head
        self.policy_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Value head (takes concatenated features of all paths + global util)
        self.value_net = nn.Sequential(
            nn.Linear(k_paths * feature_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        path_features: torch.Tensor,
        path_masks: torch.Tensor,
        global_utilization: torch.Tensor,
    ) -> tuple:
        """Forward pass.

        Args:
            path_features: (K, feature_dim) hand-crafted features per path
            path_masks: (K,) availability mask
            global_utilization: scalar network utilization

        Returns:
            action_dist: Categorical distribution
            state_value: Scalar value estimate
        """
        device = path_features.device

        # Score each path
        path_scores = self.policy_net(path_features).squeeze(-1)  # (K,)

        # Add block action
        block_score = torch.tensor([-2.0], device=device)
        all_scores = torch.cat([path_scores, block_score])

        # Mask
        mask_extended = torch.cat([
            path_masks.bool().float(),
            torch.ones(1, device=device)
        ]).bool()
        masked_scores = all_scores.masked_fill(~mask_extended, -1e9)

        action_dist = Categorical(logits=masked_scores)

        # Value
        flat_features = path_features.flatten()  # (K * feature_dim,)
        value_input = torch.cat([flat_features, global_utilization.unsqueeze(0)])
        state_value = self.value_net(value_input).squeeze(-1)

        return action_dist, state_value

    def act(
        self,
        path_features: torch.Tensor,
        path_masks: torch.Tensor,
        global_utilization: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple:
        """Select action using MLP policy."""
        action_dist, value = self.forward(
            path_features, path_masks, global_utilization
        )

        if deterministic:
            action = action_dist.probs.argmax()
        else:
            action = action_dist.sample()

        log_prob = action_dist.log_prob(action)
        entropy = action_dist.entropy()

        return action.item(), log_prob, value, entropy


if __name__ == "__main__":
    print("Testing PolicyNetwork...")

    # Simulate inputs
    W = 8
    num_nodes = 14
    num_directed_edges = 42
    K = 3
    edge_feature_dim = W + 2

    edge_index = torch.randint(0, num_nodes, (2, num_directed_edges))
    edge_attr = torch.rand(num_directed_edges, edge_feature_dim)
    candidate_paths = [[0, 3, 7], [1, 5, 10], [2, 8]]  # Edge ID lists
    path_lengths = torch.tensor([1500.0, 2000.0, 1800.0])
    path_masks = torch.tensor([1, 1, 0], dtype=torch.float32)

    policy = PolicyNetwork(
        num_wavelengths=W,
        k_paths=K,
        hidden_dim=64,
        embedding_dim=32,
        num_gnn_layers=3,
    )

    print(f"  Total parameters: {sum(p.numel() for p in policy.parameters()):,}")

    # Test forward
    action_dist, value = policy.forward(
        edge_index, edge_attr, num_nodes,
        candidate_paths, path_lengths, path_masks
    )
    print(f"  Action probs: {action_dist.probs.detach().numpy()}")
    print(f"  State value: {value.item():.4f}")

    # Test act
    action, log_prob, val, entropy = policy.act(
        edge_index, edge_attr, num_nodes,
        candidate_paths, path_lengths, path_masks
    )
    print(f"  Selected action: {action}")
    print(f"  Log prob: {log_prob.item():.4f}")
    print(f"  Entropy: {entropy.item():.4f}")

    # Test MLP ablation
    print("\nTesting MLPPolicyNetwork (ablation)...")
    mlp_policy = MLPPolicyNetwork(k_paths=K, feature_dim=4, hidden_dim=64)
    path_feats = torch.rand(K, 4)
    masks = torch.tensor([1, 1, 0], dtype=torch.float32)
    util = torch.tensor(0.5)

    action_dist_mlp, value_mlp = mlp_policy.forward(path_feats, masks, util)
    print(f"  Action probs: {action_dist_mlp.probs.detach().numpy()}")
    print(f"  Parameters: {sum(p.numel() for p in mlp_policy.parameters()):,}")
