"""
Graph Neural Network encoder for optical network state.

Encodes the current network state (per-edge wavelength occupancy, utilization,
link properties) into learned edge embeddings via message passing. These
embeddings are then aggregated along candidate paths by the policy network.

Architecture:
- Edge-conditioned message passing using PyTorch Geometric
- 2-3 layers of GraphSAGE-style convolution operating on edges
- Since RWA state lives on edges (wavelength usage per link), we use a
  line-graph transformation: edges become nodes in the message-passing graph

References:
- Almasan et al.: message-passing GNN for optical routing
- Xu et al.: GCN inside actor-critic for RMSA
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GCNConv, GraphNorm
from torch_geometric.data import Data
from typing import Optional
import numpy as np


class GNNEncoder(nn.Module):
    """Graph Neural Network encoder for optical network edge embeddings.

    Uses a dual approach:
    1. Node-level message passing on the physical topology to capture
       structural information
    2. Edge feature projection to encode wavelength state

    The final edge embeddings combine structural context from neighboring
    nodes with the edge's own wavelength/utilization state.

    Args:
        edge_feature_dim: Dimension of input edge features (W + 2: bitmap + util + length)
        node_feature_dim: Dimension of input node features (degree, identity)
        hidden_dim: Hidden layer dimension for GNN layers
        embedding_dim: Output embedding dimension per edge
        num_gnn_layers: Number of message-passing layers (default: 3)
        dropout: Dropout rate (default: 0.1)
    """

    def __init__(
        self,
        edge_feature_dim: int,
        node_feature_dim: int = 4,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        num_gnn_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.edge_feature_dim = edge_feature_dim
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout

        # Node feature projection (from raw node features to hidden dim)
        self.node_input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
        )

        # GNN message-passing layers (node-level)
        self.gnn_layers = nn.ModuleList()
        self.gnn_norms = nn.ModuleList()
        for i in range(num_gnn_layers):
            self.gnn_layers.append(SAGEConv(hidden_dim, hidden_dim))
            self.gnn_norms.append(GraphNorm(hidden_dim))

        # Edge feature encoder (projects raw edge features to hidden space)
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Combine node context (from endpoints) with edge features
        # For each edge (u,v): concat [node_u_embed, node_v_embed, edge_features]
        self.edge_combiner = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        num_nodes: int,
        node_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: encode network state into edge embeddings.

        Args:
            edge_index: (2, num_directed_edges) edge connectivity
            edge_attr: (num_directed_edges, edge_feature_dim) edge features
            num_nodes: Number of nodes in the graph
            node_features: (num_nodes, node_feature_dim) optional node features.
                          If None, uses degree-based features.

        Returns:
            edge_embeddings: (num_directed_edges, embedding_dim) learned embeddings
        """
        device = edge_attr.device

        # Generate node features if not provided
        if node_features is None:
            node_features = self._compute_node_features(
                edge_index, num_nodes, device
            )

        # Project node features
        x = self.node_input_proj(node_features)  # (num_nodes, hidden_dim)

        # Message passing layers
        for i in range(self.num_gnn_layers):
            x_res = x
            x = self.gnn_layers[i](x, edge_index)
            x = self.gnn_norms[i](x)
            x = F.relu(x)
            x = self.dropout_layer(x)
            x = x + x_res  # Residual connection

        # Encode edge features
        edge_feats = self.edge_encoder(edge_attr)  # (num_edges, hidden_dim)

        # For each directed edge, get endpoint node embeddings
        src_nodes = edge_index[0]  # (num_edges,)
        dst_nodes = edge_index[1]  # (num_edges,)

        src_embeds = x[src_nodes]  # (num_edges, hidden_dim)
        dst_embeds = x[dst_nodes]  # (num_edges, hidden_dim)

        # Combine: [src_embed, dst_embed, edge_features]
        combined = torch.cat([src_embeds, dst_embeds, edge_feats], dim=-1)
        edge_embeddings = self.edge_combiner(combined)  # (num_edges, embedding_dim)

        return edge_embeddings

    def _compute_node_features(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute basic node features from graph structure.

        Features per node:
        - Normalized degree
        - One-hot position bucket (low/medium/high degree)
        - Constant bias

        Args:
            edge_index: Edge connectivity tensor
            num_nodes: Number of nodes
            device: Torch device

        Returns:
            (num_nodes, node_feature_dim) tensor
        """
        # Compute degree for each node
        degree = torch.zeros(num_nodes, device=device)
        src_nodes = edge_index[0]
        for node_idx in range(num_nodes):
            degree[node_idx] = (src_nodes == node_idx).sum().float()

        max_degree = degree.max().clamp(min=1.0)
        norm_degree = degree / max_degree

        # Feature vector: [normalized_degree, is_low_degree, is_high_degree, bias]
        is_low = (degree <= 2).float()
        is_high = (degree >= 4).float()
        bias = torch.ones(num_nodes, device=device)

        node_features = torch.stack([norm_degree, is_low, is_high, bias], dim=-1)
        return node_features

    def encode_path(
        self,
        edge_embeddings: torch.Tensor,
        path_edge_indices: list,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate edge embeddings along a path to produce a path embedding.

        Uses mean pooling over the directed edge embeddings along the path.

        Args:
            edge_embeddings: (num_directed_edges, embedding_dim) all edge embeddings
            path_edge_indices: List of undirected edge IDs along the path
            edge_index: (2, num_directed_edges) for mapping

        Returns:
            path_embedding: (embedding_dim,) aggregated path representation
        """
        if not path_edge_indices:
            return torch.zeros(self.embedding_dim, device=edge_embeddings.device)

        # For undirected edge IDs, we need to find the corresponding directed
        # edge indices. Each undirected edge appears twice (forward and backward).
        # We use the first occurrence (forward direction).
        num_undirected = edge_embeddings.shape[0] // 2

        # Collect embeddings for edges in this path
        # Undirected edge i corresponds to directed edges i and i + num_undirected
        path_embeds = []
        for eid in path_edge_indices:
            # Use the forward direction embedding
            path_embeds.append(edge_embeddings[eid])

        if path_embeds:
            path_tensor = torch.stack(path_embeds)  # (path_len, embedding_dim)
            return path_tensor.mean(dim=0)  # Mean pooling
        else:
            return torch.zeros(self.embedding_dim, device=edge_embeddings.device)


class MLPEncoder(nn.Module):
    """Flat MLP baseline encoder (no graph structure, for ablation).

    Takes hand-crafted path features and produces path embeddings
    without any message passing. Used to demonstrate that the GNN's
    graph-awareness provides value beyond "just using a neural net."

    Args:
        input_dim: Dimension of hand-crafted features per path
        hidden_dim: Hidden layer dimension
        embedding_dim: Output embedding dimension
    """

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, path_features: torch.Tensor) -> torch.Tensor:
        """Encode hand-crafted path features.

        Args:
            path_features: (batch, K, input_dim) or (K, input_dim)
                Features: [path_length_norm, avg_utilization,
                           max_utilization, num_available_wavelengths_norm]

        Returns:
            (batch, K, embedding_dim) or (K, embedding_dim) path embeddings
        """
        return self.network(path_features)


if __name__ == "__main__":
    # Quick test of GNN encoder
    print("Testing GNN Encoder...")

    # Simulate NSFNET-like input
    num_nodes = 14
    num_undirected_edges = 21
    num_directed_edges = 42  # bidirectional
    W = 8
    edge_feature_dim = W + 2  # bitmap + utilization + normalized length

    # Create random edge index (simplified NSFNET-like)
    edge_index = torch.randint(0, num_nodes, (2, num_directed_edges))
    edge_attr = torch.randn(num_directed_edges, edge_feature_dim)

    # Create encoder
    encoder = GNNEncoder(
        edge_feature_dim=edge_feature_dim,
        node_feature_dim=4,
        hidden_dim=64,
        embedding_dim=32,
        num_gnn_layers=3,
    )

    # Forward pass
    edge_embeddings = encoder(edge_index, edge_attr, num_nodes)
    print(f"  Input: edge_index={edge_index.shape}, edge_attr={edge_attr.shape}")
    print(f"  Output: edge_embeddings={edge_embeddings.shape}")
    print(f"  Parameters: {sum(p.numel() for p in encoder.parameters()):,}")

    # Test path encoding
    path_edge_ids = [0, 3, 7]  # Example path with 3 edges
    path_embed = encoder.encode_path(edge_embeddings, path_edge_ids, edge_index)
    print(f"  Path embedding: {path_embed.shape}")

    # Test MLP baseline
    print("\nTesting MLP Encoder (ablation baseline)...")
    mlp = MLPEncoder(input_dim=4, hidden_dim=64, embedding_dim=32)
    path_features = torch.randn(3, 4)  # 3 candidate paths, 4 features each
    mlp_embeds = mlp(path_features)
    print(f"  Input: {path_features.shape}")
    print(f"  Output: {mlp_embeds.shape}")
    print(f"  Parameters: {sum(p.numel() for p in mlp.parameters()):,}")
