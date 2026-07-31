"""
Imitation learning (behavior cloning) pretraining for the GNN policy.

Warm-starts the GNN policy by imitating KSP-FF decisions:
1. Runs KSP-FF across many episodes at various loads
2. Records (graph_state, expert_action) pairs
3. Trains the policy head with cross-entropy loss to reproduce KSP-FF
4. Saves checkpoint for PPO fine-tuning

This gives the agent a much better initialization than random weights:
- It starts "at least as good as KSP-FF"
- PPO then fine-tunes to find improvements on top

References:
- Standard behavior cloning / DAgger paradigm
- Similar to warm-starting in Chen et al. (DeepRMSA)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Optional
from tqdm import tqdm
import os
import json
import argparse

from env.rwa_env import RWAEnv
from models.policy_network import PolicyNetwork
from baselines.ksp_ff import KSPFirstFit


class ImitationDataset:
    """Dataset of (state, expert_action) pairs from KSP-FF."""

    def __init__(self):
        self.edge_indices = []
        self.edge_attrs = []
        self.num_nodes_list = []
        self.candidate_paths_list = []
        self.path_lengths_list = []
        self.path_masks_list = []
        self.expert_actions = []

    def add(self, edge_index, edge_attr, num_nodes,
            candidate_path_edge_ids, path_lengths, path_masks, action):
        self.edge_indices.append(edge_index)
        self.edge_attrs.append(edge_attr)
        self.num_nodes_list.append(num_nodes)
        self.candidate_paths_list.append(candidate_path_edge_ids)
        self.path_lengths_list.append(path_lengths)
        self.path_masks_list.append(path_masks)
        self.expert_actions.append(action)

    @property
    def size(self):
        return len(self.expert_actions)

    def shuffle(self, rng=None):
        """Shuffle the dataset in place."""
        if rng is None:
            rng = np.random.default_rng()
        indices = rng.permutation(self.size)
        self.edge_indices = [self.edge_indices[i] for i in indices]
        self.edge_attrs = [self.edge_attrs[i] for i in indices]
        self.num_nodes_list = [self.num_nodes_list[i] for i in indices]
        self.candidate_paths_list = [self.candidate_paths_list[i] for i in indices]
        self.path_lengths_list = [self.path_lengths_list[i] for i in indices]
        self.path_masks_list = [self.path_masks_list[i] for i in indices]
        self.expert_actions = [self.expert_actions[i] for i in indices]


def collect_expert_data(
    topology_name: str = "nsfnet",
    num_wavelengths: int = 8,
    k_paths: int = 3,
    load_values: list = None,
    episodes_per_load: int = 5,
    episode_length: int = 500,
    seed: int = 42,
) -> ImitationDataset:
    """Collect expert demonstrations from KSP-FF policy.

    Runs the KSP-FF baseline across multiple load levels and records
    every (state, action) pair where the expert chose a valid path
    (i.e., did not block). We only learn from successful routing
    decisions to give the policy a clear signal.

    Args:
        topology_name: Network topology
        num_wavelengths: Wavelengths per link
        k_paths: Candidate paths
        load_values: Load levels to collect data from
        episodes_per_load: Episodes per load level
        episode_length: Requests per episode
        seed: Random seed

    Returns:
        ImitationDataset with expert demonstrations
    """
    if load_values is None:
        load_values = [20, 40, 60, 80, 100, 120]

    dataset = ImitationDataset()

    env = RWAEnv(
        topology_name=topology_name,
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        load=load_values[0],
        episode_length=episode_length,
        seed=seed,
    )

    baseline = KSPFirstFit(env)

    total_steps = 0
    accepted_steps = 0

    print(f"Collecting expert data from KSP-FF...")
    print(f"  Topology: {topology_name}, W={num_wavelengths}, K={k_paths}")
    print(f"  Loads: {load_values}, {episodes_per_load} episodes each")

    for load in load_values:
        for ep in range(episodes_per_load):
            ep_seed = seed + ep + int(load * 100)
            obs, info = env.reset(seed=ep_seed, options={"load": load})
            done = False

            while not done:
                # Get expert action
                expert_action = baseline.select_action(obs)

                # Only record if expert chose a valid path (not blocking)
                if expert_action < k_paths and obs["path_masks"][expert_action]:
                    # Get GNN-format state
                    state = env.get_network_state_for_gnn()
                    edge_index = torch.tensor(
                        state["edge_index"], dtype=torch.long
                    )
                    edge_attr = torch.tensor(
                        state["edge_attr"], dtype=torch.float32
                    )
                    num_nodes = state["num_nodes"]
                    candidate_path_edge_ids = state["candidate_path_edge_ids"]
                    path_lengths = torch.tensor(
                        obs["path_lengths"], dtype=torch.float32
                    )
                    path_masks = torch.tensor(
                        obs["path_masks"], dtype=torch.float32
                    )

                    dataset.add(
                        edge_index, edge_attr, num_nodes,
                        candidate_path_edge_ids, path_lengths, path_masks,
                        expert_action,
                    )
                    accepted_steps += 1

                obs, reward, terminated, truncated, info = env.step(expert_action)
                done = terminated or truncated
                total_steps += 1

    print(f"  Total steps: {total_steps}")
    print(f"  Accepted (training) samples: {accepted_steps}")
    print(f"  Acceptance rate: {accepted_steps / total_steps:.2%}")
    print(f"  Dataset size: {dataset.size}")

    return dataset


def train_imitation(
    dataset: ImitationDataset,
    policy: PolicyNetwork,
    num_epochs: int = 20,
    lr: float = 1e-3,
    val_split: float = 0.1,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    """Train policy via behavior cloning on expert data.

    Uses cross-entropy loss between the policy's action distribution
    and the expert's deterministic action choice.

    Args:
        dataset: Collected expert demonstrations
        policy: PolicyNetwork to train
        num_epochs: Training epochs over the dataset
        lr: Learning rate
        val_split: Fraction of data for validation
        device: Compute device
        verbose: Print progress

    Returns:
        Training history dictionary
    """
    policy = policy.to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=lr * 0.01
    )

    # Split into train/val
    n = dataset.size
    n_val = int(n * val_split)
    n_train = n - n_val

    # Shuffle before split
    dataset.shuffle(rng=np.random.default_rng(42))

    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    if verbose:
        print(f"\nImitation Learning Training")
        print(f"  Dataset: {n} samples ({n_train} train, {n_val} val)")
        print(f"  Epochs: {num_epochs}, LR: {lr}")
        print(f"  Policy params: {sum(p.numel() for p in policy.parameters()):,}")
        print("-" * 50)

    for epoch in range(1, num_epochs + 1):
        # --- Training ---
        policy.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # Shuffle training portion each epoch
        train_indices = np.random.permutation(n_train)

        for idx in train_indices:
            edge_index = dataset.edge_indices[idx].to(device)
            edge_attr = dataset.edge_attrs[idx].to(device)
            num_nodes = dataset.num_nodes_list[idx]
            candidate_paths = dataset.candidate_paths_list[idx]
            path_lengths = dataset.path_lengths_list[idx].to(device)
            path_masks = dataset.path_masks_list[idx].to(device)
            target_action = dataset.expert_actions[idx]

            # Forward pass
            action_dist, _ = policy.forward(
                edge_index, edge_attr, num_nodes,
                candidate_paths, path_lengths, path_masks
            )

            # Cross-entropy loss (negative log-likelihood of expert action)
            target_tensor = torch.tensor(target_action, device=device)
            log_prob = action_dist.log_prob(target_tensor)
            loss = -log_prob  # Minimize negative log-likelihood

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            predicted = action_dist.probs.argmax().item()
            train_correct += int(predicted == target_action)
            train_total += 1

        scheduler.step()

        avg_train_loss = train_loss / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # --- Validation ---
        policy.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for idx in range(n_train, n):
                edge_index = dataset.edge_indices[idx].to(device)
                edge_attr = dataset.edge_attrs[idx].to(device)
                num_nodes = dataset.num_nodes_list[idx]
                candidate_paths = dataset.candidate_paths_list[idx]
                path_lengths = dataset.path_lengths_list[idx].to(device)
                path_masks = dataset.path_masks_list[idx].to(device)
                target_action = dataset.expert_actions[idx]

                action_dist, _ = policy.forward(
                    edge_index, edge_attr, num_nodes,
                    candidate_paths, path_lengths, path_masks
                )

                target_tensor = torch.tensor(target_action, device=device)
                log_prob = action_dist.log_prob(target_tensor)
                val_loss += (-log_prob).item()

                predicted = action_dist.probs.argmax().item()
                val_correct += int(predicted == target_action)
                val_total += 1

        avg_val_loss = val_loss / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_accuracy"].append(val_acc)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"  Epoch {epoch:3d} | "
                f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.3f} | "
                f"Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.3f}"
            )

    if verbose:
        print("-" * 50)
        print(f"  Final train accuracy: {history['train_accuracy'][-1]:.3f}")
        print(f"  Final val accuracy: {history['val_accuracy'][-1]:.3f}")

    return history


def pretrain_and_save(
    topology_name: str = "nsfnet",
    num_wavelengths: int = 8,
    k_paths: int = 3,
    hidden_dim: int = 64,
    embedding_dim: int = 32,
    num_gnn_layers: int = 3,
    load_values: list = None,
    episodes_per_load: int = 10,
    episode_length: int = 500,
    num_epochs: int = 20,
    lr: float = 1e-3,
    seed: int = 42,
    save_dir: str = "checkpoints",
    device: str = "cpu",
) -> PolicyNetwork:
    """Full imitation pretraining pipeline.

    1. Collect expert data from KSP-FF
    2. Train policy via behavior cloning
    3. Save pretrained checkpoint

    Returns the pretrained policy.
    """
    if load_values is None:
        load_values = [20, 40, 60, 80, 100, 120]

    os.makedirs(save_dir, exist_ok=True)

    # Step 1: Collect expert data
    dataset = collect_expert_data(
        topology_name=topology_name,
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        load_values=load_values,
        episodes_per_load=episodes_per_load,
        episode_length=episode_length,
        seed=seed,
    )

    # Step 2: Create and train policy
    policy = PolicyNetwork(
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        num_gnn_layers=num_gnn_layers,
    )

    history = train_imitation(
        dataset=dataset,
        policy=policy,
        num_epochs=num_epochs,
        lr=lr,
        device=device,
    )

    # Step 3: Save checkpoint
    save_path = os.path.join(save_dir, "imitation_pretrained.pt")
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "imitation_history": history,
        "config": {
            "topology_name": topology_name,
            "num_wavelengths": num_wavelengths,
            "k_paths": k_paths,
            "hidden_dim": hidden_dim,
            "embedding_dim": embedding_dim,
            "num_gnn_layers": num_gnn_layers,
            "load_values": load_values,
            "episodes_per_load": episodes_per_load,
            "num_epochs": num_epochs,
            "dataset_size": dataset.size,
            "final_train_acc": history["train_accuracy"][-1],
            "final_val_acc": history["val_accuracy"][-1],
        },
    }, save_path)

    print(f"\nSaved pretrained checkpoint: {save_path}")
    print(f"  Use with: python3 train.py --warmstart {save_path}")

    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pretrain GNN policy via imitation learning from KSP-FF"
    )
    parser.add_argument("--topology", type=str, default="nsfnet")
    parser.add_argument("--wavelengths", type=int, default=8)
    parser.add_argument("--k-paths", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--episodes-per-load", type=int, default=10)
    parser.add_argument("--episode-length", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loads", type=float, nargs="+",
                        default=[20, 40, 60, 80, 100, 120])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    pretrain_and_save(
        topology_name=args.topology,
        num_wavelengths=args.wavelengths,
        k_paths=args.k_paths,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        num_gnn_layers=args.gnn_layers,
        load_values=args.loads,
        episodes_per_load=args.episodes_per_load,
        episode_length=args.episode_length,
        num_epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        save_dir=args.save_dir,
        device=args.device,
    )
