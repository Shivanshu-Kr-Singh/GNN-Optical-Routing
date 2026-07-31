"""
PPO training loop for the GNN-based RWA agent.

Proximal Policy Optimization (PPO) with:
- Clipped surrogate objective
- Generalized Advantage Estimation (GAE)
- Entropy bonus for exploration
- Separate policy (actor) and value (critic) losses

References:
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
- Xu et al.: GCN + actor-critic for RMSA (same training paradigm)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
from typing import Optional
from tqdm import tqdm
import os
import json
import time

from env.rwa_env import RWAEnv
from models.policy_network import PolicyNetwork


class RolloutBuffer:
    """Storage for PPO rollout data (on-policy transitions).

    Stores transitions collected during environment interaction,
    then computes advantages and returns for the PPO update.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        """Reset buffer for new rollout."""
        self.states = []          # Raw state dicts from env
        self.actions = []         # Selected actions
        self.log_probs = []       # Log probs at time of action
        self.rewards = []         # Shaped rewards (used for advantage/return computation)
        self.raw_rewards = []     # Raw env rewards (for logging/sanity-checking)
        self.values = []          # Value estimates
        self.dones = []           # Episode termination flags
        self.entropies = []       # Policy entropies

        # GNN-specific state components (stored for replay)
        self.edge_indices = []
        self.edge_attrs = []
        self.num_nodes_list = []
        self.candidate_paths_list = []
        self.path_lengths_list = []
        self.path_masks_list = []

    def add(
        self,
        edge_index, edge_attr, num_nodes,
        candidate_path_edge_ids, path_lengths, path_masks,
        action, log_prob, reward, raw_reward, value, done, entropy,
    ):
        """Store a single transition."""
        self.edge_indices.append(edge_index)
        self.edge_attrs.append(edge_attr)
        self.num_nodes_list.append(num_nodes)
        self.candidate_paths_list.append(candidate_path_edge_ids)
        self.path_lengths_list.append(path_lengths)
        self.path_masks_list.append(path_masks)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.raw_rewards.append(raw_reward)
        self.values.append(value)
        self.dones.append(done)
        self.entropies.append(entropy)

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        """Compute GAE advantages and discounted returns.

        Args:
            last_value: Value estimate for the state after the last transition
            gamma: Discount factor
            gae_lambda: GAE lambda for bias-variance tradeoff
        """
        n = len(self.rewards)
        self.advantages = np.zeros(n, dtype=np.float32)
        self.returns = np.zeros(n, dtype=np.float32)

        # GAE computation (backwards)
        gae = 0.0
        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
                next_non_terminal = 1.0 - float(self.dones[t])
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - float(self.dones[t])

            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + np.array(self.values, dtype=np.float32)

        # Normalize advantages
        adv_mean = self.advantages.mean()
        adv_std = self.advantages.std() + 1e-8
        self.advantages = (self.advantages - adv_mean) / adv_std

    @property
    def size(self) -> int:
        return len(self.rewards)


class PPOTrainer:
    """PPO trainer for the GNN-based RWA agent.

    Args:
        env: RWA environment
        policy: PolicyNetwork instance
        lr: Learning rate
        gamma: Discount factor
        gae_lambda: GAE lambda
        clip_epsilon: PPO clipping parameter
        entropy_coeff: Entropy bonus coefficient
        value_coeff: Value loss coefficient
        max_grad_norm: Gradient clipping norm
        num_epochs: PPO epochs per rollout
        rollout_length: Steps per rollout before update
        device: Torch device
    """

    def __init__(
        self,
        env: RWAEnv,
        policy: PolicyNetwork,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        num_epochs: int = 4,
        rollout_length: int = 256,
        shaping_coef: float = 0.1,
        load_curriculum: bool = False,
        curriculum_loads: Optional[list] = None,
        device: str = "cpu",
    ):
        self.env = env
        self.policy = policy.to(device)
        self.device = device

        # PPO hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs
        self.rollout_length = rollout_length

        # Reward shaping coefficient
        # shaped_reward = 1.0 - shaping_coef * (chosen_path_len / max_candidate_len)
        # Only applied to accepted requests; blocked requests stay at 0.0
        self.shaping_coef = shaping_coef

        # Load curriculum: sample load from evaluation range each episode
        self.load_curriculum = load_curriculum
        self.curriculum_loads = curriculum_loads or [20, 40, 60, 80, 100, 120]

        # Optimizer
        self.optimizer = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=50, gamma=0.95
        )

        # Rollout buffer
        self.buffer = RolloutBuffer()

        # Logging
        self.episode_rewards = deque(maxlen=100)
        self.episode_blocking = deque(maxlen=100)
        self.training_log = []

    def _get_gnn_state(self):
        """Extract GNN-compatible state from the environment."""
        state = self.env.get_network_state_for_gnn()

        edge_index = torch.tensor(
            state["edge_index"], dtype=torch.long, device=self.device
        )
        edge_attr = torch.tensor(
            state["edge_attr"], dtype=torch.float32, device=self.device
        )
        num_nodes = state["num_nodes"]
        candidate_path_edge_ids = state["candidate_path_edge_ids"]

        # Get path lengths and masks from env observation
        obs = self.env._get_observation()
        path_lengths = torch.tensor(
            obs["path_lengths"], dtype=torch.float32, device=self.device
        )
        path_masks = torch.tensor(
            obs["path_masks"], dtype=torch.float32, device=self.device
        )

        return edge_index, edge_attr, num_nodes, candidate_path_edge_ids, path_lengths, path_masks

    def collect_rollout(self) -> dict:
        """Collect a rollout of transitions by interacting with the environment.

        Applies reward shaping: for accepted requests, the shaped reward is
        1.0 - shaping_coef * (chosen_path_length / max_candidate_path_length).
        This gives a dense signal preferring shorter, more resource-efficient paths.
        Blocked requests remain at 0.0.

        Returns:
            Dictionary with rollout statistics
        """
        self.buffer.clear()
        self.policy.eval()

        episode_reward = 0.0
        steps_in_episode = 0

        # Make sure we have a fresh episode if needed
        if not hasattr(self, '_obs') or self._obs is None:
            reset_options = self._get_curriculum_options()
            self._obs, self._info = self.env.reset(options=reset_options)
            self._episode_reward = 0.0
            self._episode_steps = 0

        with torch.no_grad():
            for _ in range(self.rollout_length):
                # Get GNN state
                (edge_index, edge_attr, num_nodes,
                 candidate_path_edge_ids, path_lengths, path_masks) = self._get_gnn_state()

                # Select action
                action, log_prob, value, entropy = self.policy.act(
                    edge_index, edge_attr, num_nodes,
                    candidate_path_edge_ids, path_lengths, path_masks
                )

                # Step environment
                obs, raw_reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                # --- Reward shaping ---
                # Only shape accepted requests (raw_reward == 1.0)
                if raw_reward == 1.0 and self.shaping_coef > 0:
                    # Get path lengths of candidates from the observation we had
                    pl = path_lengths.cpu().numpy()
                    max_pl = pl.max() if pl.max() > 0 else 1.0
                    # The action selects a candidate path index
                    if action < len(pl) and max_pl > 0:
                        chosen_pl = pl[action]
                        shaped_reward = 1.0 - self.shaping_coef * (chosen_pl / max_pl)
                    else:
                        shaped_reward = 1.0
                else:
                    shaped_reward = raw_reward  # 0.0 for blocked

                # Store transition (shaped reward for PPO, raw for logging)
                self.buffer.add(
                    edge_index.cpu(), edge_attr.cpu(), num_nodes,
                    candidate_path_edge_ids, path_lengths.cpu(), path_masks.cpu(),
                    action, log_prob.item(), shaped_reward, raw_reward,
                    value.item(), done, entropy.item(),
                )

                self._episode_reward += raw_reward
                self._episode_steps += 1

                if done:
                    self.episode_rewards.append(self._episode_reward)
                    self.episode_blocking.append(info["blocking_probability"])
                    # Reset with curriculum load sampling
                    reset_options = self._get_curriculum_options()
                    self._obs, self._info = self.env.reset(options=reset_options)
                    self._episode_reward = 0.0
                    self._episode_steps = 0
                else:
                    self._obs = obs

        # Compute last value for GAE
        with torch.no_grad():
            (edge_index, edge_attr, num_nodes,
             candidate_path_edge_ids, path_lengths, path_masks) = self._get_gnn_state()
            _, _, last_value, _ = self.policy.act(
                edge_index, edge_attr, num_nodes,
                candidate_path_edge_ids, path_lengths, path_masks
            )

        # Compute advantages
        self.buffer.compute_returns_and_advantages(
            last_value, self.gamma, self.gae_lambda
        )

        stats = {
            "mean_reward": np.mean(self.buffer.raw_rewards),
            "mean_shaped_reward": np.mean(self.buffer.rewards),
            "mean_entropy": np.mean(self.buffer.entropies),
        }
        return stats

    def _get_curriculum_options(self) -> Optional[dict]:
        """Get episode reset options with curriculum load sampling.

        If load curriculum is enabled, samples a random load from the
        evaluation range. Otherwise returns None (uses env default).
        """
        if self.load_curriculum:
            sampled_load = float(np.random.choice(self.curriculum_loads))
            return {"load": sampled_load}
        return None

    def update(self) -> dict:
        """Perform PPO update using collected rollout data.

        Returns:
            Dictionary with loss statistics
        """
        self.policy.train()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        total_loss = 0.0
        num_updates = 0

        for epoch in range(self.num_epochs):
            # Iterate over all transitions in the buffer
            for idx in range(self.buffer.size):
                # Reconstruct state tensors
                edge_index = self.buffer.edge_indices[idx].to(self.device)
                edge_attr = self.buffer.edge_attrs[idx].to(self.device)
                num_nodes = self.buffer.num_nodes_list[idx]
                candidate_paths = self.buffer.candidate_paths_list[idx]
                path_lengths = self.buffer.path_lengths_list[idx].to(self.device)
                path_masks = self.buffer.path_masks_list[idx].to(self.device)

                action = torch.tensor(
                    self.buffer.actions[idx], device=self.device
                )
                old_log_prob = self.buffer.log_probs[idx]
                advantage = torch.tensor(
                    self.buffer.advantages[idx], device=self.device
                )
                target_return = torch.tensor(
                    self.buffer.returns[idx], device=self.device
                )

                # Evaluate action under current policy
                new_log_prob, value, entropy = self.policy.evaluate_action(
                    edge_index, edge_attr, num_nodes,
                    candidate_paths, path_lengths, path_masks, action
                )

                # PPO clipped surrogate loss
                ratio = torch.exp(new_log_prob - old_log_prob)
                surr1 = ratio * advantage
                surr2 = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * advantage
                policy_loss = -torch.min(surr1, surr2)

                # Value loss (MSE)
                value_loss = F.mse_loss(value, target_return)

                # Entropy bonus (negative because we maximize entropy)
                entropy_loss = -entropy

                # Combined loss
                loss = (
                    policy_loss
                    + self.value_coeff * value_loss
                    + self.entropy_coeff * entropy_loss
                )

                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                total_loss += loss.item()
                num_updates += 1

        # Step scheduler
        self.scheduler.step()

        n = max(num_updates, 1)
        stats = {
            "policy_loss": total_policy_loss / n,
            "value_loss": total_value_loss / n,
            "entropy_loss": total_entropy_loss / n,
            "total_loss": total_loss / n,
        }
        return stats

    def train(
        self,
        num_iterations: int = 200,
        log_interval: int = 10,
        save_interval: int = 50,
        save_dir: str = "checkpoints",
        verbose: bool = True,
    ) -> dict:
        """Main training loop.

        Args:
            num_iterations: Number of rollout-update cycles
            log_interval: Print stats every N iterations
            save_interval: Save checkpoint every N iterations
            save_dir: Directory for model checkpoints
            verbose: Print training progress

        Returns:
            Training history dictionary
        """
        os.makedirs(save_dir, exist_ok=True)

        # Initialize episode
        self._obs, self._info = self.env.reset()
        self._episode_reward = 0.0
        self._episode_steps = 0

        history = {
            "iterations": [],
            "mean_reward": [],
            "mean_blocking": [],
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
        }

        if verbose:
            print(f"PPO Training | {self.env}")
            print(f"  Rollout length: {self.rollout_length}")
            print(f"  PPO epochs: {self.num_epochs}")
            print(f"  Total iterations: {num_iterations}")
            print(f"  Device: {self.device}")
            print(f"  Policy params: {sum(p.numel() for p in self.policy.parameters()):,}")
            print(f"  Reward shaping coef: {self.shaping_coef}")
            print(f"  Load curriculum: {self.load_curriculum}")
            if self.load_curriculum:
                print(f"  Curriculum loads: {self.curriculum_loads}")
            print("-" * 60)

        start_time = time.time()

        for iteration in tqdm(range(1, num_iterations + 1), disable=not verbose):
            # Collect rollout
            rollout_stats = self.collect_rollout()

            # PPO update
            update_stats = self.update()

            # Log statistics
            mean_reward = (
                np.mean(self.episode_rewards) if self.episode_rewards else 0.0
            )
            mean_blocking = (
                np.mean(self.episode_blocking) if self.episode_blocking else 0.0
            )

            history["iterations"].append(iteration)
            history["mean_reward"].append(mean_reward)
            history["mean_blocking"].append(mean_blocking)
            history["policy_loss"].append(update_stats["policy_loss"])
            history["value_loss"].append(update_stats["value_loss"])
            history["entropy"].append(-update_stats["entropy_loss"])

            if verbose and iteration % log_interval == 0:
                elapsed = time.time() - start_time
                print(
                    f"  Iter {iteration:4d} | "
                    f"Reward: {mean_reward:.2f} | "
                    f"BP: {mean_blocking:.4f} | "
                    f"P_loss: {update_stats['policy_loss']:.4f} | "
                    f"V_loss: {update_stats['value_loss']:.4f} | "
                    f"Entropy: {-update_stats['entropy_loss']:.3f} | "
                    f"Time: {elapsed:.0f}s"
                )

            # Save checkpoint
            if iteration % save_interval == 0:
                self.save_checkpoint(
                    os.path.join(save_dir, f"policy_iter_{iteration}.pt"),
                    iteration, history
                )

        # Final save
        self.save_checkpoint(
            os.path.join(save_dir, "policy_final.pt"),
            num_iterations, history
        )

        if verbose:
            total_time = time.time() - start_time
            print("-" * 60)
            print(f"Training complete in {total_time:.1f}s")
            print(f"  Final mean reward: {mean_reward:.2f}")
            print(f"  Final blocking prob: {mean_blocking:.4f}")

        return history

    def save_checkpoint(self, path: str, iteration: int, history: dict):
        """Save model checkpoint."""
        torch.save({
            "iteration": iteration,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": history,
            "config": {
                "num_wavelengths": self.env.num_wavelengths,
                "k_paths": self.env.k_paths,
                "load": self.env.load,
                "topology": self.env.topology.name,
            },
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint.get("iteration", 0), checkpoint.get("history", {})


def train_gnn_agent(
    topology_name: str = "nsfnet",
    num_wavelengths: int = 8,
    k_paths: int = 3,
    load: float = 60.0,
    episode_length: int = 500,
    num_iterations: int = 200,
    rollout_length: int = 128,
    lr: float = 3e-4,
    hidden_dim: int = 64,
    embedding_dim: int = 32,
    num_gnn_layers: int = 3,
    shaping_coef: float = 0.1,
    load_curriculum: bool = True,
    curriculum_loads: Optional[list] = None,
    warmstart_path: Optional[str] = None,
    seed: int = 42,
    save_dir: str = "checkpoints",
    device: str = "cpu",
):
    """Train the GNN-based RWA agent with PPO.

    Args:
        topology_name: Network topology
        num_wavelengths: Wavelengths per link
        k_paths: Candidate paths per request
        load: Default training traffic load (Erlangs); overridden if curriculum enabled
        episode_length: Requests per episode
        num_iterations: PPO iterations
        rollout_length: Steps per rollout
        lr: Learning rate
        hidden_dim: GNN hidden dimension
        embedding_dim: Edge embedding dimension
        num_gnn_layers: GNN layers
        shaping_coef: Reward shaping coefficient (0 = no shaping)
        load_curriculum: Whether to sample load from evaluation range each episode
        curriculum_loads: Load levels to sample from (default: [20,40,60,80,100,120])
        warmstart_path: Path to a pretrained checkpoint to warm-start from
        seed: Random seed
        save_dir: Checkpoint directory
        device: 'cpu' or 'cuda'

    Returns:
        Trained policy and training history
    """
    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create environment
    env = RWAEnv(
        topology_name=topology_name,
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        load=load,
        episode_length=episode_length,
        seed=seed,
    )

    # Create policy network
    policy = PolicyNetwork(
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        num_gnn_layers=num_gnn_layers,
    )

    # Load warm-start checkpoint if provided (e.g., from imitation pretraining)
    if warmstart_path and os.path.exists(warmstart_path):
        checkpoint = torch.load(warmstart_path, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint["policy_state_dict"])
        print(f"Warm-started from: {warmstart_path}")

    # Create trainer
    trainer = PPOTrainer(
        env=env,
        policy=policy,
        lr=lr,
        rollout_length=rollout_length,
        shaping_coef=shaping_coef,
        load_curriculum=load_curriculum,
        curriculum_loads=curriculum_loads,
        device=device,
    )

    # Train
    history = trainer.train(
        num_iterations=num_iterations,
        save_dir=save_dir,
    )

    # Save training config
    config = {
        "topology_name": topology_name,
        "num_wavelengths": num_wavelengths,
        "k_paths": k_paths,
        "load": load,
        "episode_length": episode_length,
        "num_iterations": num_iterations,
        "rollout_length": rollout_length,
        "lr": lr,
        "hidden_dim": hidden_dim,
        "embedding_dim": embedding_dim,
        "num_gnn_layers": num_gnn_layers,
        "shaping_coef": shaping_coef,
        "load_curriculum": load_curriculum,
        "curriculum_loads": curriculum_loads or [20, 40, 60, 80, 100, 120],
        "warmstart_path": warmstart_path,
        "seed": seed,
    }
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    return policy, history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train GNN-based RWA agent with PPO")
    parser.add_argument("--topology", type=str, default="nsfnet")
    parser.add_argument("--wavelengths", type=int, default=8)
    parser.add_argument("--k-paths", type=int, default=3)
    parser.add_argument("--load", type=float, default=60.0)
    parser.add_argument("--episode-length", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rollout-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--shaping-coef", type=float, default=0.1,
                        help="Reward shaping coefficient (0=no shaping, 0.1=default)")
    parser.add_argument("--no-curriculum", action="store_true",
                        help="Disable load curriculum (train at fixed --load only)")
    parser.add_argument("--curriculum-loads", type=float, nargs="+",
                        default=[20, 40, 60, 80, 100, 120],
                        help="Load levels for curriculum sampling")
    parser.add_argument("--warmstart", type=str, default=None,
                        help="Path to pretrained checkpoint for warm-start")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    policy, history = train_gnn_agent(
        topology_name=args.topology,
        num_wavelengths=args.wavelengths,
        k_paths=args.k_paths,
        load=args.load,
        episode_length=args.episode_length,
        num_iterations=args.iterations,
        rollout_length=args.rollout_length,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        num_gnn_layers=args.gnn_layers,
        shaping_coef=args.shaping_coef,
        load_curriculum=not args.no_curriculum,
        curriculum_loads=args.curriculum_loads,
        warmstart_path=args.warmstart,
        seed=args.seed,
        save_dir=args.save_dir,
        device=args.device,
    )
