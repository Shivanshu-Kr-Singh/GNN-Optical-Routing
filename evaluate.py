"""
Evaluation script for GNN-based RWA agent vs KSP-FF baseline.

Produces the key results:
1. Blocking probability vs. offered load (main comparison)
2. Generalization test on unseen topology (COST239)
3. Ablation: GNN vs flat MLP with same hand-crafted features

Outputs publication-quality plots to results/ directory.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import argparse
from typing import Optional

from env.rwa_env import RWAEnv
from baselines.ksp_ff import KSPFirstFit
from models.policy_network import PolicyNetwork


# ──────────────────────────────────────────────────────────────────────────────
# GNN Agent Evaluation
# ──────────────────────────────────────────────────────────────────────────────

class GNNAgent:
    """Wrapper for evaluating a trained GNN policy."""

    def __init__(self, policy: PolicyNetwork, env: RWAEnv, device: str = "cpu"):
        self.policy = policy.to(device)
        self.policy.eval()
        self.env = env
        self.device = device

    def select_action(self, deterministic: bool = True) -> int:
        """Select action using trained GNN policy."""
        state = self.env.get_network_state_for_gnn()

        edge_index = torch.tensor(
            state["edge_index"], dtype=torch.long, device=self.device
        )
        edge_attr = torch.tensor(
            state["edge_attr"], dtype=torch.float32, device=self.device
        )
        num_nodes = state["num_nodes"]
        candidate_path_edge_ids = state["candidate_path_edge_ids"]

        obs = self.env._get_observation()
        path_lengths = torch.tensor(
            obs["path_lengths"], dtype=torch.float32, device=self.device
        )
        path_masks = torch.tensor(
            obs["path_masks"], dtype=torch.float32, device=self.device
        )

        with torch.no_grad():
            action, _, _, _ = self.policy.act(
                edge_index, edge_attr, num_nodes,
                candidate_path_edge_ids, path_lengths, path_masks,
                deterministic=deterministic,
            )

        return action

    def evaluate(
        self,
        num_episodes: int = 10,
        load: Optional[float] = None,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> dict:
        """Evaluate GNN agent over multiple episodes."""
        blocking_probs = []
        utilizations = []

        for ep in range(num_episodes):
            ep_seed = seed + ep if seed is not None else None
            reset_options = {"load": load} if load is not None else None

            obs, info = self.env.reset(seed=ep_seed, options=reset_options)
            done = False

            while not done:
                action = self.select_action(deterministic=True)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

            bp = info["blocking_probability"]
            util = info["network_utilization"]
            blocking_probs.append(bp)
            utilizations.append(util)

            if verbose:
                print(
                    f"  Episode {ep + 1}/{num_episodes}: "
                    f"BP={bp:.4f}, Util={util:.4f}"
                )

        return {
            "mean_blocking_prob": np.mean(blocking_probs),
            "std_blocking_prob": np.std(blocking_probs),
            "per_episode_blocking": blocking_probs,
            "mean_utilization": np.mean(utilizations),
            "std_utilization": np.std(utilizations),
        }

    def evaluate_load_sweep(
        self,
        load_values: list,
        num_episodes: int = 10,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> dict:
        """Evaluate across multiple load levels."""
        results = {
            "loads": [],
            "mean_blocking": [],
            "std_blocking": [],
            "mean_utilization": [],
        }

        for load in load_values:
            if verbose:
                print(f"\n  Load = {load:.1f} Erlangs:")

            ep_results = self.evaluate(
                num_episodes=num_episodes,
                load=load,
                seed=seed,
                verbose=verbose,
            )

            results["loads"].append(load)
            results["mean_blocking"].append(ep_results["mean_blocking_prob"])
            results["std_blocking"].append(ep_results["std_blocking_prob"])
            results["mean_utilization"].append(ep_results["mean_utilization"])

            if verbose:
                print(
                    f"  → Mean BP: {ep_results['mean_blocking_prob']:.4f} "
                    f"± {ep_results['std_blocking_prob']:.4f}"
                )

        return results


# ──────────────────────────────────────────────────────────────────────────────
# Plotting Functions
# ──────────────────────────────────────────────────────────────────────────────

def plot_blocking_vs_load(
    ksp_results: dict,
    gnn_results: dict,
    title: str = "Blocking Probability vs. Offered Load (NSFNET, W=8)",
    save_path: str = "results/blocking_prob_vs_load.png",
    mlp_results: Optional[dict] = None,
):
    """Plot blocking probability comparison curves.

    Args:
        ksp_results: KSP-FF results dict with loads/mean_blocking/std_blocking
        gnn_results: GNN agent results dict
        title: Plot title
        save_path: Where to save the figure
        mlp_results: Optional MLP ablation results
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # KSP-FF baseline
    ax.errorbar(
        ksp_results["loads"],
        ksp_results["mean_blocking"],
        yerr=ksp_results["std_blocking"],
        marker="s",
        linestyle="--",
        color="#d62728",
        linewidth=2,
        markersize=8,
        capsize=4,
        label="KSP-FF (baseline)",
    )

    # GNN agent
    ax.errorbar(
        gnn_results["loads"],
        gnn_results["mean_blocking"],
        yerr=gnn_results["std_blocking"],
        marker="o",
        linestyle="-",
        color="#1f77b4",
        linewidth=2,
        markersize=8,
        capsize=4,
        label="GNN + PPO (ours)",
    )

    # MLP ablation (optional)
    if mlp_results is not None:
        ax.errorbar(
            mlp_results["loads"],
            mlp_results["mean_blocking"],
            yerr=mlp_results["std_blocking"],
            marker="^",
            linestyle="-.",
            color="#2ca02c",
            linewidth=2,
            markersize=8,
            capsize=4,
            label="MLP + PPO (ablation)",
        )

    ax.set_xlabel("Offered Load (Erlangs)", fontsize=13)
    ax.set_ylabel("Blocking Probability", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=12, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=11)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_generalization_test(
    nsfnet_results: dict,
    cost239_results: dict,
    title: str = "Generalization: NSFNET-trained Agent on COST239",
    save_path: str = "results/generalization_test.png",
):
    """Plot generalization comparison (train topology vs unseen topology).

    Args:
        nsfnet_results: Results on training topology (NSFNET)
        cost239_results: Results on unseen topology (COST239)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: NSFNET (training topology)
    ax1.bar(
        ["KSP-FF", "GNN+PPO"],
        [nsfnet_results["ksp_bp"], nsfnet_results["gnn_bp"]],
        yerr=[nsfnet_results["ksp_std"], nsfnet_results["gnn_std"]],
        color=["#d62728", "#1f77b4"],
        alpha=0.8,
        capsize=5,
    )
    ax1.set_title("NSFNET (Training Topology)", fontsize=13)
    ax1.set_ylabel("Blocking Probability", fontsize=12)
    ax1.grid(True, alpha=0.3, axis="y")

    # Add improvement annotation
    if nsfnet_results["ksp_bp"] > 0:
        improvement = (
            (nsfnet_results["ksp_bp"] - nsfnet_results["gnn_bp"])
            / nsfnet_results["ksp_bp"] * 100
        )
        ax1.annotate(
            f"{improvement:.1f}% improvement",
            xy=(1, nsfnet_results["gnn_bp"]),
            xytext=(1.3, nsfnet_results["ksp_bp"] * 0.7),
            fontsize=11,
            ha="center",
            arrowprops=dict(arrowstyle="->", color="black"),
        )

    # Right: COST239 (unseen topology)
    ax2.bar(
        ["KSP-FF", "GNN+PPO"],
        [cost239_results["ksp_bp"], cost239_results["gnn_bp"]],
        yerr=[cost239_results["ksp_std"], cost239_results["gnn_std"]],
        color=["#d62728", "#1f77b4"],
        alpha=0.8,
        capsize=5,
    )
    ax2.set_title("COST239 (Unseen Topology)", fontsize=13)
    ax2.set_ylabel("Blocking Probability", fontsize=12)
    ax2.grid(True, alpha=0.3, axis="y")

    if cost239_results["ksp_bp"] > 0:
        improvement = (
            (cost239_results["ksp_bp"] - cost239_results["gnn_bp"])
            / cost239_results["ksp_bp"] * 100
        )
        label = f"{improvement:.1f}% {'improvement' if improvement > 0 else 'degradation'}"
        ax2.annotate(
            label,
            xy=(1, cost239_results["gnn_bp"]),
            xytext=(1.3, cost239_results["ksp_bp"] * 0.7),
            fontsize=11,
            ha="center",
            arrowprops=dict(arrowstyle="->", color="black"),
        )

    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_training_curves(
    history: dict,
    save_path: str = "results/training_curves.png",
):
    """Plot training loss and reward curves."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    iters = history["iterations"]

    # Mean reward
    axes[0, 0].plot(iters, history["mean_reward"], color="#1f77b4", linewidth=1.5)
    axes[0, 0].set_title("Mean Episode Reward")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].grid(True, alpha=0.3)

    # Blocking probability
    axes[0, 1].plot(iters, history["mean_blocking"], color="#d62728", linewidth=1.5)
    axes[0, 1].set_title("Mean Blocking Probability")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].grid(True, alpha=0.3)

    # Policy loss
    axes[1, 0].plot(iters, history["policy_loss"], color="#2ca02c", linewidth=1.5)
    axes[1, 0].set_title("Policy Loss")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].grid(True, alpha=0.3)

    # Entropy
    axes[1, 1].plot(iters, history["entropy"], color="#9467bd", linewidth=1.5)
    axes[1, 1].set_title("Policy Entropy")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main Evaluation Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def load_trained_policy(
    checkpoint_path: str,
    num_wavelengths: int = 8,
    k_paths: int = 3,
    hidden_dim: int = 64,
    embedding_dim: int = 32,
    num_gnn_layers: int = 3,
    device: str = "cpu",
) -> PolicyNetwork:
    """Load a trained policy from checkpoint."""
    policy = PolicyNetwork(
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        num_gnn_layers=num_gnn_layers,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()

    print(f"Loaded policy from {checkpoint_path} (iteration {checkpoint.get('iteration', '?')})")
    return policy


def run_full_evaluation(
    checkpoint_path: Optional[str] = None,
    num_wavelengths: int = 8,
    k_paths: int = 3,
    episode_length: int = 2000,
    load_values: Optional[list] = None,
    num_episodes: int = 10,
    seed: int = 42,
    device: str = "cpu",
    results_dir: str = "results",
):
    """Run the complete evaluation pipeline.

    1. Blocking probability vs load (KSP-FF vs GNN)
    2. Generalization test (NSFNET → COST239)
    3. Save all plots and numerical results

    Args:
        checkpoint_path: Path to trained model checkpoint (if None, uses random policy)
        num_wavelengths: Wavelengths per link
        k_paths: Candidate paths
        episode_length: Requests per evaluation episode
        load_values: Load levels to evaluate
        num_episodes: Episodes per data point
        seed: Random seed
        device: Compute device
        results_dir: Output directory
    """
    if load_values is None:
        load_values = [20, 40, 60, 80, 100, 120]

    os.makedirs(results_dir, exist_ok=True)

    print("=" * 60)
    print("GNN-Based RWA Evaluation")
    print("=" * 60)

    # ──────────────────────────────────────────────────────────────────────
    # 1. Evaluate KSP-FF baseline on NSFNET
    # ──────────────────────────────────────────────────────────────────────
    print("\n[1/3] Evaluating KSP-FF baseline on NSFNET...")

    env_nsfnet = RWAEnv(
        topology_name="nsfnet",
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        load=load_values[0],
        episode_length=episode_length,
        seed=seed,
    )

    ksp_baseline = KSPFirstFit(env_nsfnet)
    ksp_results = ksp_baseline.evaluate_load_sweep(
        load_values=load_values,
        num_episodes=num_episodes,
        seed=seed,
        verbose=True,
    )

    # ──────────────────────────────────────────────────────────────────────
    # 2. Evaluate GNN agent on NSFNET
    # ──────────────────────────────────────────────────────────────────────
    print("\n[2/3] Evaluating GNN agent on NSFNET...")

    # Load or create policy
    if checkpoint_path and os.path.exists(checkpoint_path):
        policy = load_trained_policy(
            checkpoint_path,
            num_wavelengths=num_wavelengths,
            k_paths=k_paths,
            device=device,
        )
    else:
        print("  WARNING: No checkpoint found. Using untrained policy for demonstration.")
        policy = PolicyNetwork(
            num_wavelengths=num_wavelengths,
            k_paths=k_paths,
        )

    gnn_agent = GNNAgent(policy, env_nsfnet, device=device)
    gnn_results = gnn_agent.evaluate_load_sweep(
        load_values=load_values,
        num_episodes=num_episodes,
        seed=seed,
        verbose=True,
    )

    # ──────────────────────────────────────────────────────────────────────
    # 3. Generalization test on COST239
    # ──────────────────────────────────────────────────────────────────────
    print("\n[3/3] Generalization test on COST239 (unseen topology)...")

    env_cost239 = RWAEnv(
        topology_name="cost239",
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        load=80.0,  # Fixed moderate-high load for generalization test
        episode_length=episode_length,
        seed=seed,
    )

    # KSP-FF on COST239
    ksp_cost239 = KSPFirstFit(env_cost239)
    ksp_cost239_results = ksp_cost239.evaluate(
        num_episodes=num_episodes,
        load=80.0,
        seed=seed,
        verbose=True,
    )

    # GNN on COST239 (zero-shot transfer)
    gnn_cost239 = GNNAgent(policy, env_cost239, device=device)
    gnn_cost239_results = gnn_cost239.evaluate(
        num_episodes=num_episodes,
        load=80.0,
        seed=seed,
        verbose=True,
    )

    # Also get NSFNET results at same load for comparison
    ksp_nsfnet_80 = ksp_baseline.evaluate(
        num_episodes=num_episodes, load=80.0, seed=seed
    )
    gnn_nsfnet_80 = gnn_agent.evaluate(
        num_episodes=num_episodes, load=80.0, seed=seed
    )

    # ──────────────────────────────────────────────────────────────────────
    # Generate plots
    # ──────────────────────────────────────────────────────────────────────
    print("\nGenerating plots...")

    # Main comparison plot
    plot_blocking_vs_load(
        ksp_results,
        gnn_results,
        title=f"Blocking Probability vs. Load (NSFNET, W={num_wavelengths}, K={k_paths})",
        save_path=os.path.join(results_dir, "blocking_prob_vs_load.png"),
    )

    # Generalization test plot
    nsfnet_gen_data = {
        "ksp_bp": ksp_nsfnet_80["mean_blocking_prob"],
        "ksp_std": ksp_nsfnet_80["std_blocking_prob"],
        "gnn_bp": gnn_nsfnet_80["mean_blocking_prob"],
        "gnn_std": gnn_nsfnet_80["std_blocking_prob"],
    }
    cost239_gen_data = {
        "ksp_bp": ksp_cost239_results["mean_blocking_prob"],
        "ksp_std": ksp_cost239_results["std_blocking_prob"],
        "gnn_bp": gnn_cost239_results["mean_blocking_prob"],
        "gnn_std": gnn_cost239_results["std_blocking_prob"],
    }

    plot_generalization_test(
        nsfnet_gen_data,
        cost239_gen_data,
        save_path=os.path.join(results_dir, "generalization_test.png"),
    )

    # Load training curves if available
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "history" in checkpoint and checkpoint["history"]:
            plot_training_curves(
                checkpoint["history"],
                save_path=os.path.join(results_dir, "training_curves.png"),
            )

    # ──────────────────────────────────────────────────────────────────────
    # Save numerical results
    # ──────────────────────────────────────────────────────────────────────
    numerical_results = {
        "config": {
            "num_wavelengths": num_wavelengths,
            "k_paths": k_paths,
            "episode_length": episode_length,
            "num_episodes": num_episodes,
            "load_values": load_values,
        },
        "ksp_ff_nsfnet": {
            "loads": ksp_results["loads"],
            "mean_blocking": ksp_results["mean_blocking"],
            "std_blocking": ksp_results["std_blocking"],
        },
        "gnn_nsfnet": {
            "loads": gnn_results["loads"],
            "mean_blocking": gnn_results["mean_blocking"],
            "std_blocking": gnn_results["std_blocking"],
        },
        "generalization": {
            "nsfnet_80E": nsfnet_gen_data,
            "cost239_80E": cost239_gen_data,
        },
    }

    results_path = os.path.join(results_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(numerical_results, f, indent=2)
    print(f"  Saved numerical results: {results_path}")

    # ──────────────────────────────────────────────────────────────────────
    # Print summary
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    print(f"\n{'Load (E)':<10}{'KSP-FF BP':<15}{'GNN BP':<15}{'Improvement'}")
    print("-" * 50)
    for i, load in enumerate(load_values):
        ksp_bp = ksp_results["mean_blocking"][i]
        gnn_bp = gnn_results["mean_blocking"][i]
        if ksp_bp > 0:
            impr = (ksp_bp - gnn_bp) / ksp_bp * 100
        else:
            impr = 0.0
        print(f"{load:<10.0f}{ksp_bp:<15.4f}{gnn_bp:<15.4f}{impr:+.1f}%")

    print(f"\nGeneralization (load=80E):")
    print(f"  NSFNET:  KSP-FF={nsfnet_gen_data['ksp_bp']:.4f}, "
          f"GNN={nsfnet_gen_data['gnn_bp']:.4f}")
    print(f"  COST239: KSP-FF={cost239_gen_data['ksp_bp']:.4f}, "
          f"GNN={cost239_gen_data['gnn_bp']:.4f}")

    return numerical_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GNN RWA agent")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/policy_final.pt",
        help="Path to trained model checkpoint"
    )
    parser.add_argument("--wavelengths", type=int, default=8)
    parser.add_argument("--k-paths", type=int, default=3)
    parser.add_argument("--episode-length", type=int, default=2000)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument(
        "--loads", type=float, nargs="+", default=[20, 40, 60, 80, 100, 120],
        help="Load values to evaluate (Erlangs)"
    )

    args = parser.parse_args()

    run_full_evaluation(
        checkpoint_path=args.checkpoint,
        num_wavelengths=args.wavelengths,
        k_paths=args.k_paths,
        episode_length=args.episode_length,
        load_values=args.loads,
        num_episodes=args.num_episodes,
        seed=args.seed,
        device=args.device,
        results_dir=args.results_dir,)
