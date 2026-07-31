"""
K-Shortest-Path + First-Fit (KSP-FF) baseline for RWA.

The standard heuristic baseline used in all major RWA/RMSA papers:
- Xu et al. (GCN-RL): compared against KSP-FF showing ~28% improvement
- Xiong et al. (GAT): compared against KSP-FF on NSFNET
- Chen et al. (DeepRMSA): uses KSP-FF as primary baseline

Algorithm:
1. For each incoming request, try K shortest paths in order (shortest first)
2. On each path, apply First-Fit wavelength assignment:
   find the lowest-indexed wavelength that is free on ALL links of the path
3. If a valid (path, wavelength) pair is found → accept
4. If no path has any available wavelength → block

This is a deterministic, greedy heuristic — no learning involved.
It serves as the control group for evaluating the GNN+RL agent.
"""

import numpy as np
from typing import Optional
from env.rwa_env import RWAEnv


class KSPFirstFit:
    """K-Shortest-Path + First-Fit wavelength assignment policy.

    This is a deterministic baseline that always tries paths in order
    of increasing length and assigns the lowest available wavelength.

    Args:
        env: The RWA environment instance
    """

    def __init__(self, env: RWAEnv):
        self.env = env

    def select_action(self, obs: dict) -> int:
        """Select action using KSP-FF heuristic.

        Tries candidate paths in order (they're already sorted by length
        from K-shortest-paths). For each path, checks if First-Fit can
        find a wavelength. Returns the first path that works.

        Args:
            obs: Observation dictionary from the environment

        Returns:
            Action index (path to use, or K to block)
        """
        path_masks = obs["path_masks"]

        # Try paths in order (already sorted shortest-first by precomputation)
        for i in range(len(path_masks)):
            if path_masks[i]:  # This path has at least one available wavelength
                return i

        # No valid path found — block
        return self.env.k_paths

    def evaluate(
        self,
        num_episodes: int = 10,
        episode_length: Optional[int] = None,
        load: Optional[float] = None,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> dict:
        """Run KSP-FF evaluation over multiple episodes.

        Args:
            num_episodes: Number of episodes to average over
            episode_length: Override episode length (uses env default if None)
            load: Override traffic load (uses env default if None)
            seed: Base random seed (incremented per episode)
            verbose: Print per-episode results

        Returns:
            Dictionary with:
            - mean_blocking_prob: average blocking probability
            - std_blocking_prob: standard deviation
            - per_episode_blocking: list of per-episode blocking probabilities
            - mean_utilization: average network utilization
        """
        blocking_probs = []
        utilizations = []

        for ep in range(num_episodes):
            ep_seed = seed + ep if seed is not None else None
            reset_options = {}
            if load is not None:
                reset_options["load"] = load

            obs, info = self.env.reset(seed=ep_seed, options=reset_options or None)
            done = False
            ep_reward = 0.0

            while not done:
                action = self.select_action(obs)
                obs, reward, terminated, truncated, info = self.env.step(action)
                ep_reward += reward
                done = terminated or truncated

            bp = info["blocking_probability"]
            util = info["network_utilization"]
            blocking_probs.append(bp)
            utilizations.append(util)

            if verbose:
                print(
                    f"  Episode {ep + 1}/{num_episodes}: "
                    f"BP={bp:.4f}, Util={util:.4f}, "
                    f"Blocked={info['blocked_requests']}/{info['total_requests']}"
                )

        results = {
            "mean_blocking_prob": np.mean(blocking_probs),
            "std_blocking_prob": np.std(blocking_probs),
            "per_episode_blocking": blocking_probs,
            "mean_utilization": np.mean(utilizations),
            "std_utilization": np.std(utilizations),
        }

        return results

    def evaluate_load_sweep(
        self,
        load_values: list,
        num_episodes: int = 10,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> dict:
        """Evaluate KSP-FF across multiple load levels.

        This produces the data for the blocking-probability-vs-load curve.

        Args:
            load_values: List of Erlang load values to test
            num_episodes: Episodes per load point
            seed: Base random seed
            verbose: Print progress

        Returns:
            Dictionary with:
            - loads: list of load values
            - mean_blocking: list of mean blocking probabilities
            - std_blocking: list of std blocking probabilities
            - mean_utilization: list of mean utilizations
        """
        results = {
            "loads": [],
            "mean_blocking": [],
            "std_blocking": [],
            "mean_utilization": [],
        }

        for load in load_values:
            if verbose:
                print(f"\nLoad = {load:.1f} Erlangs:")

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


def run_baseline_experiment(
    topology_name: str = "nsfnet",
    num_wavelengths: int = 8,
    k_paths: int = 3,
    episode_length: int = 2000,
    load_values: Optional[list] = None,
    num_episodes: int = 10,
    seed: int = 42,
):
    """Run a complete KSP-FF baseline experiment.

    Args:
        topology_name: Network topology to use
        num_wavelengths: Wavelengths per link
        k_paths: Number of candidate paths
        episode_length: Requests per episode
        load_values: Load levels to test (Erlangs)
        num_episodes: Episodes per load point
        seed: Random seed

    Returns:
        Results dictionary from evaluate_load_sweep
    """
    if load_values is None:
        load_values = [20, 40, 60, 80, 100, 120]

    env = RWAEnv(
        topology_name=topology_name,
        num_wavelengths=num_wavelengths,
        k_paths=k_paths,
        load=load_values[0],
        episode_length=episode_length,
        seed=seed,
    )

    print(f"KSP-FF Baseline Experiment")
    print(f"  Topology: {topology_name}")
    print(f"  Wavelengths: {num_wavelengths}")
    print(f"  K paths: {k_paths}")
    print(f"  Episode length: {episode_length}")
    print(f"  Load values: {load_values}")
    print(f"  Episodes per load: {num_episodes}")

    baseline = KSPFirstFit(env)
    results = baseline.evaluate_load_sweep(
        load_values=load_values,
        num_episodes=num_episodes,
        seed=seed,
        verbose=True,
    )

    print(f"\n{'='*50}")
    print(f"Summary (KSP-FF on {topology_name}):")
    print(f"{'Load (Erlangs)':<18}{'Blocking Prob':<18}{'Utilization'}")
    print(f"{'-'*50}")
    for i, load in enumerate(results["loads"]):
        print(
            f"{load:<18.1f}{results['mean_blocking'][i]:<18.4f}"
            f"{results['mean_utilization'][i]:.4f}"
        )

    return results


if __name__ == "__main__":
    results = run_baseline_experiment(
        topology_name="nsfnet",
        num_wavelengths=8,
        k_paths=3,
        episode_length=2000,
        load_values=[20, 40, 60, 80, 100, 120],
        num_episodes=5,
        seed=42,
    )
