"""
Step-by-step simulation used by the Streamlit demo.

Runs KSP-FF and the trained GNN policy on *identical* traffic (same seed, same
load) and records, for every request, what each agent decided and what the
network looked like afterwards. The demo then replays these records.
"""

from typing import Optional

import numpy as np

from env.rwa_env import RWAEnv
from baselines.ksp_ff import KSPFirstFit
from evaluate import GNNAgent, load_trained_policy

NUM_WAVELENGTHS = 8
K_PATHS = 3
CHECKPOINT = "checkpoints/policy_final.pt"


def load_policy(checkpoint: str = CHECKPOINT):
    """Load the trained GNN policy (same settings as evaluate.py)."""
    return load_trained_policy(
        checkpoint, num_wavelengths=NUM_WAVELENGTHS, k_paths=K_PATHS, device="cpu"
    )


def _first_available(path_masks: np.ndarray, k_paths: int) -> int:
    """Path index KSP-FF would pick for these masks (k_paths means block)."""
    for i, available in enumerate(path_masks):
        if available:
            return i
    return k_paths


def simulate(
    agent_name: str,
    topology: str,
    load: float,
    num_requests: int,
    seed: int,
    policy=None,
) -> dict:
    """Simulate one agent on one traffic trace and record every decision.

    Args:
        agent_name: "ksp_ff" or "gnn"
        topology: "nsfnet" or "cost239"
        load: Offered load in Erlangs
        num_requests: Number of connection requests to simulate
        seed: Traffic seed (identical seeds give identical request traces)
        policy: Trained PolicyNetwork (required when agent_name == "gnn")

    Returns:
        Dict with per-request lists plus summary values.
    """
    env = RWAEnv(
        topology_name=topology,
        num_wavelengths=NUM_WAVELENGTHS,
        k_paths=K_PATHS,
        load=load,
        episode_length=num_requests,
        seed=seed,
    )
    env.reset(seed=seed, options={"load": load})

    if agent_name == "gnn":
        agent: Optional[GNNAgent] = GNNAgent(policy, env, device="cpu")
        baseline = None
    else:
        agent = None
        baseline = KSPFirstFit(env)

    rec = {
        "src": [], "dst": [], "action": [], "blocked": [], "path": [],
        "wavelength": [], "usage": [], "cum_blocking": [], "utilization": [],
        "deviated": [],  # GNN only: differs from the greedy KSP-FF choice
    }

    done = False
    while not done:
        request = env._current_request
        candidates = env._current_candidates
        obs = env._get_observation()
        greedy_action = _first_available(obs["path_masks"], K_PATHS)

        if agent is not None:
            action = agent.select_action(deterministic=True)
        else:
            action = baseline.select_action(obs)

        path, wavelength = None, -1
        if action < len(candidates):
            path = list(candidates[action])
            edge_ids = env._get_edge_ids_for_path(path)
            wavelength = env._find_first_fit_wavelength(edge_ids)

        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        blocked = bool(info["blocked"])
        rec["src"].append(request.source)
        rec["dst"].append(request.destination)
        rec["action"].append(int(action))
        rec["blocked"].append(blocked)
        rec["path"].append(None if blocked else path)
        rec["wavelength"].append(-1 if blocked else int(wavelength))
        rec["usage"].append(env._wavelength_usage.copy())
        rec["cum_blocking"].append(float(info["blocking_probability"]))
        rec["utilization"].append(float(info["network_utilization"]))
        rec["deviated"].append(int(action) != greedy_action)

    rec["blocking_probability"] = float(info["blocking_probability"])
    rec["blocked_requests"] = int(info["blocked_requests"])
    rec["total_requests"] = int(info["total_requests"])
    rec["topology"] = env.topology
    return rec


def simulate_both(
    topology: str, load: float, num_requests: int, seed: int, policy
) -> tuple:
    """Run KSP-FF and the GNN agent on the same traffic trace."""
    ksp = simulate("ksp_ff", topology, load, num_requests, seed)
    gnn = simulate("gnn", topology, load, num_requests, seed, policy=policy)
    return ksp, gnn
