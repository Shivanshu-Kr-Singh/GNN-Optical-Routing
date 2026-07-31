"""
Gymnasium-style environment for dynamic Routing and Wavelength Assignment (RWA).

The environment simulates an optical network where connection requests arrive
dynamically (Poisson process) and the agent must decide which candidate path
to use. Wavelength assignment uses First-Fit on the chosen path.

Hard constraints enforced:
- Wavelength continuity: same wavelength on every link of the path
- Clash constraint: no two active lightpaths share the same wavelength on a link

The agent's action space is selecting one of K candidate paths (or blocking).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional
import heapq

from .topology import TopologyBase, get_topology
from .traffic_generator import TrafficGenerator, ConnectionRequest


class RWAEnv(gym.Env):
    """Dynamic RWA environment with K-shortest-path candidates.

    Observation:
        A dictionary containing:
        - 'edge_features': (num_edges, W+1) array — per-edge wavelength
          occupancy bitmap + utilization ratio
        - 'candidate_paths': (K, max_path_len) padded array of node sequences
        - 'path_lengths': (K,) physical lengths of candidate paths
        - 'path_masks': (K,) boolean mask of valid candidate paths
        - 'request_src_dst': (2,) source and destination node IDs

    Action:
        Integer in [0, K] where:
        - 0..K-1: select the i-th candidate path (wavelength assigned by First-Fit)
        - K: explicitly block (optional, environment also blocks if no valid WL)

    Reward:
        +1 if connection is established, 0 if blocked.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        topology_name: str = "nsfnet",
        num_wavelengths: int = 8,
        k_paths: int = 3,
        load: float = 50.0,
        mean_holding_time: float = 1.0,
        episode_length: int = 1000,
        seed: Optional[int] = None,
        topology_kwargs: Optional[dict] = None,
    ):
        """
        Args:
            topology_name: Name of the network topology ('nsfnet', 'cost239', 'ring')
            num_wavelengths: Number of wavelengths per fiber link (W)
            k_paths: Number of candidate shortest paths (K)
            load: Offered traffic load in Erlangs
            mean_holding_time: Mean connection holding time
            episode_length: Number of requests per episode
            seed: Random seed
            topology_kwargs: Additional kwargs for topology constructor
        """
        super().__init__()

        # Network setup
        self.topology = get_topology(topology_name, **(topology_kwargs or {}))
        self.num_wavelengths = num_wavelengths
        self.k_paths = k_paths
        self.load = load
        self.mean_holding_time = mean_holding_time
        self.episode_length = episode_length

        # Derived constants
        self.num_nodes = self.topology.num_nodes
        self.num_edges = self.topology.num_edges
        self.max_path_len = self.num_nodes  # max nodes in any simple path

        # Wavelength state: (num_edges, W) boolean — True means wavelength is in use
        self._wavelength_usage = np.zeros(
            (self.num_edges, self.num_wavelengths), dtype=np.bool_
        )

        # Active connections: min-heap of (departure_time, edge_list, wavelength)
        self._active_connections: list = []

        # Traffic generator
        self._traffic_gen = TrafficGenerator(
            num_nodes=self.num_nodes,
            load=self.load,
            mean_holding_time=self.mean_holding_time,
            seed=seed,
        )

        # Precompute K-shortest paths for all node pairs
        self._precomputed_paths = {}
        self._precompute_all_paths()

        # Current request and candidates
        self._current_request: Optional[ConnectionRequest] = None
        self._current_candidates: list = []
        self._step_count = 0

        # Episode statistics
        self._total_requests = 0
        self._blocked_requests = 0

        # Action space: select path index [0, K-1] or block [K]
        self.action_space = spaces.Discrete(self.k_paths + 1)

        # Observation space
        self.observation_space = spaces.Dict({
            "edge_features": spaces.Box(
                low=0.0, high=1.0,
                shape=(self.num_edges, self.num_wavelengths + 1),
                dtype=np.float32,
            ),
            "candidate_paths": spaces.Box(
                low=-1, high=self.num_nodes,
                shape=(self.k_paths, self.max_path_len),
                dtype=np.int32,
            ),
            "path_lengths": spaces.Box(
                low=0.0, high=np.inf,
                shape=(self.k_paths,),
                dtype=np.float32,
            ),
            "path_masks": spaces.MultiBinary(self.k_paths),
            "request_src_dst": spaces.Box(
                low=0, high=self.num_nodes - 1,
                shape=(2,),
                dtype=np.int32,
            ),
        })

        self._seed = seed

    def _precompute_all_paths(self):
        """Precompute K-shortest paths for all node pairs."""
        for src in range(self.num_nodes):
            for dst in range(self.num_nodes):
                if src != dst:
                    paths = self.topology.k_shortest_paths(src, dst, k=self.k_paths)
                    self._precomputed_paths[(src, dst)] = paths

    def _release_expired_connections(self, current_time: float):
        """Release all connections whose holding time has expired."""
        while (
            self._active_connections
            and self._active_connections[0][0] <= current_time
        ):
            _, edge_ids, wavelength = heapq.heappop(self._active_connections)
            for edge_id in edge_ids:
                self._wavelength_usage[edge_id, wavelength] = False

    def _find_first_fit_wavelength(self, edge_ids: list) -> int:
        """Find the lowest-indexed wavelength available on all edges in the path.

        Args:
            edge_ids: List of edge IDs along the path

        Returns:
            Wavelength index (0-based) or -1 if no wavelength is available
        """
        for w in range(self.num_wavelengths):
            # Check if wavelength w is free on ALL edges in the path
            if not any(self._wavelength_usage[eid, w] for eid in edge_ids):
                return w
        return -1

    def _get_edge_ids_for_path(self, path: list) -> list:
        """Convert a node path to edge IDs."""
        edge_ids = []
        for i in range(len(path) - 1):
            eid = self.topology.get_edge_id(path[i], path[i + 1])
            edge_ids.append(eid)
        return edge_ids

    def _get_observation(self) -> dict:
        """Construct the current observation."""
        # Edge features: wavelength bitmap + utilization ratio
        usage_float = self._wavelength_usage.astype(np.float32)
        utilization = usage_float.mean(axis=1, keepdims=True)  # (num_edges, 1)
        edge_features = np.concatenate([usage_float, utilization], axis=1)

        # Candidate paths (padded with -1)
        candidate_paths = np.full(
            (self.k_paths, self.max_path_len), -1, dtype=np.int32
        )
        path_lengths = np.zeros(self.k_paths, dtype=np.float32)
        path_masks = np.zeros(self.k_paths, dtype=np.int8)

        for i, path in enumerate(self._current_candidates):
            for j, node in enumerate(path):
                candidate_paths[i, j] = node
            path_lengths[i] = self.topology.path_length(path)
            # Check if this path has at least one available wavelength
            edge_ids = self._get_edge_ids_for_path(path)
            if self._find_first_fit_wavelength(edge_ids) >= 0:
                path_masks[i] = 1

        # Source and destination
        src_dst = np.array(
            [self._current_request.source, self._current_request.destination],
            dtype=np.int32,
        )

        return {
            "edge_features": edge_features,
            "candidate_paths": candidate_paths,
            "path_lengths": path_lengths,
            "path_masks": path_masks,
            "request_src_dst": src_dst,
        }

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset the environment for a new episode.

        Args:
            seed: Optional random seed
            options: Optional dict, can include 'load' to change traffic load

        Returns:
            observation, info
        """
        if seed is not None:
            self._seed = seed

        # Handle load change between episodes
        if options and "load" in options:
            self.load = options["load"]
            self._traffic_gen = TrafficGenerator(
                num_nodes=self.num_nodes,
                load=self.load,
                mean_holding_time=self.mean_holding_time,
                seed=self._seed,
            )
        else:
            self._traffic_gen.reset(seed=self._seed)

        # Clear network state
        self._wavelength_usage[:] = False
        self._active_connections = []
        self._step_count = 0
        self._total_requests = 0
        self._blocked_requests = 0

        # Generate first request
        self._current_request = self._traffic_gen.generate_request()
        self._current_candidates = self._precomputed_paths.get(
            (self._current_request.source, self._current_request.destination), []
        )

        # Release expired connections (none at start, but keeps logic consistent)
        self._release_expired_connections(self._current_request.arrival_time)

        obs = self._get_observation()
        info = self._get_info()

        return obs, info

    def step(self, action: int):
        """Execute one step: assign the chosen path or block.

        Args:
            action: Integer in [0, K] — path index or explicit block

        Returns:
            observation, reward, terminated, truncated, info
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self._total_requests += 1
        reward = 0.0
        blocked = True

        # Release expired connections at current request's arrival time
        self._release_expired_connections(self._current_request.arrival_time)

        if action < len(self._current_candidates):
            # Try to assign the selected path
            path = self._current_candidates[action]
            edge_ids = self._get_edge_ids_for_path(path)
            wavelength = self._find_first_fit_wavelength(edge_ids)

            if wavelength >= 0:
                # Successful assignment
                for eid in edge_ids:
                    self._wavelength_usage[eid, wavelength] = True

                # Schedule departure
                departure_time = self._current_request.departure_time
                heapq.heappush(
                    self._active_connections,
                    (departure_time, edge_ids, wavelength),
                )

                reward = 1.0
                blocked = False

        if blocked:
            self._blocked_requests += 1

        # Advance to next request
        self._step_count += 1
        terminated = self._step_count >= self.episode_length
        truncated = False

        if not terminated:
            self._current_request = self._traffic_gen.generate_request()
            self._current_candidates = self._precomputed_paths.get(
                (self._current_request.source, self._current_request.destination), []
            )
            self._release_expired_connections(self._current_request.arrival_time)

        obs = self._get_observation() if not terminated else self._get_terminal_obs()
        info = self._get_info()
        info["blocked"] = blocked

        return obs, reward, terminated, truncated, info

    def _get_terminal_obs(self) -> dict:
        """Return a zeroed observation for terminal state."""
        return {
            "edge_features": np.zeros(
                (self.num_edges, self.num_wavelengths + 1), dtype=np.float32
            ),
            "candidate_paths": np.full(
                (self.k_paths, self.max_path_len), -1, dtype=np.int32
            ),
            "path_lengths": np.zeros(self.k_paths, dtype=np.float32),
            "path_masks": np.zeros(self.k_paths, dtype=np.int8),
            "request_src_dst": np.zeros(2, dtype=np.int32),
        }

    def _get_info(self) -> dict:
        """Return episode info/statistics."""
        blocking_prob = (
            self._blocked_requests / self._total_requests
            if self._total_requests > 0
            else 0.0
        )
        utilization = self._wavelength_usage.mean()

        return {
            "total_requests": self._total_requests,
            "blocked_requests": self._blocked_requests,
            "blocking_probability": blocking_prob,
            "network_utilization": utilization,
            "step": self._step_count,
            "current_time": self._traffic_gen.current_time,
            "active_connections": len(self._active_connections),
        }

    def get_network_state_for_gnn(self) -> dict:
        """Return network state formatted for GNN input.

        Returns:
            Dictionary with:
            - edge_index: (2, 2*num_edges) int64 array (COO, both directions)
            - edge_attr: (2*num_edges, W+2) float32 — wavelength bitmap +
              utilization + normalized length per directed edge
            - num_nodes: int
            - candidate_path_edge_ids: list of lists of edge IDs for each candidate
        """
        edge_index = self.topology.get_edge_index()  # (2, 2*E)
        edge_weights = self.topology.get_edge_weights()  # (2*E,)

        # For each directed edge, get the undirected edge's features
        num_directed = edge_index.shape[1]
        edge_attr = np.zeros(
            (num_directed, self.num_wavelengths + 2), dtype=np.float32
        )

        edges_list = list(self.topology.graph.edges())
        num_undirected = len(edges_list)

        for idx in range(num_directed):
            u, v = edge_index[0, idx], edge_index[1, idx]
            # Map to undirected edge ID
            eid = self.topology.get_edge_id(u, v)
            # Wavelength bitmap
            edge_attr[idx, :self.num_wavelengths] = self._wavelength_usage[
                eid
            ].astype(np.float32)
            # Utilization
            edge_attr[idx, self.num_wavelengths] = self._wavelength_usage[eid].mean()
            # Normalized link length
            edge_attr[idx, self.num_wavelengths + 1] = edge_weights[idx] / 3000.0

        # Candidate path edge IDs
        candidate_edge_ids = []
        for path in self._current_candidates:
            candidate_edge_ids.append(self._get_edge_ids_for_path(path))

        return {
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "num_nodes": self.num_nodes,
            "candidate_path_edge_ids": candidate_edge_ids,
        }

    def get_available_actions(self) -> list:
        """Return list of valid (non-blocking) action indices."""
        available = []
        for i, path in enumerate(self._current_candidates):
            edge_ids = self._get_edge_ids_for_path(path)
            if self._find_first_fit_wavelength(edge_ids) >= 0:
                available.append(i)
        return available

    @property
    def blocking_probability(self) -> float:
        """Current episode blocking probability."""
        if self._total_requests == 0:
            return 0.0
        return self._blocked_requests / self._total_requests

    def __repr__(self):
        return (
            f"RWAEnv(topology={self.topology.name}, W={self.num_wavelengths}, "
            f"K={self.k_paths}, load={self.load} Erlangs)"
        )


if __name__ == "__main__":
    # Quick environment test with random actions
    env = RWAEnv(
        topology_name="nsfnet",
        num_wavelengths=8,
        k_paths=3,
        load=50.0,
        episode_length=500,
        seed=42,
    )
    print(env)

    obs, info = env.reset()
    print(f"\nInitial observation shapes:")
    for key, val in obs.items():
        print(f"  {key}: {val.shape}")

    total_reward = 0.0
    done = False
    step = 0

    while not done:
        # Random action from available paths
        available = env.get_available_actions()
        if available:
            action = np.random.choice(available)
        else:
            action = env.k_paths  # block
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        step += 1

    print(f"\nEpisode complete after {step} steps:")
    print(f"  Total reward: {total_reward:.0f}")
    print(f"  Blocking probability: {info['blocking_probability']:.4f}")
    print(f"  Network utilization: {info['network_utilization']:.4f}")
    print(f"  Active connections at end: {info['active_connections']}")
