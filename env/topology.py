"""
Optical network topology definitions.

Provides standard benchmark topologies used in RWA literature:
- NSFNET (14 nodes, 21 bidirectional links) - primary training topology
- COST239 (11 nodes, 26 bidirectional links) - generalization test
- Ring (configurable nodes) - simple generalization test
"""

import networkx as nx
import numpy as np
from itertools import islice
from typing import Optional


class TopologyBase:
    """Base class for optical network topologies."""

    def __init__(self, name: str):
        self.name = name
        self.graph: nx.Graph = nx.Graph()
        self._build()

    def _build(self):
        """Override in subclasses to construct the graph."""
        raise NotImplementedError

    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    @property
    def num_links(self) -> int:
        """Number of bidirectional links (same as num_edges for undirected graph)."""
        return self.graph.number_of_edges()

    def get_edge_index(self) -> np.ndarray:
        """Return edge index in COO format (2, num_directed_edges) for PyG.

        Since the physical graph is undirected, we return both directions.
        """
        edges = list(self.graph.edges())
        # Add both directions for undirected graph
        src = [e[0] for e in edges] + [e[1] for e in edges]
        dst = [e[1] for e in edges] + [e[0] for e in edges]
        return np.array([src, dst], dtype=np.int64)

    def get_edge_weights(self) -> np.ndarray:
        """Return edge weights (distances in km) for all directed edges."""
        edges = list(self.graph.edges(data=True))
        weights = [e[2].get("weight", 1.0) for e in edges]
        # Duplicate for both directions
        return np.array(weights + weights, dtype=np.float32)

    def get_adjacency_matrix(self) -> np.ndarray:
        """Return adjacency matrix."""
        return nx.to_numpy_array(self.graph)

    def get_node_pairs(self) -> list:
        """Return all valid (src, dst) pairs where src != dst."""
        nodes = list(self.graph.nodes())
        return [(s, d) for s in nodes for d in nodes if s != d]

    def k_shortest_paths(self, source: int, target: int, k: int = 3) -> list:
        """Compute K shortest simple paths between source and target.

        Args:
            source: Source node ID
            target: Target node ID
            k: Number of shortest paths to return

        Returns:
            List of paths, each path is a list of node IDs
        """
        try:
            # shortest_simple_paths is a lazy generator; take only the first k
            # instead of enumerating every simple path (very slow on dense graphs).
            return list(
                islice(
                    nx.shortest_simple_paths(
                        self.graph, source, target, weight="weight"
                    ),
                    k,
                )
            )
        except nx.NetworkXNoPath:
            return []

    def path_to_edges(self, path: list) -> list:
        """Convert a node path to a list of edge tuples.

        Args:
            path: List of node IDs forming a path

        Returns:
            List of (u, v) edge tuples where u < v (canonical form)
        """
        edges = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            # Use canonical ordering for undirected edges
            edges.append((min(u, v), max(u, v)))
        return edges

    def path_length(self, path: list) -> float:
        """Compute total physical length of a path in km."""
        total = 0.0
        for i in range(len(path) - 1):
            total += self.graph[path[i]][path[i + 1]].get("weight", 1.0)
        return total

    def get_edge_id(self, u: int, v: int) -> int:
        """Get a unique integer ID for an undirected edge.

        Uses canonical ordering (min, max) and maps to edge list index.
        """
        edge = (min(u, v), max(u, v))
        edges = list(self.graph.edges())
        # Normalize stored edges to canonical form too
        canonical_edges = [(min(e[0], e[1]), max(e[0], e[1])) for e in edges]
        return canonical_edges.index(edge)

    def __repr__(self):
        return f"{self.name}(nodes={self.num_nodes}, edges={self.num_edges})"


class NSFNETTopology(TopologyBase):
    """NSFNET topology: 14 nodes, 21 bidirectional fiber links.

    The National Science Foundation Network — the de facto standard benchmark
    topology in RWA literature. Node IDs 0-13.

    References:
        - Used in Almasan et al., Xu et al., Xiong et al. for RWA/RMSA benchmarks
    """

    def __init__(self):
        super().__init__("NSFNET")

    def _build(self):
        # 14 nodes (0-indexed)
        self.graph.add_nodes_from(range(14))

        # 21 bidirectional links with approximate distances (km)
        # Based on standard NSFNET topology references
        edges_with_distance = [
            (0, 1, 1100),   # WA - CA1
            (0, 2, 1600),   # WA - UT
            (0, 7, 2800),   # WA - IL
            (1, 2, 600),    # CA1 - UT
            (1, 3, 1000),   # CA1 - CO
            (2, 5, 2000),   # UT - NE
            (3, 4, 1400),   # CO - TX
            (3, 10, 2400),  # CO - GA
            (4, 5, 500),    # TX - NE
            (4, 6, 700),    # TX - IL (south)
            (5, 7, 800),    # NE - IL
            (5, 9, 700),    # NE - PA
            (6, 7, 300),    # IL_south - IL
            (7, 8, 700),    # IL - MI
            (8, 9, 500),    # MI - PA
            (8, 11, 800),   # MI - NY
            (9, 10, 600),   # PA - GA
            (9, 12, 300),   # PA - NJ
            (10, 11, 900),  # GA - NY
            (10, 13, 500),  # GA - DC
            (11, 13, 300),  # NY - DC
        ]

        for u, v, dist in edges_with_distance:
            self.graph.add_edge(u, v, weight=dist)

        # Node labels (for visualization)
        self.node_labels = {
            0: "WA", 1: "CA1", 2: "UT", 3: "CO", 4: "TX",
            5: "NE", 6: "IL_S", 7: "IL", 8: "MI", 9: "PA",
            10: "GA", 11: "NY", 12: "NJ", 13: "DC"
        }


class COST239Topology(TopologyBase):
    """COST239 European topology: 11 nodes, 26 bidirectional links.

    A denser European reference network used for generalization testing.
    Structurally different from NSFNET (higher average degree).
    """

    def __init__(self):
        super().__init__("COST239")

    def _build(self):
        # 11 nodes (0-indexed)
        self.graph.add_nodes_from(range(11))

        # 26 bidirectional links with approximate distances (km)
        edges_with_distance = [
            (0, 1, 1200),   # London - Paris
            (0, 2, 1000),   # London - Brussels
            (0, 3, 700),    # London - Amsterdam
            (1, 2, 300),    # Paris - Brussels
            (1, 4, 1100),   # Paris - Zurich
            (2, 3, 200),    # Brussels - Amsterdam
            (2, 4, 700),    # Brussels - Zurich
            (3, 5, 600),    # Amsterdam - Copenhagen
            (3, 7, 400),    # Amsterdam - Berlin
            (4, 6, 800),    # Zurich - Milan
            (4, 9, 700),    # Zurich - Vienna
            (5, 7, 400),    # Copenhagen - Berlin
            (5, 8, 600),    # Copenhagen - Prague
            (6, 9, 500),    # Milan - Vienna
            (6, 10, 800),   # Milan - Zagreb
            (7, 8, 350),    # Berlin - Prague
            (7, 9, 600),    # Berlin - Vienna
            (8, 9, 300),    # Prague - Vienna
            (8, 10, 500),   # Prague - Zagreb
            (9, 10, 350),   # Vienna - Zagreb
            (0, 5, 1000),   # London - Copenhagen
            (1, 6, 900),    # Paris - Milan
            (2, 7, 700),    # Brussels - Berlin
            (3, 8, 800),    # Amsterdam - Prague
            (4, 7, 800),    # Zurich - Berlin
            (6, 8, 600),    # Milan - Prague
        ]

        for u, v, dist in edges_with_distance:
            self.graph.add_edge(u, v, weight=dist)

        self.node_labels = {
            0: "London", 1: "Paris", 2: "Brussels", 3: "Amsterdam",
            4: "Zurich", 5: "Copenhagen", 6: "Milan", 7: "Berlin",
            8: "Prague", 9: "Vienna", 10: "Zagreb"
        }


class RingTopology(TopologyBase):
    """Simple ring topology for generalization testing.

    A structurally simple topology (degree=2 for all nodes) that tests
    whether the GNN can generalize to very different graph structures.
    """

    def __init__(self, num_nodes: int = 6, link_distance: float = 500.0):
        self._num_nodes = num_nodes
        self._link_distance = link_distance
        super().__init__(f"Ring-{num_nodes}")

    def _build(self):
        self.graph.add_nodes_from(range(self._num_nodes))

        for i in range(self._num_nodes):
            j = (i + 1) % self._num_nodes
            self.graph.add_edge(i, j, weight=self._link_distance)

        self.node_labels = {i: f"N{i}" for i in range(self._num_nodes)}


def get_topology(name: str, **kwargs) -> TopologyBase:
    """Factory function to get a topology by name.

    Args:
        name: One of 'nsfnet', 'cost239', 'ring'
        **kwargs: Additional arguments for topology constructors

    Returns:
        Topology instance
    """
    name_lower = name.lower()
    if name_lower == "nsfnet":
        return NSFNETTopology()
    elif name_lower == "cost239":
        return COST239Topology()
    elif name_lower == "ring":
        return RingTopology(**kwargs)
    else:
        raise ValueError(f"Unknown topology: {name}. Choose from: nsfnet, cost239, ring")


if __name__ == "__main__":
    # Quick verification
    for topo_name in ["nsfnet", "cost239", "ring"]:
        topo = get_topology(topo_name)
        print(f"{topo}")
        print(f"  Nodes: {topo.num_nodes}, Edges: {topo.num_edges}")
        print(f"  Edge index shape: {topo.get_edge_index().shape}")
        print(f"  Avg degree: {2 * topo.num_edges / topo.num_nodes:.1f}")

        # Test K-shortest paths
        nodes = list(topo.graph.nodes())
        paths = topo.k_shortest_paths(nodes[0], nodes[-1], k=3)
        print(f"  K=3 paths from {nodes[0]} to {nodes[-1]}: {len(paths)} found")
        for i, p in enumerate(paths):
            print(f"    Path {i}: {p} (length={topo.path_length(p):.0f} km)")
        print()
