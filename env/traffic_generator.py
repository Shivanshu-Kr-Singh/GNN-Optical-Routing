"""
Traffic generator for dynamic RWA simulation.

Generates connection requests following a Poisson arrival process with
exponential holding times — the standard dynamic traffic model in
optical networking literature.

Key parameters:
- load (Erlangs) = arrival_rate × mean_holding_time
- Higher load → more simultaneous active connections → more blocking
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Generator


@dataclass
class ConnectionRequest:
    """A single lightpath connection request.

    Attributes:
        request_id: Unique identifier for this request
        source: Source node ID
        destination: Destination node ID
        arrival_time: Time the request arrives (simulation time units)
        holding_time: Duration the connection is held before teardown
        departure_time: arrival_time + holding_time
    """
    request_id: int
    source: int
    destination: int
    arrival_time: float
    holding_time: float

    @property
    def departure_time(self) -> float:
        return self.arrival_time + self.holding_time


class TrafficGenerator:
    """Generates dynamic traffic for optical network simulation.

    Uses Poisson arrivals (exponential inter-arrival times) and
    exponential holding times. Source-destination pairs are chosen
    uniformly at random from all valid node pairs.

    The offered load in Erlangs is: load = arrival_rate * mean_holding_time

    Args:
        num_nodes: Number of nodes in the network
        load: Offered load in Erlangs
        mean_holding_time: Average connection holding time (default=1.0)
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        num_nodes: int,
        load: float,
        mean_holding_time: float = 1.0,
        seed: Optional[int] = None,
    ):
        self.num_nodes = num_nodes
        self.load = load
        self.mean_holding_time = mean_holding_time

        # Derive arrival rate from load: load = arrival_rate * mean_holding_time
        self.arrival_rate = load / mean_holding_time

        # Mean inter-arrival time = 1 / arrival_rate
        self.mean_inter_arrival = 1.0 / self.arrival_rate

        self.rng = np.random.default_rng(seed)
        self._request_counter = 0
        self._current_time = 0.0

    def reset(self, seed: Optional[int] = None):
        """Reset the generator state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._request_counter = 0
        self._current_time = 0.0

    def _sample_node_pair(self) -> tuple:
        """Sample a random (source, destination) pair, source != destination."""
        source = self.rng.integers(0, self.num_nodes)
        destination = self.rng.integers(0, self.num_nodes - 1)
        # Shift to avoid source == destination
        if destination >= source:
            destination += 1
        return int(source), int(destination)

    def generate_request(self) -> ConnectionRequest:
        """Generate the next connection request.

        Returns:
            A ConnectionRequest with Poisson arrival time and
            exponential holding time.
        """
        # Exponential inter-arrival time (Poisson process)
        inter_arrival = self.rng.exponential(self.mean_inter_arrival)
        self._current_time += inter_arrival

        # Exponential holding time
        holding_time = self.rng.exponential(self.mean_holding_time)

        # Random source-destination pair
        source, destination = self._sample_node_pair()

        request = ConnectionRequest(
            request_id=self._request_counter,
            source=source,
            destination=destination,
            arrival_time=self._current_time,
            holding_time=holding_time,
        )

        self._request_counter += 1
        return request

    def generate_batch(self, num_requests: int) -> list:
        """Generate a batch of sequential connection requests.

        Args:
            num_requests: Number of requests to generate

        Returns:
            List of ConnectionRequest objects in arrival order
        """
        return [self.generate_request() for _ in range(num_requests)]

    def generate_stream(self, num_requests: int) -> Generator[ConnectionRequest, None, None]:
        """Generate a stream of connection requests (generator/iterator).

        Args:
            num_requests: Number of requests to yield

        Yields:
            ConnectionRequest objects one at a time
        """
        for _ in range(num_requests):
            yield self.generate_request()

    @property
    def current_time(self) -> float:
        """Current simulation time."""
        return self._current_time

    @property
    def total_requests_generated(self) -> int:
        """Total number of requests generated so far."""
        return self._request_counter

    def __repr__(self):
        return (
            f"TrafficGenerator(nodes={self.num_nodes}, load={self.load:.1f} Erlangs, "
            f"arrival_rate={self.arrival_rate:.3f}, mean_ht={self.mean_holding_time:.1f})"
        )


if __name__ == "__main__":
    # Quick validation: generate traffic and check statistics
    gen = TrafficGenerator(num_nodes=14, load=50.0, mean_holding_time=1.0, seed=42)
    print(gen)

    requests = gen.generate_batch(10000)

    # Verify statistics
    inter_arrivals = [
        requests[i].arrival_time - requests[i - 1].arrival_time
        for i in range(1, len(requests))
    ]
    holding_times = [r.holding_time for r in requests]

    print(f"\nGenerated {len(requests)} requests")
    print(f"  Time span: 0 to {requests[-1].arrival_time:.2f}")
    print(f"  Mean inter-arrival: {np.mean(inter_arrivals):.4f} "
          f"(expected: {gen.mean_inter_arrival:.4f})")
    print(f"  Mean holding time: {np.mean(holding_times):.4f} "
          f"(expected: {gen.mean_holding_time:.4f})")
    print(f"  Empirical arrival rate: {1.0 / np.mean(inter_arrivals):.2f} "
          f"(expected: {gen.arrival_rate:.2f})")

    # Check source/destination distribution
    sources = [r.source for r in requests]
    destinations = [r.destination for r in requests]
    print(f"  Source range: [{min(sources)}, {max(sources)}]")
    print(f"  Destination range: [{min(destinations)}, {max(destinations)}]")
    print(f"  No self-loops: {all(r.source != r.destination for r in requests)}")
