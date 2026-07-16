"""Cluster provisioning backends.

The scheduler talks to the world through :class:`ClusterProvider`. Swapping the
implementation is all it takes to move from a deterministic in-memory simulation
to real Kubernetes / cloud GPU node pools — the autoscaling logic never changes.
"""

from __future__ import annotations

import abc

from .models import GpuNode, NodeState


class ClusterProvider(abc.ABC):
    """Provision and reclaim H100 nodes.

    Implementations must be non-blocking with respect to the scheduler clock:
    :meth:`provision` returns immediately with ``BOOTING`` nodes, and those nodes
    flip to ``READY`` only once ``t >= node.booted_at`` (see :meth:`refresh`).
    """

    def __init__(self, gpus_per_node: int, boot_seconds: float) -> None:
        self.gpus_per_node = gpus_per_node
        self.boot_seconds = boot_seconds

    @abc.abstractmethod
    def provision(self, count: int, t: float) -> list[GpuNode]:
        """Request ``count`` new nodes; return the freshly-created BOOTING nodes."""

    @abc.abstractmethod
    def terminate(self, node: GpuNode, t: float) -> None:
        """Reclaim a node (typically after it has drained)."""

    @abc.abstractmethod
    def nodes(self) -> list[GpuNode]:
        """All non-terminated nodes currently known to the provider."""

    def refresh(self, t: float) -> None:
        """Advance node lifecycle state to time ``t`` (BOOTING -> READY)."""
        for n in self.nodes():
            if n.state is NodeState.BOOTING and t >= n.booted_at:
                n.state = NodeState.READY


class MockProvider(ClusterProvider):
    """Deterministic in-memory provider used by the simulator and tests.

    Models finite cloud capacity via ``capacity`` (max concurrent nodes) so the
    autoscaler has to cope with provisioning that can be partially fulfilled — the
    same failure mode you hit requesting 128 H100s in a busy region.
    """

    def __init__(
        self,
        gpus_per_node: int,
        boot_seconds: float,
        capacity: int | None = None,
    ) -> None:
        super().__init__(gpus_per_node, boot_seconds)
        self.capacity = capacity
        self._nodes: list[GpuNode] = []
        self.provision_calls = 0
        self.nodes_provisioned = 0

    def _live_count(self) -> int:
        return sum(1 for n in self._nodes if n.state is not NodeState.TERMINATED)

    def provision(self, count: int, t: float) -> list[GpuNode]:
        if count <= 0:
            return []
        self.provision_calls += 1
        if self.capacity is not None:
            available = max(0, self.capacity - self._live_count())
            count = min(count, available)
        created: list[GpuNode] = []
        for _ in range(count):
            node = GpuNode(
                gpus_total=self.gpus_per_node,
                provisioned_at=t,
                booted_at=t + self.boot_seconds,
                state=NodeState.BOOTING,
            )
            self._nodes.append(node)
            created.append(node)
        self.nodes_provisioned += len(created)
        return created

    def terminate(self, node: GpuNode, t: float) -> None:
        node.state = NodeState.TERMINATED
        node.terminated_at = t
        node.gpus_used = 0

    def nodes(self) -> list[GpuNode]:
        return [n for n in self._nodes if n.state is not NodeState.TERMINATED]
