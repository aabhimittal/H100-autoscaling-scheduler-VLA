"""Priority job queue.

Jobs are ordered by (priority ascending, submitted_at ascending) so high-priority
work jumps ahead but ties break FIFO — no starvation within a priority band.
"""

from __future__ import annotations

import heapq
import itertools

from .models import SimulationJob


class JobQueue:
    """A stable priority queue of :class:`SimulationJob`."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, float, int, SimulationJob]] = []
        self._counter = itertools.count()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def submit(self, job: SimulationJob) -> None:
        seq = next(self._counter)
        heapq.heappush(self._heap, (job.priority, job.submitted_at, seq, job))

    def peek(self) -> SimulationJob | None:
        return self._heap[0][3] if self._heap else None

    def pop(self) -> SimulationJob:
        return heapq.heappop(self._heap)[3]

    def remove(self, job: SimulationJob) -> bool:
        """Remove a specific job (used by backfill). O(n), queue sizes are small."""
        for i, item in enumerate(self._heap):
            if item[3] is job:
                self._heap[i] = self._heap[-1]
                self._heap.pop()
                if i < len(self._heap):
                    heapq.heapify(self._heap)
                return True
        return False

    def pending_gpu_demand(self) -> int:
        return sum(item[3].gpus for item in self._heap)

    def snapshot(self) -> list[SimulationJob]:
        """Jobs in priority order (does not mutate the queue)."""
        return [item[3] for item in sorted(self._heap)]
