"""Time-left estimate for an indexing run, shown in the plugin while it indexes."""

from __future__ import annotations

import threading
import time
from typing import Callable


class IndexEta:
    """Estimates the time left from how fast the number of pending presets shrinks.

    Uses the average speed since the last point where the pending count grew (start of the
    run, or the library scan / a feature migration adding work). Rendering dominates the run
    and the embed rounds between render rounds are part of the measured wall time, so
    ``pending / speed`` covers both. The time is measured up to *now*, so a stall makes the
    estimate grow instead of freezing it.
    """

    MIN_ELAPSED_SEC = 15.0  # before this the speed is mostly worker start-up noise
    MIN_DONE = 10  # presets finished since the reference point

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._ref: tuple[float, int] | None = None  # (time, pending) where the measurement starts
        self._pending: int | None = None

    def update(self, pending: int) -> None:
        pending = max(0, int(pending))
        with self._lock:
            if self._ref is None or pending > self._ref[1]:
                self._ref = (self._clock(), pending)  # work was added: measure from here
            self._pending = pending

    def eta_seconds(self) -> int | None:
        """Seconds left, 0 when only the final save is left, None while still measuring."""
        with self._lock:
            if self._ref is None or self._pending is None:
                return None
            t0, pending0 = self._ref
            pending = self._pending
        if pending == 0:
            return 0 if pending0 > 0 else None  # 0 = all rendered, saving; None = nothing measured yet
        done = pending0 - pending
        elapsed = self._clock() - t0
        if elapsed < self.MIN_ELAPSED_SEC or done < min(self.MIN_DONE, max(1, pending0 // 2)):
            return None
        return int(round(pending * elapsed / done))
