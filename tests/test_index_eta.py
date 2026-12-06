"""IndexEta: time-left estimate shown in the plugin while indexing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.index_eta import IndexEta  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_none_until_measured() -> None:
    clock = FakeClock()
    eta = IndexEta(clock)
    assert eta.eta_seconds() is None
    eta.update(100)
    assert eta.eta_seconds() is None
    clock.t += 5.0
    eta.update(90)  # 10 done, but only 5 s in
    assert eta.eta_seconds() is None


def test_linear_rate() -> None:
    clock = FakeClock()
    eta = IndexEta(clock)
    eta.update(1000)
    clock.t += 60.0
    eta.update(900)  # 100 per minute -> 900 left = 9 min
    assert eta.eta_seconds() == 540


def test_stall_grows_estimate() -> None:
    clock = FakeClock()
    eta = IndexEta(clock)
    eta.update(1000)
    clock.t += 60.0
    eta.update(900)
    first = eta.eta_seconds()
    clock.t += 60.0  # nothing finished for a minute
    assert eta.eta_seconds() > first


def test_added_work_restarts_measurement() -> None:
    clock = FakeClock()
    eta = IndexEta(clock)
    eta.update(0)  # empty DB before the library scan
    assert eta.eta_seconds() is None  # nothing to estimate yet, not "done"
    clock.t += 30.0
    eta.update(500)  # scan found presets
    assert eta.eta_seconds() is None
    clock.t += 20.0
    eta.update(450)  # 50 in 20 s -> 450 left = 180 s
    assert eta.eta_seconds() == 180


def test_zero_when_only_saving_left() -> None:
    clock = FakeClock()
    eta = IndexEta(clock)
    eta.update(20)
    clock.t += 30.0
    eta.update(0)
    assert eta.eta_seconds() == 0


def test_small_run_needs_fewer_samples() -> None:
    clock = FakeClock()
    eta = IndexEta(clock)
    eta.update(4)
    clock.t += 20.0
    eta.update(3)  # 1 of 4: not enough
    assert eta.eta_seconds() is None
    eta.update(2)  # half of a small run is enough: 2 in 20 s -> 2 left = 20 s
    assert eta.eta_seconds() == 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
