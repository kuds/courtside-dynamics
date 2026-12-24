"""HoldThenFall keeps its rate, then lowers it to 0, and survives a save."""

import pickle

import numpy as np
import pytest

from courtside_dynamics.training.schedules import HoldThenFall


def test_the_rate_is_held_then_falls_to_zero():
    hold, total, rollout = 983_040, 3_006_464, 8_192
    schedule = HoldThenFall(3e-4, hold / total)
    rates = [schedule(1.0 - s / total) for s in range(rollout, total + 1, rollout)]
    # Not nearly: the runs must be the same up to there.
    assert set(rates[:120]) == {3e-4}
    assert (np.diff(rates[119:]) < 0).all() and rates[-1] == 0.0


def test_the_schedule_can_be_saved_and_says_what_it_is():
    schedule = pickle.loads(pickle.dumps(HoldThenFall(3e-4, 0.25)))
    assert repr(schedule) == "HoldThenFall(rate=0.0003, hold=0.25)"
    for hold in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="hold"):
            HoldThenFall(3e-4, hold)
