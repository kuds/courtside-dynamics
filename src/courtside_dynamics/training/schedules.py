"""Learning-rate schedules that Stable-Baselines3 does not have."""

from __future__ import annotations


class HoldThenFall:
    """Hold a rate for the first part of the training, then lower it to 0.

    ``hold`` is the share of the training steps during which the rate stays
    at ``rate``. From there it falls in a straight line and reaches 0 with
    the last step. SB3 passes the share of the training that is left.
    """

    def __init__(self, rate: float, hold: float) -> None:
        if not 0.0 <= hold < 1.0:
            raise ValueError(f"hold must be in [0, 1), got {hold!r}")
        self.rate = rate
        self.hold = hold

    def __call__(self, remaining: float) -> float:
        return self.rate * min(1.0, remaining / (1.0 - self.hold))

    def __repr__(self) -> str:
        return f"HoldThenFall(rate={self.rate}, hold={self.hold})"
