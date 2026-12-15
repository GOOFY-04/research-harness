"""Build n-step critic targets for one continuous-control environment."""

from collections import deque
from typing import NamedTuple

import numpy as np


class ReplayTarget(NamedTuple):
    state: np.ndarray
    action: np.ndarray
    reward: float
    successor: np.ndarray
    discount: float
    steps: int


class NStepReturns:
    """Emit one target for each action, including shorter windows at episode boundaries.

    Use reward + discount * value(successor) as the critic target. Pass the
    final observation before resetting the environment at a time limit.
    """

    def __init__(self, horizon, gamma):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Expected a positive integer horizon")
        if not 0 <= gamma <= 1:
            raise ValueError("Discount must be in [0, 1]")
        self.horizon = horizon
        self.gamma = float(gamma)
        self._pending = deque()

    def add(self, state, action, reward, successor, *, terminated, truncated):
        """Collect one transition and return the targets that can now be evaluated."""
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("Cannot replay a non-finite reward")
        # Environment and actor buffers may be overwritten on the next call.
        self._pending.append((np.array(state, copy=True), np.array(action, copy=True), reward))
        if not (terminated or truncated) and len(self._pending) < self.horizon:
            return []
        after = np.array(successor, copy=True)
        total = 0.0
        discount = 0.0 if terminated else 1.0
        targets = []
        for steps, (first, control, current) in enumerate(reversed(self._pending), start=1):
            total = current + self.gamma * total
            discount *= self.gamma
            if terminated or truncated or steps == self.horizon:
                targets.append(ReplayTarget(first, control, total, after, discount, steps))
        if terminated or truncated:
            self._pending.clear()
            targets.reverse()
        else:
            self._pending.popleft()
        return targets
