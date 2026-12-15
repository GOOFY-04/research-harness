"""Bounded return-based replay using pairs of independent proposals."""

import math

import numpy as np


class PairSampler:
    """Keep half a critic batch uniform and choose the rest from pairs.

    For a full buffer of n transitions, the marginal chance of a transition
    at a randomly chosen position lies between 0.5/n and 1.5/n. Each paired
    position can only select a transition if at least one proposal hits it.
    The policy sampler need not use this distribution. No critic estimate,
    evaluation return or future episode score enters the priority.
    """

    def __init__(self, capacity, rng, gamma):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Expected a positive replay capacity")
        if type(gamma) not in (float, int) or not 0 <= gamma <= 1:
            raise ValueError("Expected a discount in [0, 1]")
        self._scores = np.empty(capacity, dtype=float)
        self._gamma = gamma
        self._rng = rng
        self._insertions = 0
        self._uniform = self._paired = self._replaced = self._ties = 0

    def add(self, discounted_reward, steps):
        """Insert in the same order as the circular buffer, scaling for short spans."""
        if type(steps) is not int or steps <= 0 or not math.isfinite(discounted_reward):
            raise ValueError("Expected a finite reward and a positive integer span")
        if self._gamma in (0, 1):
            scale = steps if self._gamma else 1
        else:
            scale = -math.expm1(steps * math.log(self._gamma)) / (1 - self._gamma)
        index = self._insertions % len(self._scores)
        self._scores[index] = discounted_reward / scale
        self._insertions += 1
        return index

    def select(self, uniform):
        """Accept an even batch of IID uniform proposals without changing its array."""
        ids = np.asarray(uniform)
        n = min(self._insertions, len(self._scores))
        if (
            ids.ndim != 1
            or not ids.size
            or ids.size % 2
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= n
        ):
            raise ValueError("Expected an even batch of valid uniform replay indices")
        result = ids.astype(np.intp, copy=True)
        half = len(result) // 2
        first = result[half:]
        other = self._rng.integers(n, size=half)
        left, right = self._scores[first], self._scores[other]
        replace = right > left
        first[replace] = other[replace]
        self._uniform += half
        self._paired += half
        self._replaced += int(np.count_nonzero(replace))
        self._ties += int(np.count_nonzero(right == left))
        return result

    def counts(self):
        return dict(
            uniform=self._uniform, paired=self._paired, replaced=self._replaced, ties=self._ties
        )
