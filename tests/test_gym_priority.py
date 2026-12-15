import numpy as np
import pytest

from harness.benchmarks.gym_priority import PairSampler
from harness.benchmarks import gym_paired


class Fixed:
    def __init__(self, draws):
        self.draws = np.array(draws)

    def integers(self, n, size):
        assert len(self.draws) == size and self.draws.max() < n
        return self.draws


def test_proposals_are_unchanged_and_short_spans_can_win():
    priority = PairSampler(4, Fixed([1, 2, 3, 0]), 0.5)
    for k, pair in enumerate([(1.5, 2), (1.1, 1), (1, 1), (-1, 1)]):
        assert priority.add(*pair) == k
    source = np.zeros(8, dtype=int)
    assert priority.select(source).tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    assert not source.any()
    assert priority.counts() == dict(uniform=4, paired=4, replaced=1, ties=2)


@pytest.mark.parametrize("gamma", [0.0, 1.0, 0.9999999999])
def test_ring_replacement_and_batch_bounds(gamma):
    priority = PairSampler(2, Fixed([1]), gamma)
    assert priority.add(10.0, 2) == 0
    with pytest.raises(ValueError):
        priority.select([0, 1])
    assert priority.add(-1.0, 2) == 1
    assert priority.add(-10.0, 2) == 0
    assert priority.select([0, 0]).tolist() == [0, 1]
    for invalid in ([0], [], [0, 2], [0, -1], [0.0, 0.0], [True, False], [[0, 1]]):
        with pytest.raises(ValueError):
            priority.select(invalid)
    for pair in [(np.nan, 3), (np.inf, 3), (0.0, False), (1.0, 0)]:
        with pytest.raises(ValueError):
            priority.add(*pair)


def test_unbiased_uniform_part_and_distribution_on_ordered_priorities():
    rng = np.random.default_rng(777)
    s = PairSampler(4, np.random.default_rng(123), 0.99)
    for v in range(4):
        s.add(v, 1)
    proposals = rng.integers(4, size=120000)
    ids = s.select(proposals)
    np.testing.assert_array_equal(ids[:60000], proposals[:60000])
    np.testing.assert_allclose(
        np.bincount(ids[60000:]) / 60000, np.array([1, 3, 5, 7]) / 16, atol=0.008
    )


def _records():
    plan = dict(
        budget=30,
        category="dmc_state",
        sampler={"mode": "paired-return-nstep"},
        replay_batch_size=4,
        updates_per_step=1,
        warmup_steps=0,
        actor_every=3,
        priority_sha256="a" * 64,
    )

    def totals(step):
        return dict(
            uniform=2 * step,
            paired=2 * step,
            replaced=step,
            ties=step // 2,
            critic_updates=step,
            actor_updates=step // 3,
        )

    logs = dict(
        priority_sha256=plan["priority_sha256"],
        samples=dict(batch=4, **totals(30)),
        rounds=[dict(step=t, critic_samples=t * 4, **totals(t)) for t in [15, 30]],
    )
    return plan, logs


@pytest.mark.parametrize(
    "field,value",
    [
        ("uniform", 120),
        ("paired", 57),
        ("replaced", 50),
        ("ties", False),
        ("ties", -1),
        ("replaced", 29),
    ],
)
def test_count_trajectories_and_totals(field, value):
    plan, frozen = _records()
    gym_paired._check_update_counts(plan, frozen)
    frozen["samples"][field] = value
    with pytest.raises(ValueError):
        gym_paired._check_update_counts(plan, frozen)


def test_low_counts_and_edits_to_registration_cannot_pass():
    plan, frozen = _records()
    for changes in (
        dict(priority_sha256="b" * 64),
        dict(replay_batch_size=3),
        dict(priority_sha256=None),
    ):
        with pytest.raises(ValueError):
            gym_paired._check_update_counts(plan | changes, frozen)
    frozen["rounds"][0].update(replaced=1, ties=1)
    with pytest.raises(ValueError, match="decrease"):
        gym_paired._check_update_counts(plan, frozen)
