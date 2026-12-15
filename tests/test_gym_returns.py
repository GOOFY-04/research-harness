import pytest

from harness.benchmarks.gym_returns import NStepReturns


@pytest.mark.parametrize("terminal", [True, False])
def test_n_step_flush_distinguishes_time_limits_from_terminal_states(terminal):
    returns = NStepReturns(3, .5)
    state = [0]
    for i in range(3):
        state[0] = i
        batch = returns.add(state, [2 * i], i + 1, [i + 1], terminated=False, truncated=False)
        if i < 2:
            assert not batch
    first, = batch
    assert first.state.tolist() == [0]
    assert first.reward == 2.75
    assert first.discount == .125
    assert first.successor.tolist() == [3]
    tail = returns.add([3], [6], 4, [4], terminated=terminal, truncated=not terminal)
    assert [row.steps for row in tail] == [3, 2, 1]
    assert [row.action.item() for row in tail] == [2, 4, 6]
    assert [row.reward for row in tail] == [4.5, 5, 4]
    assert [row.discount for row in tail] == ([0.] * 3 if terminal else [.125, .25, .5])
    assert all(row.successor.item() == 4 for row in tail)
    only, = returns.add([0], [1], 8., [1], terminated=False, truncated=True)
    assert only.reward == 8. and only.discount == .5 and only.steps == 1


def test_one_step_replay_and_zero_discount():
    replay = NStepReturns(1, 0.)
    for i in range(3):
        sample, = replay.add([i], [i], i, [i+1], terminated=False, truncated=False)
        assert sample.reward == i and sample.discount == 0. and sample.steps == 1
