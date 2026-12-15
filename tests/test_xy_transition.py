import pytest


@pytest.fixture
def xy():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from harness.benchmarks import xy_transition

    return xy_transition


def test_ordered_xy_state_and_overrelaxation_conserve_energy(xy):
    import numpy as np

    rng = np.random.default_rng(1234)
    state = xy.PeriodicXY(np.zeros((12, 12)), rng)
    sample, profile = state.observe(0.9, np.arange(1, 6))
    np.testing.assert_allclose(sample[:3], [1, 0, 144])
    np.testing.assert_allclose(profile, 1)
    state = xy.PeriodicXY(rng.uniform(-np.pi, np.pi, size=(12, 12)), rng)

    def energy():
        return (state.spin[state.bonds] * state.spin.conj()[:, None]).real.sum()

    initial = energy()
    state.local(0.9, 1.0, reflect=True)
    assert energy() == pytest.approx(initial, abs=1e-11)
    state.wolff(0.9)
    np.testing.assert_allclose(abs(state.spin), 1.0, atol=1e-12)
    with pytest.raises(ValueError):
        xy.PeriodicXY(np.zeros((5, 5)), rng)


def test_both_finite_size_sweeps_recover_known_offset_and_temperature(xy):
    import numpy as np

    sizes = np.array([12, 18, 24, 30, 36])
    T = np.array([0.83, 0.9, 0.96])
    offset = 1.75
    for response in (False, True):
        L = sizes
        x = np.log(L) + offset
        obs = np.ones((len(sizes), len(T))) * 0.45
        if response:
            obs[:, 1] = 0.7 * L**1.75 * x**0.125
        else:
            obs[:, 1] = 2 * T[1] / np.pi * (1 + 0.5 / x)
        fit, trace = xy.sweep(obs, sizes, T, response)
        assert trace.shape == (3, 3)
        np.testing.assert_allclose(fit[:, 0], T[1])
        np.testing.assert_allclose(fit[:, 1], offset, atol=2e-5)
        np.testing.assert_allclose(fit[:, 2], 0, atol=1e-6)


def test_measurement_blocks_and_delete_one_recipes(xy):
    import numpy as np

    rng = np.random.default_rng(155)
    plan = dict(
        warmup_passes=4,
        sampling_passes=17,
        sampling_stride=1,
        probe_stride=2,
        local_stage_repeats=1,
        reflection_stage_repeats=1,
        cluster_stage_repeats=1,
        metropolis_proposal_width=1.0,
    )
    sizes, T, r = np.array([8, 10, 12]), np.array([0.35, 0.4, 0.45]), np.array([1.0, 2.0, 3.0])
    blocks = np.array([[xy.sample(np.zeros((L, L)), temp, plan, rng, r) for temp in T] for L in sizes])
    np.testing.assert_allclose(blocks[:, :, :, 4].sum(axis=2), 17)
    np.testing.assert_allclose(blocks[:, :, :, 5].sum(axis=2), 9)
    data, summary, diag = xy.estimate(blocks[:, :, :, :5], blocks[-1, :, :, 5:], sizes, T, r, (1, 3))
    assert diag["jackknife_block_count"] == 4
    assert diag["preferred_transition_temperature"] == summary["transition_temperature_estimate"]
    assert len(diag["transition_component_uncertainties"]) == 5
    assert all(np.isfinite(part).all() for part in data)
