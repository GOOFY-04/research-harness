import pytest


def _case():
    return dict(
        nx=64,
        ny=36,
        square_center=[16, 18],
        square_size=5,
        uin=0.03,
        re=30.0,
        n_steps=99,
        warmup_steps=16,
        sample_every=4,
    )


def test_periodic_wake_symmetry_without_transverse_seed():
    np = pytest.importorskip("numpy")
    pytest.importorskip("numba")
    from harness.benchmarks.square_wake import simulate

    case = _case()
    steps, coeff, u, v = simulate(case, perturb=0.0)
    np.testing.assert_array_equal(steps, np.arange(16, 99, 4))
    assert coeff.shape == (len(steps), 2)
    assert np.mean(coeff[:, 0]) > 0
    np.testing.assert_allclose(coeff[:, 1], 0, atol=1e-9)
    np.testing.assert_allclose(u[16:21, 14:19], 0)
    np.testing.assert_allclose(v[16:21, 14:19], 0)
    np.testing.assert_allclose(u[:, 0], case["uin"])
    np.testing.assert_allclose(v[:, 0], 0)
    np.testing.assert_allclose(u[:, -1], u[:, -2])


def test_perturbed_wake_has_lateral_forces_and_sampling_does_not_change_physics():
    np = pytest.importorskip("numpy")
    pytest.importorskip("numba")
    from harness.benchmarks.square_wake import simulate

    case = _case()
    steps, coeff, u, v = simulate(case)
    _, full, a, b = simulate({**case, "warmup_steps": 0, "sample_every": 1})
    np.testing.assert_array_equal(coeff, full[steps])
    np.testing.assert_array_equal([u, v], [a, b])
    assert np.max(abs(coeff[:, 1])) > 1e-6
    for key, value in (("re", 0), ("n_steps", 12), ("uin", np.nan), ("sample_every", 0), ("nx", 4.5)):
        with pytest.raises(ValueError):
            simulate({**case, key: value})
