import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from harness.benchmarks.variational_rates import actions, curvature, estimate, oscillator  # noqa: E402


PARAMS = dict(
    R_kJ_mol_K=0.0083144626,
    hc_kJ_mol_per_cm=0.01196265656,
    frequency_scale_cm1_per_sqrt_kj_mol_coord2=95.0,
    hc_over_kB_K_cm=1.4387769,
    kB_over_h_s_per_K=2.0836619e10,
    semiclassical_action_scale=1.24,
)


def _surface(offset=0.0):
    x = np.linspace(-1.0, 1.0, 41)
    y = np.linspace(-0.5, 0.5, 15)
    v = offset + 30 * (1.0 - x[:, None] ** 2) ** 2 + 45 * y[None, :] ** 2
    return x + 1.0, v, y, (x, y, v), np.ones((2, len(x))), np.array([180.0, 300.0, 500.0]), PARAMS


def test_exact_harmonic_fit_and_low_temperature_limit():
    _, v, y, *_ = _surface()
    np.testing.assert_allclose(curvature(y, v), 90.0)
    cold = oscillator([800.0], [1.0], PARAMS)
    np.testing.assert_allclose(cold, 0.5 * PARAMS["hc_kJ_mol_per_cm"] * 800.0)


def test_shift_invariance_and_rate_order():
    a = estimate(*_surface())
    b = estimate(*_surface(42.0))
    for key in ("free", "local", "variational", "kappa", "enhanced", "act", "two"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-8)
    assert np.all(a["local_rate"] >= a["opt_rate"])
    assert np.all(a["enhanced"] >= a["opt_rate"])
    assert np.all(a["trans"] >= a["corr"])
    assert np.all(np.diff(a["act"]) <= 0.0)
    assert np.all(np.diff(a["path"][:, :, 0], axis=1) > 0.0)


def test_fixed_energy_action_scales_with_square_root_of_mass():
    s, v, y, grid, m, *_ = _surface()
    u, w, path = actions(s, v[:, len(y) // 2], m, grid, np.array([2.0, 12.0]), 1.0)
    a, b, _ = actions(s, v[:, len(y) // 2], 4 * m, grid, np.array([2.0, 12.0]), 1.0)
    np.testing.assert_allclose(2 * u, a)
    np.testing.assert_allclose(2 * w, b)
    np.testing.assert_allclose(u, w, atol=1e-9)
    np.testing.assert_allclose(path[:, :, 1], 0.0)


def test_unsupported_inputs():
    args = list(_surface())
    args[4][0, 2] = 0.0
    with pytest.raises(ValueError):
        estimate(*args)
    with pytest.raises(ValueError):
        oscillator([0.0], [300.0], PARAMS)
    args = list(_surface())
    args[1] = np.zeros_like(args[1])
    with pytest.raises(ValueError):
        estimate(*args)
