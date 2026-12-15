import pytest


@pytest.fixture
def optics():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from harness.benchmarks import optical_slab

    return optical_slab


def test_passive_slab_round_trip_recovers_both_signs(optics):
    import numpy as np

    lam = np.linspace(1200, 1700, 101)
    thickness = np.array([80.0, 95.0])
    ep = optics.response(lam, np.array([[1.3, 0.02, 0.36, 1370, 0.09], [1.1, 0.03, 0.45, 1420, 0.1]]))
    mu = optics.response(lam, np.array([[0.8, 0.01, 0.17, 1435, 0.06], [0.9, 0.01, 0.2, 1480, 0.07]]))
    t, r, n, z = optics.slab(ep, mu, lam, thickness)
    assert np.any(n.real < 0) and np.any(n.real > 0)
    assert np.min(n.imag) > 0 and np.min(z.real) > 0
    N, Z = optics.retrieve(t, r, lam, thickness)
    np.testing.assert_allclose(N, n, atol=1e-10)
    np.testing.assert_allclose(Z, z, atol=1e-10)
    np.testing.assert_allclose(optics.response(lam, optics.fit_poles(lam, N / Z)), ep, atol=1e-7)


def test_slab_summary_uses_grid_and_no_band_minimum(optics):
    import numpy as np

    lam = np.array([450.0, 480.0, 510.0, 540.0])
    empty = optics.band(lam, np.array([2.0, 0.1, 0.5, 1.0]))
    assert empty["band_width_nm"] == 0 and empty["negative_fraction_of_grid"] == 0
    assert empty["negative_band_center_nm"] == 480
    band = optics.band(lam, np.array([-0.1, 0.2, 0.0, -0.2]))
    assert band["band_width_nm"] == 90 and band["negative_fraction_of_grid"] == 0.5


def test_fold_predictions_ignore_omitted_poles(optics):
    import numpy as np

    rng = np.random.default_rng(331)
    lam = np.linspace(1300, 1650, 18)
    d = np.array([120.0])
    X = rng.normal(size=(7, 5))
    electric = np.tile([1.3, 0.02, 0.3, 1410.0, 0.1], (7, 1))
    magnetic = np.tile([0.9, 0.01, 0.2, 1490.0, 0.07], (7, 1))

    def predict():
        return optics.predict(
            lam, X, (electric, magnetic), np.arange(6), X[-1:], d, optics.FAMILIES[-1]
        )

    expected = predict()
    electric[-1] = magnetic[-1] = np.nan
    np.testing.assert_array_equal(expected, predict())
