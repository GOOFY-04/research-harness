import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.integrate import cumulative_trapezoid

from harness.benchmarks.compact_star import ColdSequence


@pytest.fixture(scope="module")
def stars():
    return ColdSequence(nodes=56)


def test_normalization_and_independent_enclosed_mass_integral(stars):
    f = np.array([.2, .45, .8, .94])[:, None]
    x = np.linspace(0., 1., 1001)
    d, m = stars.predict(f, x)
    assert np.all(np.diff(stars.radius_at(f, 1., 3800), axis=0) < 0)
    assert np.all(d[:, 0] == 1) and np.all(d[:, -1] < 1e-7)
    assert np.all(m[:, 0] == 0) and np.all(m[:, -1] == 1)
    assert np.all(np.diff(d) < 1e-6) and np.all(np.diff(m) >= -1e-6)
    integral = cumulative_trapezoid(d*x**2, x, axis=1, initial=0.)
    np.testing.assert_allclose(m, integral / integral[:, -1:], atol=4e-5)


def test_recovers_both_scales_from_partial_fragments(stars):
    masses = np.array([.32, .55, .73, 1.06, 1.25])
    radius = stars.radius_at(masses, 1.39, 3735.)
    observations = np.stack([masses, radius, np.full(5, .01), np.full(5, 130.)], axis=1)
    x = np.array([.17, .4, .68, .55, .42])
    d, m = stars.predict(masses / 1.39, x)
    d[:2] = np.nan
    m[2:] = np.nan
    fragments = np.stack([masses, x, d, m, np.full(5, .01), np.full(5, .02)], axis=1)
    limit, scale, residual = stars.fit(observations, fragments, 1.31, weight=3.)
    assert limit == pytest.approx(1.39, abs=1e-7)
    assert scale == pytest.approx(3735., abs=1e-5)
    assert residual.shape == (15,)
    np.testing.assert_allclose(residual, 0., atol=1e-6)
    for field, bad in ((0, -1.), (1, 1.03), (3, np.inf), (4, 0.), (5, np.nan)):
        modified = fragments.copy()
        modified[0, field] = bad
        with pytest.raises(ValueError):
            stars.fit(observations, modified, 1.31)


def test_no_extrapolation_or_silent_clipping(stars):
    for x, f in ((-1., .2), (.5, np.nan), (.25, 1.), (1.01, .7)):
        with pytest.raises(ValueError):
            stars.predict(f, x)
    with pytest.raises(ValueError):
        stars.radius_at([.2, 1.5], 1.4, 3900.)
    with pytest.raises(ValueError):
        ColdSequence(surface=0.)
    with pytest.raises(ValueError):
        stars.fit([[.5, 8000., 1., 1.]], [], 1.)
