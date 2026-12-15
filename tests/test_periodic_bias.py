import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from harness.benchmarks.periodic_bias import (  # noqa: E402
    averaged,
    basins,
    distance,
    nodes,
    replicas,
    surface,
)


def test_grid_orientation_translation_and_periodicity():
    angle = nodes(72)
    assert np.degrees(angle[[0, -1]]).tolist() == pytest.approx([-177.5, 177.5])
    a = np.array([[angle[6], angle[24], 0.8]])
    f = surface(a, 0.2, 12.0)
    assert f.shape == (72, 72)
    assert np.unravel_index(f.argmin(), f.shape) == (6, 24)
    assert f.min() == 0.0
    np.testing.assert_allclose(surface(a + [2 * np.pi, -4 * np.pi, 0.0], 0.2, 12.0), f, atol=1e-12)
    assert np.degrees(distance(angle[0], angle[-1])) == pytest.approx(5.0)


def test_counted_hills_reproduce_explicit_time_averages():
    rng = np.random.default_rng(141)
    a = rng.uniform(-np.pi, np.pi, size=(3, 43, 3))
    a[:, :, 2] = rng.uniform(0.2, 1.0, size=a.shape[:2])
    before = a.copy()
    grids = [surface(x[:j], 0.18, 12.0) for x in a for j in np.linspace(21, 43, 8).astype(int)]
    plain = np.mean(grids, axis=0)
    expected = plain - plain.min()
    np.testing.assert_allclose(averaged(a, 0.18, 12.0, frames=8), expected, atol=1e-12)
    np.testing.assert_array_equal(before, a)


def test_distinct_basins_across_the_seam():
    plane = np.full((72, 72), 10.0)
    plane[0, 4] = 0.0
    plane[-2, 4] = 0.2
    plane[36, 10] = 2.0
    found = basins(plane, spacing_degrees=35, limit=2)
    assert found[0] == pytest.approx((-177.5, -157.5, 0.0))
    assert found[1] == pytest.approx((2.5, -127.5, 2.0))


def test_reject_bad_history_and_excessive_or_overlapping_runs():
    with pytest.raises(ValueError):
        surface([[1.0, 2.0, 0.0]], 0.18, 12.0)
    with pytest.raises(ValueError):
        averaged(np.zeros((1, 3, 3)), 0.18, 12.0, frames=8)
    for seeds in ([1, 2], [1, 1], [1, 3, 5, 7]):
        with pytest.raises(ValueError):
            replicas(None, dict(n_hills=60000, frequency=250), seeds)
