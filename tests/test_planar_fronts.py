import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from harness.benchmarks.planar_fronts import recover, slice_fronts  # noqa: E402


@pytest.mark.parametrize("coupled", [True, False])
def test_moving_front_recovery_with_irregular_noisy_samples(coupled):
    rng = np.random.default_rng(742)
    t = rng.random(3200)
    x, y = rng.uniform(-2.5, 2.5, size=(2, len(t)))
    normal = np.array([.8, .6])
    offsets = np.array([-1.2, 1.2])
    values = np.array([1.2, .2, -.9])
    speed = (values[:-1] + values[1:]) * .85
    idx = ((normal[0] * x + normal[1] * y)[:, None] > offsets + t[:, None] * speed).sum(axis=1)
    data = values[idx] + rng.normal(0, .02, len(t))
    levels, n, o, s, alpha, std = recover(t, x, y, data, coupled=coupled)
    np.testing.assert_allclose(levels, values, atol=.01)
    np.testing.assert_allclose(n, normal, atol=.01)
    np.testing.assert_allclose(o, offsets, atol=.03)
    np.testing.assert_allclose(s, speed, atol=.04)
    assert n @ alpha == pytest.approx(1.7, abs=.04)
    assert std == pytest.approx(.02, abs=.002)


@pytest.mark.parametrize("normal", [[1., 0.], [0., 1.], [.8, .6], [.8, -.6]])
def test_clip_preserves_coordinates_orientation_and_normal_motion(normal):
    x, y = np.linspace(-2, 2, 45), np.linspace(-1, 3, 30)
    field, curve, directions, velocity = slice_fronts(x, y, .2, [1, -2], normal, [.3], [.5])
    expected = np.where(normal[0] * x[None, :] + normal[1] * y[:, None] <= .4, 1, -2)
    np.testing.assert_array_equal(field, expected)
    np.testing.assert_allclose(curve @ normal, .4)
    np.testing.assert_allclose(directions @ normal, 1.)
    np.testing.assert_allclose(velocity, .5)
    assert np.all(curve >= np.array([-2, -1]) - 1e-12) and np.all(curve <= np.array([2, 3]) + 1e-12)


def test_visibility_and_crossing_are_distinct():
    grid = np.linspace(-1, 1, 20)
    field, points, normals, v = slice_fronts(grid, grid, .2, [1, 0], [1, 0], [2], [0])
    assert np.all(field == 1) and points.shape == normals.shape == (0, 2) and v.shape == (0,)
    with pytest.raises(ValueError, match="collision"):
        slice_fronts(grid, grid, 1, [2, 1, 0], [1, 0], [-1, 1], [2, -2])


def test_reject_uninformative_samples_and_invalid_grid():
    x = np.linspace(0, 1, 80)
    with pytest.raises(ValueError, match="variation"):
        recover(x, x, x, np.ones_like(x))
    with pytest.raises(ValueError, match="separated"):
        recover(x, x, x, x)
    with pytest.raises(ValueError, match="mesh"):
        slice_fronts(x, x[::-1], 0., [1., 0.], [1, 0], [.1], [.2])
