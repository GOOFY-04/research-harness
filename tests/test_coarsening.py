import math

import pytest

np = pytest.importorskip("numpy")
from harness.benchmarks.coarsening import RadialStatistics, evolve


def scalar_steps(grid, temperature, seed, steps):
    """Visit sites one at a time. No two sites in a substep are neighbors."""
    a = grid.copy().tolist()
    n = len(a)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        for parity in (0, 1):
            for i in range(n):
                for j in range(n):
                    if (i + j) % 2 != parity:
                        continue
                    field = a[i-1][j] + a[(i+1) % n][j] + a[i][j-1] + a[i][(j+1) % n]
                    if rng.random() < 1 / (1 + math.exp(2 * a[i][j] * field / temperature)):
                        a[i][j] *= -1
        yield np.array(a)


@pytest.mark.parametrize("n", [2, 4, 10])
def test_checkerboard_matches_scalar_at_every_sweep(n):
    grid = np.random.default_rng(44).choice([-1, 1], (n, n))
    original = grid.copy()
    expected = list(scalar_steps(grid, 2.35, 7, 11))
    full = dict(evolve(grid, 2.35, 7, range(1, 12)))
    sparse = dict(evolve(grid, 2.35, 7, [11, 4.0, 11]))
    assert list(sparse) == [4, 11]
    for t, field in enumerate(expected, 1):
        np.testing.assert_array_equal(full[t], field)
    full[1][:] = 0
    for t in sparse:
        np.testing.assert_array_equal(sparse[t], full[t])
    np.testing.assert_array_equal(grid, original)


def test_radial_statistics_match_real_space_and_parseval():
    n = 10
    grid = np.random.default_rng(18).choice([-1, 1], (n, n))
    stats = RadialStatistics(n)
    density, correlation, power = stats.measure(grid)
    contacts = sum(grid[i, j] != grid[i-1, j] for i in range(n) for j in range(n))
    contacts += sum(grid[i, j] != grid[i, j-1] for i in range(n) for j in range(n))
    assert density == pytest.approx(contacts / (2 * grid.size))
    assert power[0] == pytest.approx(grid.size * grid.mean()**2)
    assert stats.counts @ power == pytest.approx(grid.size)
    assert stats.counts.sum() == grid.size
    centered = grid - grid.mean()
    bins = [[] for _ in range(n // 2)]
    for i in range(-n//2, n//2):
        for j in range(-n//2, n//2):
            radius = round(math.hypot(i, j))
            if radius < n//2:
                product = centered * np.roll(centered, (i, j), (0, 1))
                bins[radius].append(product.mean() / centered.var())
    np.testing.assert_allclose(correlation, [np.mean(shell) for shell in bins], atol=2e-15)
    other = stats.measure(-np.rot90(grid))
    assert density == pytest.approx(other[0])
    np.testing.assert_allclose(correlation, other[1], atol=2e-15)
    np.testing.assert_allclose(power, other[2], atol=2e-15)


def test_uniform_field_has_no_connected_fluctuations():
    stats = RadialStatistics(6)
    density, corr, power = stats.measure(np.ones((6, 6)))
    assert density == 0 and not np.any(corr)
    np.testing.assert_array_equal(power, [36, 0, 0, 0, 0, 0])
    cold = dict(evolve(np.ones((6, 6)), 1e-12, 3, [10]))
    assert np.all(cold[10] == 1)


@pytest.mark.parametrize("field", [
    np.ones(4), np.zeros((4, 4)), np.ones((3, 3)), np.ones((2, 4)),
    np.array([[1, -1], [-1, np.nan]]), np.ones((2, 2), dtype=bool),
])
def test_invalid_spins_rejected(field):
    with pytest.raises(ValueError):
        list(evolve(field, 2, 17, [2]))
    with pytest.raises(ValueError):
        RadialStatistics(4).measure(field)


@pytest.mark.parametrize("temp, seed, events", [
    (np.nan, 1, [2]), (0., 1, [1]), (2., True, [3]), (2., -1, [2]), (2., 1, []),
    (2., 1, [2.1]), (2., 1, [0]), (2., 1, [True]), (2., 1, [np.inf]),
])
def test_invalid_evolution_controls(temp, seed, events):
    with pytest.raises(ValueError):
        list(evolve(np.ones((4, 4)), temp, seed, events))


def test_incompatible_shell_size():
    with pytest.raises(ValueError):
        RadialStatistics(3)
    with pytest.raises(ValueError):
        RadialStatistics(4).measure(np.ones((2, 2)))
