import pytest

np = pytest.importorskip("numpy")
sparse = pytest.importorskip("scipy.sparse")
from harness.benchmarks.continuum_field import (  # noqa: E402
    born_radii,
    cross_energy,
    deposit,
    masks,
    operator,
    readout,
    response,
    screened,
    signed,
    vacuum,
)


def test_deposition_conservation_and_adjoint_at_faces():
    shape = (6, 7, 8)
    points = np.array([[1.2, 4.5, 1.1], [2.0, 6.0, 3.0], [5.0, 0.0, 7.0], [1.2, 4.5, 1.1]])
    weights = np.array([0.5, -1.0, 0.8, 0.7])
    field = np.random.default_rng(2).normal(size=shape)
    h = 0.45
    rho = deposit(points, weights, shape, h)
    assert rho.sum() * h**3 == pytest.approx(weights.sum())
    assert (rho * field).sum() * h**3 == pytest.approx(readout(field, points) @ weights)
    with pytest.raises(ValueError):
        readout(field, points + 1)


def test_vacuum_matches_direct_discretization_on_rectangular_box():
    a = operator(np.full((6, 8, 9), 3.2), 0.7)
    assert (a - a.T).nnz == 0
    b = np.random.default_rng(9).normal(size=(4, 6, 7))
    x = vacuum(b, 0.7, 3.2)
    np.testing.assert_allclose(a @ x.ravel(), b.ravel(), atol=1e-10)
    assert (a @ x.ravel()) @ x.ravel() > 0


def test_medium_cancels_uniform_vacuum():
    params = dict(
        inner_dielectric=4.0,
        outer_dielectric=4.0,
        response_regime="linearized_screening",
        screening_kappa_per_angstrom=0.0,
        temperature_kelvin=298.0,
    )
    sites = np.array([[1.3, 2.0, 3.2], [3.4, 4.1, 3.0]])
    radii = np.array([0.5, 0.5])
    mol, shell = masks((7, 7, 7), sites, radii, 0.75, 0.75)
    assert np.all(~mol | shell)
    distance = signed(mol, 0.75)
    np.testing.assert_array_equal(distance < 0, mol)
    field, value = response(sites, np.array([1.0, -1.0]), distance, 0.75, 0.2, params)
    np.testing.assert_allclose(field, 0.0, atol=1e-6)
    assert value == pytest.approx(0.0, abs=1e-6)


def test_nonlinear_symmetry_and_small_field_equation():
    a = sparse.diags(np.full(3, 3.0)).tocsr()
    source = np.array([0.7, -0.3, 1.5])
    screen = np.array([0.05, 0.0, 0.08])
    x = screened(a, source, screen, 0.6)
    np.testing.assert_allclose(a @ x + screen * 0.6 * np.sinh(x / 0.6), source, atol=1e-8)
    np.testing.assert_allclose(screened(a, -source, screen, 0.6), -x)
    with pytest.raises(ValueError):
        screened(a, source, screen, 0.0)


def test_cross_term_skips_distant_sites_only_on_first_side():
    a = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]), np.array([0.25, -0.1]), np.ones(2)
    b = np.array([[1.0, 0.0, 0.0]]), np.array([-1.0]), np.ones(1)
    params = dict(inner_dielectric=2.0, outer_dielectric=60.0, screening_kappa_per_angstrom=0.0)
    expected = 332.06371 * 0.25 * (0.5 - 1.0 / 60.0) / np.sqrt(1.0 + np.exp(-0.25))
    assert cross_energy(a, b, params) == pytest.approx(expected)


def test_interface_band_respects_radius_floor_and_both_sides():
    field = np.full((6, 6, 6), -4.0)
    field[1, 2, 2] = -np.sqrt(2)
    field[4, 2, 2] = 1.0
    points = np.array([[2.0, 2.0, 2.0], [3.0, 2.0, 2.0], [4.0, 2.0, 2.0]])
    result = born_radii(points, np.array([0.5, 0.7, 1.2]), field, 1.0)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.2])
    with pytest.raises(ValueError):
        born_radii(points, np.ones(3), np.full_like(field, -3.0), 1.0)
