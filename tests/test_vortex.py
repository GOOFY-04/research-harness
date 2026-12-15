import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from harness.benchmarks.vortex import Stepper, diagnostic, nodal_curl, sample_with_gradient, simulate


@pytest.mark.parametrize("n", [2, 9, 16])
def test_poisson_recovers_manufactured_stream_function(n):
    z = np.sin(np.pi*np.arange(n+1)/n)
    psi = np.outer(z, z)
    eigenvalue = 8*n*n*np.sin(np.pi/(2*n))**2
    u, v = Stepper(n).velocity(eigenvalue*psi)
    np.testing.assert_allclose(u, n*np.diff(psi, axis=1), atol=1e-12)
    np.testing.assert_allclose(v, -n*np.diff(psi, axis=0), atol=1e-12)
    np.testing.assert_allclose(nodal_curl(u, v), eigenvalue*psi, atol=1e-11)
    np.testing.assert_allclose(np.diff(u, axis=0)+np.diff(v, axis=1), 0, atol=1e-13)
    assert not u[[0, -1]].any() and not v[:, [0, -1]].any()


def test_affine_fields_survive_interior_particle_interpolation():
    i, j = np.indices((10, 11), dtype=float)
    x = np.array([1.5, 2., 3.5, 5.45, 7.25])
    y = np.array([3.1, 4.99, 6., 8.5, 7.25])
    value, dx, dy = sample_with_gradient(2*i - 3*j + 1, x, y)
    np.testing.assert_allclose(value, 2*x - 3*y + 1, atol=1e-13)
    np.testing.assert_allclose(dx, 2, atol=1e-13)
    np.testing.assert_allclose(dy, -3, atol=1e-13)


def test_diagnostic_stencil_uses_clamped_edges():
    n = 7
    u, v = np.zeros((n+1, n)), np.zeros((n, n+1))
    v[:] = np.arange(n)[:, None]/n
    curl, energy = diagnostic(u, v)
    np.testing.assert_allclose(curl[[0, -1]], .5)
    np.testing.assert_allclose(curl[1:-1], 1)
    assert energy == pytest.approx(.5*np.mean((np.arange(n)/n)**2))


def test_zero_flow_and_shape_preservation():
    u = np.zeros((9, 8))
    frames, trace = simulate(u, u.T, frames=3, frame_dt=.1, cfl=2, snapshots=(0, 2))
    assert frames.shape == (2, 8, 8) and trace.shape == (4,)
    assert frames.dtype == trace.dtype == np.float32
    assert not np.any(frames) and not np.any(trace)


def test_nonzero_vortices_respect_axis_reflection_and_cfl():
    n = 12
    x, y = np.indices((n+1, n+1))
    psi = .025*np.sin(np.pi*x/n)*np.sin(2*np.pi*y/n)
    u = n*np.diff(psi, axis=1)
    v = -n*np.diff(psi, axis=0)
    u0, v0 = u.copy(), v.copy()
    opts = dict(frames=2, frame_dt=.2, cfl=.18, snapshots=(0, 1, 2))
    curls, trace = simulate(u, v, **opts)
    other, kinetic = simulate(-u[::-1], v[::-1], **opts)
    np.testing.assert_allclose(curls[:, ::-1], -other, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(trace, kinetic, atol=1e-9)
    np.testing.assert_array_equal(u, u0)
    np.testing.assert_array_equal(v, v0)
    assert 0 < trace[-1] < trace[0]
    assert not np.allclose(curls[1], curls[0])
    _, _, _, steps = Stepper(n)._advance(u, v, nodal_curl(u, v), .2, .18)
    assert steps > 1


@pytest.mark.parametrize("option", [
    {"frame_dt": 0.}, {"frame_dt": float("inf")}, {"cfl": -2.}, {"cfl": np.nan},
    {"frames": -1}, {"frames": .5}, {"snapshots": []}, {"snapshots": [0, 0]},
    {"snapshots": [1, 0]}, {"snapshots": [2]}, {"snapshots": [False]},
])
def test_invalid_clock_or_outputs(option):
    u = np.zeros((6, 5))
    params = dict(frames=1, frame_dt=.1, cfl=1, snapshots=[0])
    with pytest.raises(ValueError):
        simulate(u, u.T, **{**params, **option})


@pytest.mark.parametrize("u,v", [
    (np.zeros((4, 4)), np.zeros((4, 4))),
    (np.zeros((5, 4)), np.zeros((4, 4))),
    (np.zeros((5, 4)), np.full((4, 5), np.nan)),
    (np.zeros((2, 1)), np.zeros((1, 2))),
])
def test_bad_faces(u, v):
    with pytest.raises(ValueError):
        simulate(u, v, frames=0, frame_dt=.1, cfl=1, snapshots=[0])
