"""Finite-volume reaction potentials on rectilinear grids with fixed boundaries."""

from itertools import product

import numpy as np
from scipy import ndimage, sparse
from scipy.fft import dstn, idstn
from scipy.sparse.linalg import cg
from scipy.spatial.distance import cdist


def masks(shape, points, radius, spacing, probe):
    """Reconstruct excluded and accessible surfaces. Points use grid units."""
    if (
        len(shape) != 3
        or min(shape) < 3
        or not spacing > 0
        or not probe >= 0
        or not np.all(radius >= 0)
        or not len(radius)
        or points.shape != (radius.size, 3)
        or not np.isfinite(points).all()
        or not np.isfinite(radius).all()
    ):
        raise ValueError("Invalid grid or radii")
    atom = np.zeros(shape, bool)
    shell = np.zeros_like(atom)
    base = np.floor(points).astype(int)
    window = int(np.ceil((radius.max() + probe) / spacing))
    for delta in product(range(-window, window + 2), repeat=3):
        index = base + delta
        distance = np.sum((points - index) ** 2, axis=1) * spacing**2
        legal = ((index >= 0) & (index < shape)).all(axis=1)
        shell[tuple(index[legal & (distance <= (radius + probe) ** 2)].T)] = True
        atom[tuple(index[legal & (distance <= radius**2)].T)] = True
    if probe > 0:
        grown = ndimage.distance_transform_edt(~atom, sampling=spacing) <= probe
        closed = ndimage.distance_transform_edt(grown, sampling=spacing) > probe
        atom |= closed
    return atom, shell


def signed(mask, spacing):
    return spacing * (ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask))


def stencil(points, shape):
    """Grid index triples and trilinear weights for deposition and readout."""
    if (
        len(shape) != 3
        or min(shape) < 2
        or points.ndim != 2
        or points.shape[1] != 3
        or not np.all(np.isfinite(points) & (points >= 0) & (points <= np.asarray(shape) - 1))
    ):
        raise ValueError("Points must lie inside the box")
    lo = np.minimum(np.floor(points).astype(int), np.asarray(shape) - 2)
    t = points - lo
    for offset in product(range(2), repeat=3):
        yield tuple((lo + offset).T), np.prod(np.where(offset, t, 1.0 - t), axis=1)


def deposit(points, q, shape, spacing):
    if not spacing > 0 or np.shape(q) != (len(points),) or not np.isfinite(q).all():
        raise ValueError("Inconsistent charge data")
    rho = np.zeros(shape)
    for index, weight in stencil(points, shape):
        np.add.at(rho, index, q * weight / spacing**3)
    return rho


def readout(field, points):
    return sum(weight * field[index] for index, weight in stencil(points, field.shape))


def coords(grid, positions):
    spacing = grid["spacing_angstrom"]
    return (positions - grid["box_center_angstrom"] + grid["box_half_extent_angstrom"]) / spacing


def operator(eps, h):
    """Symmetric flux operator on interior nodes with zero Dirichlet boundary."""
    if eps.ndim != 3 or min(eps.shape) < 3 or not h > 0 or not np.all(np.isfinite(eps) & (eps > 0)):
        raise ValueError("Expected positive dielectric and grid spacing")
    core = eps[1:-1, 1:-1, 1:-1]
    diag = np.zeros_like(core, dtype=float)
    i = np.arange(core.size).reshape(core.shape)
    rows = []
    cols = []
    vals = []
    for axis in range(3):
        for side in (-1, 1):
            region = [slice(1, -1)] * 3
            region[axis] = slice(0, -2) if side < 0 else slice(2, None)
            neighbor = eps[tuple(region)]
            face = 2 * core * neighbor / (core + neighbor) / h**2
            diag += face
            if side == 1:
                low = [slice(None)] * 3
                low[axis] = slice(None, -1)
                high = low.copy()
                high[axis] = slice(1, None)
                rows.append(i[tuple(low)].ravel())
                cols.append(i[tuple(high)].ravel())
                vals.append(-face[tuple(low)].ravel())
    right = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(core.size, core.size),
    ).tocsr()
    return (right + right.T + sparse.diags(diag.ravel())).tocsr()


def vacuum(source, h, eps):
    """Diagonalize the uniform discrete Laplacian by the type-I sine transform."""
    lam = np.zeros_like(source, dtype=float)
    for axis, n in enumerate(source.shape):
        dims = [1] * 3
        dims[axis] = n
        lam += 4 * np.sin(0.5 * np.pi * np.arange(1, n + 1) / (n + 1)).reshape(dims) ** 2
    return idstn(dstn(source, type=1) / (eps * lam / h**2), type=1)


def solve(A, b, guess=None):
    solution, status = cg(
        A, b, x0=guess, M=sparse.diags(1.0 / A.diagonal()), rtol=2e-10, atol=1e-12, maxiter=1300
    )
    if status or not np.isfinite(solution).all():
        raise ArithmeticError("Conjugate gradient failed")
    return solution


def screened(A, b, screen, thermal):
    """Use damped Newton steps for the sinh term with a residual test."""
    if (thermal is not None and not thermal > 0) or not np.all(np.isfinite(screen) & (screen >= 0)):
        raise ValueError("Invalid screening parameters")
    if thermal is None:
        return solve(A + sparse.diags(screen), b)
    sel = screen > 0.0
    if not sel.any():
        return solve(A, b)

    def residual(x):
        z = x[sel] / thermal
        z = np.clip(z, -8.0, 8.0)
        result = A @ x - b
        result[sel] += screen[sel] * thermal * np.sinh(z)
        return result

    x = np.zeros_like(b, dtype=float)
    tol = 1e-9 * max(np.linalg.norm(b), 1.0)
    for _ in range(100):
        r = residual(x)
        norm = np.linalg.norm(r)
        if norm <= tol:
            return x
        jac = screen.astype(float, copy=True)
        z = x[sel] / thermal
        jac[sel] *= np.where(np.abs(z) < 8.0, np.cosh(np.clip(z, -8.0, 8.0)), 0.0)
        delta = solve(A + sparse.diags(jac), -r)
        alpha = 1.0
        for _ in range(26):
            candidate = x + alpha * delta
            nxt = residual(candidate)
            if np.linalg.norm(nxt) < (1.0 - 1e-4 * alpha) * norm:
                x = candidate
                break
            alpha *= 0.5
        else:
            raise ArithmeticError("Newton line search failed")
    raise ArithmeticError("Nonlinear field did not converge")


def response(points, q, ses, h, window, parameters):
    if (
        parameters["response_regime"] not in {"linearized_screening", "nonlinear_screening"}
        or not window >= 0
    ):
        raise ValueError("Unsupported screening or surface model")
    size = ses.shape
    eps_in = parameters["inner_dielectric"]
    eps_out = parameters["outer_dielectric"]
    frac = (ses > 0).astype(float) if not window else 0.5 * (1.0 + np.tanh(ses / window))
    eps = eps_in + (eps_out - eps_in) * frac
    A = operator(eps, h)
    screen = parameters["screening_kappa_per_angstrom"] ** 2 * frac[1:-1, 1:-1, 1:-1].ravel()
    thermal = None
    if parameters["response_regime"] == "nonlinear_screening":
        thermal = 0.00198720426 * parameters["temperature_kelvin"]
    rhs = 4 * np.pi * 332.06371 * deposit(points, q, size, h)[1:-1, 1:-1, 1:-1]
    medium = screened(A, rhs.ravel(), screen, thermal).reshape(rhs.shape)
    phi = np.pad(medium - vacuum(rhs, h, eps_in), 1)
    return phi, 0.5 * np.dot(q, readout(phi, points))


def born_radii(points, radius, ses, h):
    from scipy.spatial import cKDTree

    # Include face and edge neighbours in the interface band on both sides.
    surface = np.abs(ses) <= 1.5 * h
    if not surface.any():
        raise ValueError("No sampled interface in the box")
    dist = cKDTree(np.argwhere(surface)).query(points)[0] * h
    return np.maximum(radius, dist)


def cross_energy(a, b, parameters):
    xa, qa, ra = a
    xb, qb, rb = b
    distances = cdist(xa, xb)
    near = distances.min(axis=1) <= 6.5
    r2 = distances[near] ** 2
    ab = ra[near, None] * rb[None, :]
    factor = np.exp(-r2 / (4 * np.maximum(ab, 1e-22)))
    length = np.sqrt(r2 + ab * factor)
    inverse = (
        1 / parameters["inner_dielectric"]
        - np.exp(-parameters["screening_kappa_per_angstrom"] * length) / parameters["outer_dielectric"]
    )
    return -332.06371 * qa[near] @ (inverse / length) @ qb
