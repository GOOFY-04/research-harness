"""Vortex-particle simulation with a MAC grid and a fresh backward map each step."""

from numbers import Integral, Real

import numpy as np
from scipy.fft import dstn, idstn
from scipy.ndimage import map_coordinates


def nodal_curl(u, v):
    n = u.shape[1]
    w = np.zeros((n + 1, n + 1))
    w[1:-1, 1:-1] = n * (np.diff(v[:, 1:-1], axis=0) - np.diff(u[1:-1, :], axis=1))
    return w


def diagnostic(u, v):
    n = u.shape[1]
    a = 0.5 * (u[1:] + u[:-1])
    b = 0.5 * (v[:, 1:] + v[:, :-1])
    y = np.pad(a, ((0, 0), (1, 1)), mode="edge")
    x = np.pad(b, ((1, 1), (0, 0)), mode="edge")
    return 0.5 * n * ((x[2:] - x[:-2]) - (y[:, 2:] - y[:, :-2])), 0.5 * np.mean(a * a + b * b)


def stencil(t):
    center = np.floor(t + 0.5).astype(np.int32)
    d = t - center
    return center, (0.5 * (0.5 - d) ** 2, 0.75 - d * d, 0.5 * (0.5 + d) ** 2), (d - 0.5, -2 * d, 0.5 + d)


def sample_with_gradient(grid, x, y):
    """Tensor quadratic B-splines in index coordinates, edge extension at walls."""
    a, X, dX = stencil(x)
    b, Y, dY = stencil(y)
    # Sample three rows and take their y derivative on the same stencil.
    A = [np.clip(a + j, 0, grid.shape[0] - 1) for j in (-1, 0, 1)]
    B = [np.clip(b + j, 0, grid.shape[1] - 1) for j in (-1, 0, 1)]
    rows = []
    deriv = []
    for i in A:
        r, s, t = (grid[i, j] for j in B)
        rows.append(Y[0] * r + Y[1] * s + Y[2] * t)
        deriv.append(dY[0] * r + dY[1] * s + dY[2] * t)
    return (
        X[0] * rows[0] + X[1] * rows[1] + X[2] * rows[2],
        dX[0] * rows[0] + dX[1] * rows[1] + dX[2] * rows[2],
        X[0] * deriv[0] + X[1] * deriv[1] + X[2] * deriv[2],
    )


def sample(grid, x, y):
    return map_coordinates(grid, [x, y], order=2, prefilter=False, mode="nearest")


class Stepper:
    """Inviscid, unit-square solver using 4x4 particles per cell.

    Velocity components live on MAC faces. The streamfunction has homogeneous
    Dirichlet data on all four walls. Each step reinitializes particle
    positions and the inverse flow map. Based on Wang et al. (2025),
    https://doi.org/10.1145/3731198, specialized to a scalar curl in 2D.
    """

    def __init__(self, n):
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 2:
            raise ValueError("Expected at least two grid cells per axis")
        n = self.n = int(n)
        lam = 4 * n * n * np.sin(0.5 * np.pi * np.arange(1, n) / n) ** 2
        self.green = 1 / (lam[:, None] + lam[None, :])
        self.grid = np.indices((n - 1, n - 1), dtype=float) + 1
        fine = (np.arange(n * 4) + 0.5) / 4
        self.particles = np.repeat(fine, n * 4), np.tile(fine, n * 4)

    def velocity(self, w):
        psi = np.zeros_like(w)
        rhs = dstn(w[1:-1, 1:-1], type=1, norm="ortho")
        psi[1:-1, 1:-1] = idstn(rhs * self.green, type=1, norm="ortho")
        return self.n * np.diff(psi, axis=1), -self.n * np.diff(psi, axis=0)

    def midpoint(self, u, v, w, h):
        # Backtrace the interior vertices through the original velocity by half a step.
        i, j = self.grid

        def at(x, y):
            return sample(u, x, y - 0.5), sample(v, x - 0.5, y)

        h = -0.5 * h
        r1, s1 = at(i, j)
        r2, s2 = at(i + 0.5 * h * r1, j + 0.5 * h * s1)
        r3, s3 = at(i + 0.5 * h * r2, j + 0.5 * h * s2)
        r4, s4 = at(i + h * r3, j + h * s3)
        x = i + (h / 6) * (r1 + 2 * r2 + 2 * r3 + r4)
        y = j + (h / 6) * (s1 + 2 * s2 + 2 * s3 + s4)
        mid = np.zeros_like(w)
        mid[1:-1, 1:-1] = sample(w, x, y)
        return self.velocity(mid)

    def advect(self, u, v, w, dt):
        # h times physical velocity gives a displacement measured in grid nodes.
        h = dt * self.n
        a, b = self.midpoint(u, v, w, h)
        x, y = self.particles
        width = self.n + 1
        values = np.zeros(width * width)
        masses = np.zeros(width * width)
        batch = 24576
        for start in range(0, len(x), batch):
            ix = slice(start, start + batch)
            p, q = x[ix], y[ix]
            omega, gx, gy = sample_with_gradient(w, p, q)

            # Integrate position and all four entries of the inverse Jacobian together.
            def rhs(state):
                x0, y0, r, s, t, z = state
                vx, A, B = sample_with_gradient(a, x0, y0 - 0.5)
                vy, C, D = sample_with_gradient(b, x0 - 0.5, y0)
                return vx, vy, -r * A - s * C, -r * B - s * D, -t * A - z * C, -t * B - z * D

            initial = (p, q, 1.0, 0.0, 0.0, 1.0)

            def stage(k, fraction):
                return tuple(base + (fraction * h) * rate for base, rate in zip(initial, k))

            k1 = rhs(initial)
            k2 = rhs(stage(k1, 0.5))
            k3 = rhs(stage(k2, 0.5))
            k4 = rhs(stage(k3, 1.0))
            rate = [(r1 + 2 * r2 + 2 * r3 + r4) / 6 for r1, r2, r3, r4 in zip(k1, k2, k3, k4)]
            X, Y, Txx, Txy, Tyx, Tyy = stage(rate, 1.0)
            gradx, grady = gx * Txx + gy * Tyx, gx * Txy + gy * Tyy
            sx, wx, _ = stencil(X)
            sy, wy, _ = stencil(Y)
            for i in (-1, 0, 1):
                ii = sx + i
                row = omega + gradx * (ii - X)
                for j in (-1, 0, 1):
                    jj = sy + j
                    wt = wx[i + 1] * wy[j + 1]
                    # Only interior nodes enter the Dirichlet solve.
                    wt *= (ii > 0) & (ii < self.n) & (jj > 0) & (jj < self.n)
                    ind = np.clip(ii * width + jj, 0, len(values) - 1)
                    values += np.bincount(
                        ind, weights=wt * (row + grady * (jj - Y)), minlength=len(values)
                    )
                    masses += np.bincount(ind, weights=wt, minlength=len(values))
        out = np.divide(values, masses, out=np.zeros_like(values), where=masses > 0)
        return out.reshape(w.shape)

    def _advance(self, u, v, w, frame_dt, cfl):
        remain = frame_dt
        count = 0
        while remain > 0:
            speed = np.hypot(0.5 * (u[:-1] + u[1:]), 0.5 * (v[:, :-1] + v[:, 1:])).max()
            dt = min(remain, cfl / (self.n * max(speed, 1e-12)))
            if not np.isfinite(dt) or dt <= 0 or remain - dt == remain:
                raise FloatingPointError("CFL step cannot advance the simulation")
            w = self.advect(u, v, w, dt)
            u, v = self.velocity(w)
            remain -= dt
            if remain < frame_dt * 1e-13:
                remain = 0.0
            count += 1
        return u, v, w, count


def simulate(u, v, *, frames, frame_dt, cfl, snapshots):
    """Return cell-centered curls on selected frames and energy on every frame.

    Inputs are horizontal and vertical face velocities with shapes (n+1,n)
    and (n,n+1). Frame zero uses the divergence-free projection of the inputs.
    Times and CFL are positive. Snapshot indices must be strictly increasing.
    All solver arithmetic is double precision. Returned arrays are float32.
    """
    if (
        not isinstance(frames, Integral)
        or isinstance(frames, bool)
        or frames < 0
        or any(
            isinstance(val, bool) or not isinstance(val, Real) or not np.isfinite(val) or val <= 0
            for val in (frame_dt, cfl)
        )
    ):
        raise ValueError("Invalid frame count or time-step controls")
    shots = tuple(snapshots)
    if (
        not shots
        or any(not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= t <= frames for t in shots)
        or any(left >= right for left, right in zip(shots, shots[1:]))
    ):
        raise ValueError("Expected distinct, increasing snapshot indices in range")
    u, v = np.asarray(u), np.asarray(v)
    if (
        u.ndim != 2
        or v.ndim != 2
        or u.shape != (u.shape[1] + 1, u.shape[1])
        or v.shape != u.shape[::-1]
        or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (u, v))
    ):
        raise ValueError("Expected finite velocity components on square MAC faces")
    u, v = u.astype(float), v.astype(float)
    solver = Stepper(u.shape[1])
    w = nodal_curl(u, v)
    u, v = solver.velocity(w)
    curls, energy = [], []
    wanted = set(shots)
    for frame in range(frames + 1):
        if frame:
            u, v, w, _ = solver._advance(u, v, w, float(frame_dt), float(cfl))
        omega, kinetic = diagnostic(u, v)
        energy.append(kinetic)
        if frame in wanted:
            curls.append(omega)
    values = np.asarray(curls, dtype=np.float32)
    trace = np.asarray(energy, dtype=np.float32)
    if not np.isfinite(values).all() or not np.isfinite(trace).all():
        raise FloatingPointError("Nonfinite flow diagnostics")
    return values, trace
