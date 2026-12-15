"""Fit a smooth 2D potential to energy, force and curvature observations."""

from math import factorial

import numpy as np
from scipy.optimize import least_squares


def powers(d):
    return [(k, n - k) for n in range(d + 1) for k in range(n + 1)]


def basis(xy, degree, dx=0, dy=0):
    x, y = xy.T
    return np.array(
        [
            np.zeros_like(x)
            if a < dx or b < dy
            else factorial(a)
            // factorial(a - dx)
            * (factorial(b) // factorial(b - dy))
            * x ** (a - dx)
            * y ** (b - dy)
            for a, b in powers(degree)
        ]
    ).T


def design(rows, degree, point, rot):
    M, Y, S, G = [], [], [], []
    for idx, r in enumerate(rows):
        xy = (r[:, 1:3] - point) @ rot
        if idx == 0:
            matrices = [basis(xy, degree)]
        elif idx == 1:
            matrices = [
                -(rot[i, 0] * basis(xy, degree, 1, 0) + rot[i, 1] * basis(xy, degree, 0, 1))
                for i in range(2)
            ]
        else:
            xx, xy2, yy = [basis(xy, degree, *p) for p in ((2, 0), (1, 1), (0, 2))]
            matrices = [
                rot[i, 0] * rot[j, 0] * xx
                + (rot[i, 0] * rot[j, 1] + rot[i, 1] * rot[j, 0]) * xy2
                + rot[i, 1] * rot[j, 1] * yy
                for i, j in ((0, 0), (0, 1), (1, 1))
            ]
        for j, mat in enumerate(matrices):
            M.append(mat)
            Y.append(r[:, 3 + j])
            S.append(r[:, -1])
            G.append(np.arange(len(r)) % 5)
    return np.vstack(M), np.hstack(Y), np.hstack(S), np.hstack(G)


def bumps(obs, params, rot):
    # Anisotropic Gaussian corrections in the observed local frame.
    x, y = params[:, :2].T
    a, b = np.exp(-2 * params[:, 2:4]).T
    c = params[:, 4] * np.sqrt(a * b)
    blocks = []
    for idx, points in enumerate(obs):
        u = points[:, 0, None] - x
        v = points[:, 1, None] - y
        longitudinal = a * u + c * v
        t = c * u + b * v
        f = np.exp(-0.5 * (u * longitudinal + v * t))
        if idx == 0:
            blocks.append(f)
        elif idx == 1:
            for p, q in rot:
                blocks.append(f * (p * longitudinal + q * t))
        else:
            for i, j in ((0, 0), (0, 1), (1, 1)):
                p, q = rot[i]
                r, s = rot[j]
                blocks.append(
                    f
                    * (
                        (p * longitudinal + q * t) * (r * longitudinal + s * t)
                        - (p * r * a + (p * s + q * r) * c + q * s * b)
                    )
                )
    return np.vstack(blocks)


def fit(rows, point, rot, count=6, fold=None):
    """Fit a quintic background and add local corrections until residuals match noise.

    Each array has columns id, x, y, observed values, uncertainty. The values
    are energy, the two force components, or Hxx/Hxy/Hyy respectively.
    The columns of rot are the forward and transverse axes in the lab frame.
    For validation exclude all components of the same point together.
    """
    rows = [np.asarray(r, dtype=float) for r in rows]
    point, rot = np.asarray(point, dtype=float), np.asarray(rot, dtype=float)
    if len(rows) != 3 or any(
        r.ndim != 2
        or r.shape[1] != n
        or not len(r)
        or not np.all(np.isfinite(r))
        or np.any(r[:, -1] <= 0)
        for r, n in zip(rows, (5, 6, 7))
    ):
        raise ValueError("Expected finite energy, force and curvature tables with positive uncertainty")
    if (
        point.shape != (2,)
        or not np.all(np.isfinite(point))
        or rot.shape != (2, 2)
        or not np.allclose(rot.T @ rot, np.eye(2), atol=1e-9, rtol=0)
    ):
        raise ValueError("Expected a finite origin and an orthonormal frame")
    if (
        type(count) is not int
        or count < 0
        or (fold is not None and (type(fold) is not int or not 0 <= fold < 5))
    ):
        raise ValueError("Invalid number of corrections or validation fold")
    D, y, s, group = design(rows, 5, point, rot)
    obs = [(r[:, 1:3] - point) @ rot for r in rows]
    keep = group != fold if fold is not None else np.ones(len(y), bool)
    if np.linalg.matrix_rank(D[keep] / s[keep, None]) < D.shape[1]:
        raise ValueError("Observations do not identify a quintic background")
    Q, _ = np.linalg.qr(D[keep] / s[keep, None], mode="reduced")
    b = y[keep] / s[keep]
    b0 = b - Q @ (Q.T @ b)
    loc = np.empty((0, 5))
    if not count or b0 @ b0 <= 1.15 * len(b):
        w = np.linalg.lstsq(D[keep] / s[keep, None], b, rcond=None)[0]
        return loc, w, D @ w - y
    choices = np.array(
        [
            [x, y, np.log(a), np.log(b), 0.0]
            for x in np.arange(0.0, 1.81, 0.14)
            for y in np.arange(-0.65, 0.66, 0.105)
            for a in (0.12, 0.27, 0.53)
            for b in (0.06, 0.13, 0.29)
        ]
    )
    Z = bumps(obs, choices, rot)[keep] / s[keep, None]
    Z -= Q @ (Q.T @ Z)
    residual = b0
    for n in range(count):
        if residual @ residual < 1.15 * len(b):
            break
        k = np.argmax(abs(residual @ Z) / np.linalg.norm(Z, axis=0).clip(1e-9))
        loc = np.vstack([loc, choices[k]])

        def fun(p):
            z = bumps(obs, p.reshape(-1, 5), rot)[keep] / s[keep, None]
            z -= Q @ (Q.T @ z)
            return b0 - z @ np.linalg.lstsq(z, b0, rcond=1e-10)[0]

        sol = least_squares(
            fun,
            loc.ravel(),
            bounds=(
                np.tile([-0.8, -1.9, -3.8, -3.8, -0.93], n + 1),
                np.tile([3.3, 1.9, 0.25, 0.25, 0.93], n + 1),
            ),
            max_nfev=45,
            ftol=1e-7,
        )
        loc = sol.x.reshape(-1, 5)
        residual = sol.fun

    mat = np.column_stack([D, bumps(obs, loc, rot)])
    w = np.linalg.lstsq(mat[keep] / s[keep, None], b, rcond=1e-10)[0]
    return loc, w, mat @ w - y


class Surface:
    """Evaluate a single fitted conservative field and its analytic derivatives."""

    def __init__(self, point, rot, loc, w):
        self.point = np.asarray(point, dtype=float)
        self.rot = np.asarray(rot, dtype=float)
        self.centers = loc[:, :2]
        a, b = np.exp(-2 * loc[:, 2:4]).T
        c = loc[:, 4] * np.sqrt(a * b)
        self.precision = np.array([[a, c], [c, b]]).transpose(2, 0, 1)
        self.amplitudes = w[21:]
        self.coef = np.zeros((6, 6, 6))
        for idx, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))):
            for (i, j), weight in zip(powers(5), w):
                if i >= dx and j >= dy:
                    self.coef[idx, i - dx, j - dy] = (
                        weight * factorial(i) / factorial(i - dx) * factorial(j) / factorial(j - dy)
                    )

    def evaluate(self, xy, *, gradient_only=False):
        """Return energy, lab gradient and symmetric Hessian, or just the gradient."""
        pq = (np.asarray(xy) - self.point) @ self.rot
        x, y = pq
        vx = np.array([1.0, x, x * x, x**3, x**4, x**5])
        vy = np.array([1.0, y, y * y, y**3, y**4, y**5])
        c = self.coef @ vy @ vx
        d = pq - self.centers
        m = np.einsum("nij,nj->ni", self.precision, d)
        g = self.amplitudes * np.exp(-0.5 * np.einsum("ni,ni->n", d, m))
        grad = self.rot @ (c[1:3] - g @ m)
        if gradient_only:
            return grad
        h = np.array([[c[3], c[4]], [c[4], c[5]]])
        h += m.T @ (g[:, None] * m) - np.einsum("n,nij->ij", g, self.precision)
        return c[0] + g.sum(), grad, self.rot @ h @ self.rot.T


def refine(rows, point, rot, *, fold=None, threshold=3.0):
    """Remove weak terms from an axis-aligned local model by Wald statistics.

    Both derivative and scalar data contribute to each standard error.
    The axes must be chosen independently of the excluded observations.
    A correlated initialization is projected to diagonal precision, then
    centers and positive widths are reoptimized with each change of support.
    """
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid sparsity threshold")
    loc, w, _ = fit(rows, point, rot, fold=fold)
    D, y, s, group = design(rows, 5, point, rot)
    obs = [(r[:, 1:3] - point) @ rot for r in rows]
    keep = group != fold if fold is not None else np.ones(len(y), bool)
    support = np.arange(21)

    def unpack(v):
        body = v[len(support) + len(loc) :].reshape(-1, 4)
        return np.c_[body, np.zeros(len(body))]

    def predict(v):
        z = bumps(obs, unpack(v), rot)
        return D[:, support] @ v[: len(support)] + z @ v[len(support) : len(support) + len(loc)]

    def residual(v):
        return ((predict(v) - y) / s)[keep]

    v = np.r_[w, loc[:, :4].ravel()]
    while True:
        sol = least_squares(residual, v, max_nfev=60, ftol=1.0e-10)
        if not sol.success:
            raise ArithmeticError("Sparse refit did not converge")
        v = sol.x
        if len(support) <= 1:
            break
        # Unit observational variances after weighting. Use column norms of
        # the pseudoinverse transpose to avoid squaring the condition number.
        errors = np.linalg.norm(np.linalg.pinv(sol.jac)[: len(support)], axis=1)
        strength = np.abs(v[: len(support)]) / np.maximum(errors, 1e-20)
        idx = int(np.argmin(strength))
        if strength[idx] >= threshold:
            break
        support = np.delete(support, idx)
        v = np.delete(v, idx)
    w = np.zeros_like(w)
    w[support] = v[: len(support)]
    w[21:] = v[len(support) : len(support) + len(loc)]
    return unpack(v), w, predict(v) - y
