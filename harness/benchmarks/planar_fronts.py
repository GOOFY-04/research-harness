"""Recover parallel planar jumps in scattered samples of a 2D scalar field."""

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection


def _feasible_center(A, b):
    """Find the centroid of the bounded set of affine separators A p <= b."""
    d = A.shape[1]
    scales = np.linalg.norm(A, axis=1)
    result = linprog(
        np.r_[np.zeros(d), -1], A_ub=np.c_[A, scales], b_ub=b, bounds=(None, None), method="highs"
    )
    if not result.success or result.x[-1] <= 1e-9:
        return None
    center = result.x[:-1]
    corners = HalfspaceIntersection(np.c_[A, -b], center).intersections
    hull = ConvexHull(corners)
    slabs = corners[hull.simplices] - center
    volume = np.abs(np.linalg.det(slabs))
    return center + np.average(slabs.sum(axis=1), axis=0, weights=volume) / (d + 1)


def recover(t, x, y, u, *, coupled=True):
    """Fit a common spatial normal and a different offset for each jump.

    Assumes separated, approximately constant states and a positive x
    component of the high-to-low normal. Use projected Burgers dynamics
    to tie speeds when the observed partitions permit that constraint.
    """
    t, x, y, u = map(lambda q: np.asarray(q, dtype=float), (t, x, y, u))
    if (
        u.ndim != 1
        or len(u) < 40
        or any(r.shape != u.shape or not np.all(np.isfinite(r)) for r in (t, x, y, u))
        or min(np.ptp(t), np.ptp(x), np.ptp(y), np.ptp(u)) <= 0
    ):
        raise ValueError("Expected aligned finite space-time samples with variation")
    ordered = np.sort(u)
    gaps = np.diff(ordered)
    pos = np.flatnonzero(gaps > 0.055 * np.ptp(u))
    pos = pos[(pos >= 0.02 * len(u)) & (pos < 0.98 * len(u))]
    if not 1 <= len(pos) <= 5:
        raise ValueError("Expected well-separated states")
    threshold = (ordered[pos] + ordered[pos + 1]) / 2
    labels = len(pos) - np.searchsorted(threshold, u)
    count = len(pos)
    states = np.array([u[labels == i].mean() for i in range(count + 1)])
    mid = (states[:-1] + states[1:]) / 2
    noise = np.sqrt(np.mean((u - states[labels]) ** 2))

    def inequalities(shared):
        A = []
        b = []
        for k in range(count):
            sign = np.where(labels > k, 1.0, -1.0)
            intercept = np.broadcast_to(np.eye(count)[k], (len(t), count))
            columns = t[:, None] * mid[k] if shared else t[:, None] * intercept
            A.append(sign[:, None] * np.column_stack([-y, intercept, columns]))
            b.append(sign * x)
        return np.vstack(A), np.hstack(b)

    shared = bool(coupled and np.linalg.norm(mid) > 1e-8)
    A, b = inequalities(shared)
    p = _feasible_center(A, b)
    if p is None and shared:
        shared = False
        A, b = inequalities(False)
        p = _feasible_center(A, b)
    if p is None:
        # A few mislabeled points can destroy linear separability.
        def loss(v):
            margin = (A @ v - b) / (0.004 * np.ptp(x))
            return np.logaddexp(0, margin).sum()

        p = minimize(loss, np.zeros(A.shape[1]), method="BFGS").x
    scale = np.hypot(1.0, p[0])
    normal = np.array([1.0, p[0]]) / scale
    offsets = p[1 : count + 1] / scale
    speeds = (p[-1] * mid if shared else p[count + 1 :]) / scale
    projected = np.linalg.lstsq(mid[:, None], speeds, rcond=None)[0][0]
    # Parallel fronts only identify the projection. Use the minimum-norm
    # directional coefficient unless normalized transport is supported.
    alpha = projected * normal
    if abs(projected - normal.sum()) <= 0.035 * abs(normal.sum()):
        alpha = np.ones(2)
    return states, normal, offsets, speeds, alpha, noise


def slice_fronts(x, y, time, states, normal, offsets, speeds):
    """Clip analytic shock lines to an axis-aligned grid in [y, x] order."""
    x, y, states, normal, offsets, speeds = map(np.asarray, (x, y, states, normal, offsets, speeds))
    if (
        any(v.ndim != 1 or len(v) < 2 or np.any(np.diff(v) <= 0) for v in (x, y))
        or offsets.ndim != 1
        or len(offsets) < 1
        or speeds.shape != offsets.shape
        or states.shape != (len(offsets) + 1,)
        or normal.shape != (2,)
        or not np.isclose(np.linalg.norm(normal), 1)
        or not all(np.all(np.isfinite(v)) for v in (x, y, time, states, normal, offsets, speeds))
    ):
        raise ValueError("Invalid mesh or front parameters")
    lines = offsets + speeds * time
    if np.any(np.diff(lines) <= 0):
        raise ValueError("Fronts must remain ordered before collision")
    field = states[np.searchsorted(lines, normal[0] * x[None, :] + normal[1] * y[:, None])]
    tangent = np.array([-normal[1], normal[0]])
    spacing = min(np.diff(x).min(), np.diff(y).min())
    points = []
    motion = []
    for shift, speed in zip(lines, speeds):
        center = normal * shift
        lo, hi = -np.inf, np.inf
        for origin, slope, axis in zip(center, tangent, (x, y)):
            if abs(slope) < 1e-14:
                if not axis[0] <= origin <= axis[-1]:
                    lo, hi = 1.0, 0.0
                    break
            else:
                pair = (axis[[0, -1]] - origin) / slope
                lo, hi = max(lo, pair.min()), min(hi, pair.max())
        if lo < hi:
            n = max(2, 1 + int(np.ceil((hi - lo) / spacing * 2)))
            points.append(center + np.linspace(lo, hi, n)[:, None] * tangent)
            motion.append(np.full(n, speed))
    if not points:
        return field, np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    curve = np.vstack(points)
    return field, curve, np.broadcast_to(normal, curve.shape).copy(), np.concatenate(motion)
