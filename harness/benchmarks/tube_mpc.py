"""Scenario tube and finite-horizon projection for simulated linear benchmark systems.

The disturbance certificate is relative to the declared scenarios. It does not
guarantee performance on other disturbances. Requires NumPy, SciPy and CVXPY.
"""

from functools import lru_cache
import json
import numpy as np
import cvxpy as cp
from scipy.spatial import ConvexHull


def dynamics(system):
    return tuple(np.asarray(system[name], float) for name in ("A", "B", "error_feedback_gain"))


def tube(system):
    """Search over multipliers and solve a scaled log-det SDP at each one."""
    A, B, K = dynamics(system)
    F = A + B @ K
    n = len(A)
    scenarios = np.asarray(system["disturbance_scenarios"], float)
    scale = float(np.max(np.abs(scenarios)))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Nonzero finite scenarios required")
    # Symmetry permits one inequality per antipodal pair. By convexity
    # in the disturbance, interior points need no additional constraints.
    W = np.vstack([scenarios, -scenarios]) / scale
    if np.linalg.matrix_rank(W) == n and n > 1:
        W = W[ConvexHull(W).vertices]
    W = np.unique(W * np.sign(W[np.arange(len(W)), np.argmax(abs(W), axis=1)])[:, None], axis=0)
    D = system["scenario_design"]
    lower, upper = D["tau_bounds"]
    lower = max(lower, max(abs(np.linalg.eigvals(F))) ** 2 + 1e-5)
    if lower >= upper or not 0 < lower < upper < 1:
        raise ValueError("No stable multiplier range")
    Y = cp.Variable((n, n), symmetric=True)
    tau = cp.Parameter(nonneg=True)
    rhs = cp.bmat(
        [[tau * Y, np.zeros((n, 1))], [np.zeros((1, n)), cp.reshape(1 - tau, (1, 1), order="C")]]
    )
    constraints = [Y >> D["p_floor"] * scale**2 * np.eye(n), Y << D["p_ceiling"] * scale**2 * np.eye(n)]
    for w in W:
        M = np.column_stack((F, w))
        constraints.append(M.T @ Y @ M << rhs)
    problem = cp.Problem(cp.Maximize(cp.log_det(Y)), constraints)
    best = None
    lo, hi = lower, upper
    for _ in range(3):
        for value in np.linspace(lo, hi, 7):
            tau.value = float(value)
            try:
                problem.solve(solver="CLARABEL", max_iter=160, tol_gap_abs=1e-9, tol_feas=1e-9)
            except cp.SolverError:
                continue
            if problem.status not in ("optimal", "optimal_inaccurate"):
                continue
            P = (Y.value + Y.value.T) * (0.5 * 0.99997 / scale**2)
            eig = np.linalg.eigvalsh(P)
            if eig[0] < D["p_floor"] or eig[-1] > D["p_ceiling"]:
                continue
            if not np.isfinite(P).all():
                continue
            # Check all unscaled inequalities independently of solver status.
            bound = np.zeros((n + 1, n + 1))
            bound[:n, :n] = value * P
            bound[n, n] = 1 - value
            stack = np.concatenate(
                (np.broadcast_to(F, (len(scenarios), n, n)), scenarios[:, :, None]), axis=2
            )
            if np.max(np.linalg.eigvalsh(stack.transpose(0, 2, 1) @ P @ stack - bound)) > 1e-8:
                continue
            score = np.linalg.slogdet(P)[1]
            if best is None or score > best[0]:
                best = (score, float(value), P)
        if best is None:
            raise ArithmeticError("No feasible scenario tube")
        delta = (hi - lo) / 6
        lo, hi = max(lower, best[1] - delta), min(upper, best[1] + delta)
    return best[2], best[1]


def polytope(spec):
    return np.asarray(spec["H"], float), np.asarray(spec["h"], float)


def predecessors(system, tight):
    """Grow only from the core via admissible one-step predecessors."""
    A, B, _ = dynamics(system)
    lib = system["terminal_candidate_library"]
    X, U = np.asarray(lib["states"], float), np.asarray(lib["controls"], float)
    V = np.asarray(system["terminal_backup"]["core_polytope"]["vertices"], float)
    Hx, hx = polytope(tight["state"])
    Hu, hu = polytope(tight["input"])
    tol = 1.0e-8
    valid = np.all(X @ Hx.T <= hx + tol, axis=1) & np.all(U @ Hu.T <= hu + tol, axis=1)
    successor = X @ A.T + U @ B.T
    core = ConvexHull(V).equations
    roots = valid & np.all(successor @ core[:, :-1].T + core[:, -1] <= tol, axis=1)
    if not all(np.any(np.max(abs(X[roots] - v), axis=1) < tol) for v in V):
        raise ValueError("Missing admissible core transition")
    members = roots
    while True:
        planes = ConvexHull(X[members]).equations
        next_set = valid & np.all(successor @ planes[:, :-1].T + planes[:, -1] <= tol, axis=1)
        if not np.any(next_set & ~members):
            break
        members |= next_set
    _, indices = np.unique(np.round(planes, 10), axis=0, return_index=True)
    return {"H": planes[indices, :-1].tolist(), "h": (-planes[indices, -1]).tolist()}


def design(system):
    P, tau = tube(system)
    A, _, K = dynamics(system)
    tight, support = {}, {}
    for name, map_ in (("state", np.eye(len(A))), ("input", K)):
        H, h = polytope(system[name + "_polytope"])
        directions = H @ map_
        radii = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(P), directions.T), axis=0)
        support[name] = radii.tolist()
        tight[name] = {"H": H.tolist(), "h": (h - radii).tolist()}
    return {
        "schema_version": 2,
        "error_ellipsoid": {"P": P.tolist(), "tau": tau},
        "support_values": support,
        "tightened_polytopes": tight,
        "terminal_polytope": predecessors(system, tight),
    }


class SafetyFilter:
    """Reusable parametric SOCP. Reject infeasible queries explicitly."""

    def __init__(self, system, certificate):
        A, B, K = dynamics(system)
        n, m = B.shape
        N = system["horizon"]
        tight = certificate["tightened_polytopes"]
        H, h = polytope(tight["state"])
        G, g = polytope(tight["input"])
        J, j = polytope(certificate["terminal_polytope"])
        root = np.linalg.cholesky(certificate["error_ellipsoid"]["P"]).T
        self.x, self.target = cp.Parameter(n), cp.Parameter(m)
        z, v = cp.Variable((n, N + 1)), cp.Variable((m, N))
        error = self.x - z[:, 0]
        self.action = v[:, 0] + K @ error
        reg = system["solver_regularization"]
        cost = cp.quad_form(self.action - self.target, np.asarray(system["action_metric"], float))
        cost += reg["rho_z"] * cp.sum_squares(error) + reg["rho_v"] * cp.sum_squares(v)
        # Keep the second fixed-action feasibility solve away from tangency.
        guard = 5.0 * float(system["numerical_tolerance"])
        constraints = [
            cp.norm(root @ error) <= 1 - guard,
            z[:, 1:] == A @ z[:, :-1] + B @ v,
            H @ z[:, :-1] <= h[:, None] - guard,
            G @ v <= g[:, None] - guard,
            J @ z[:, -1] <= j - guard,
        ]
        self.problem = cp.Problem(cp.Minimize(cost), constraints)
        self.tolerance = float(system["numerical_tolerance"])

    def filter_control(self, x, u_learning, t=0, memory=None):
        self.x.value = np.asarray(x, float)
        self.target.value = np.asarray(u_learning, float)
        self.problem.solve(solver="CLARABEL", warm_start=True, tol_gap_abs=1e-9, tol_feas=1e-9)
        if self.problem.status not in ("optimal", "optimal_inaccurate"):
            raise ValueError("No feasible trajectory")
        action = self.action.value
        residual = max(float(np.max(c.violation())) for c in self.problem.constraints)
        if not np.all(np.isfinite(action)) or not residual <= self.tolerance:
            raise ArithmeticError("Projection failed feasibility checks")
        return action.tolist()


@lru_cache(maxsize=4)
def _cached_design(key):
    return design(json.loads(key))


def make_filter(task_data, config=None):
    system = task_data.get("system", task_data)
    key = json.dumps(system, sort_keys=True, allow_nan=False)
    return SafetyFilter(system, _cached_design(key))
