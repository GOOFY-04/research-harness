"""Periodic XY Monte Carlo and finite-size transition diagnostics."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


class PeriodicXY:
    """Use unit complex spins and precompute the checkerboard neighbourhoods."""

    def __init__(self, theta, rng):
        self.side = len(theta)
        L = self.side
        if theta.shape != (L, L) or L < 4 or L % 2 or not np.isfinite(theta).all():
            raise ValueError("Expected finite angles on an even square lattice")
        self.spin = np.exp(1j * theta.ravel())
        self.rng = rng
        indices = np.arange(L * L, dtype=np.int32).reshape(L, L)
        nb = np.array([np.roll(indices, s, axis=axis).ravel() for s in [-1, 1] for axis in [0, 1]])
        self.bonds = np.ascontiguousarray(nb[:2].T)
        self.sites = []
        parity = np.indices((L, L)).sum(axis=0) % 2
        for k in (0, 1):
            chosen = indices[parity == k]
            self.sites.append((chosen, nb[:, chosen]))
        grid = np.minimum(np.arange(L), L - np.arange(L))
        self.shell = np.rint(np.hypot(grid[:, None], grid)).astype(int).ravel()
        self.counts = np.bincount(self.shell)

    def local(self, T, width, reflect=False):
        for chosen, adj in self.sites:
            a, b, c, d = adj
            s = self.spin
            h = s[a] + s[b] + s[c] + s[d]
            old = s[chosen]
            if reflect:
                nz = abs(h) > 1.0e-14
                h = np.where(nz, h, 1.0)
                s[chosen] = np.where(nz, h / h.conj() * old.conj(), old)
            else:
                proposal = old * np.exp(1j * self.rng.uniform(-width, width, len(chosen)))
                gain = ((proposal - old) * h.conj()).real
                accept = np.log(self.rng.random(len(chosen))) < gain / T
                s[chosen] = np.where(accept, proposal, old)

    def wolff(self, T):
        """Sample occupied undirected bonds then pick one cluster by a uniform site."""
        direction = np.exp(1j * self.rng.uniform(0, 2 * np.pi))
        q = (self.spin * direction.conjugate()).real
        bonds = self.bonds
        linked = self.rng.exponential(size=bonds.shape) < (2 / T) * q[:, None] * q[bonds]
        pointers = np.empty(len(q) + 1, np.int32)
        pointers[0] = 0
        np.cumsum(linked[:, 0].astype(np.int32) + linked[:, 1], out=pointers[1:])
        edges = bonds[linked]
        graph = csr_matrix((np.ones(len(edges), np.int8), edges, pointers), shape=(len(q), len(q)))
        _, labels = connected_components(graph, directed=False)
        cluster = labels == labels[self.rng.integers(len(q))]
        self.spin[cluster] -= 2 * direction * q[cluster]

    def step(self, T, plan):
        if not T > 0:
            raise ValueError("Positive temperature required")
        width = plan["metropolis_proposal_width"]
        for _ in range(plan["local_stage_repeats"]):
            self.local(T, width)
        for _ in range(plan["reflection_stage_repeats"]):
            self.local(T, width, True)
        for _ in range(plan["cluster_stage_repeats"]):
            self.wolff(T)
        self.spin /= abs(self.spin)

    def observe(self, T, probe=None):
        L = self.side
        n = L**2
        bonds = self.spin[self.bonds] * self.spin.conj()[:, None]
        stiffness = bonds.real.mean() - np.mean(np.sum(bonds.imag, axis=0) ** 2) / (n * T)
        dx, dy = np.angle(bonds.T).reshape(2, L, L)
        winding = dx + np.roll(dy, -1, axis=0) - np.roll(dx, -1, axis=1) - dy
        vortex = np.abs(np.rint(winding / (2 * np.pi))).mean()
        power = abs(np.fft.fft2(self.spin.reshape(L, L))) ** 2 / n
        s0 = power[0, 0]
        low = (power[1, 0] + power[-1, 0] + power[0, 1] + power[0, -1]) / 4
        profile = None
        if probe is not None:
            correlation = np.fft.ifft2(power).real.ravel()
            shells = np.bincount(self.shell, weights=correlation)
            indices = np.asarray(probe, int)
            profile = shells[indices] / self.counts[indices]
        # Average instantaneous second-moment estimates, retaining sector fluctuations.
        xi_ratio = np.sqrt(max(s0 / max(low, 1.0e-15) - 1, 0)) / (2 * L * np.sin(np.pi / L))
        return np.array([stiffness, vortex, s0, xi_ratio]), profile


def sample(theta, T, plan, rng, probe=None, blocks=4):
    """Record sums and counts for unequal measurement blocks."""
    state = PeriodicXY(theta, rng)
    for _ in range(plan["warmup_passes"]):
        state.step(T, plan)
    records = []
    profiles = []
    for k in range(plan["sampling_passes"]):
        state.step(T, plan)
        if k % plan["sampling_stride"]:
            continue
        measure = probe is not None and k % plan["probe_stride"] == 0
        obs, line = state.observe(T, probe if measure else None)
        records.append(obs)
        if measure:
            profiles.append((len(records) - 1, line))
    if len(records) < blocks:
        raise ValueError("Insufficient measurements per block")
    indices = np.array_split(np.arange(len(records)), blocks)
    rows = []
    for group in indices:
        points = [v for i, v in profiles if group[0] <= i <= group[-1]]
        row = np.r_[np.sum(np.asarray(records)[group], axis=0), len(group)]
        if probe is not None:
            row = np.r_[row, len(points), np.sum(points, axis=0) if points else np.zeros(len(probe))]
        rows.append(row)
    return np.array(rows)


def observables(sums, profiles, sizes, T, r, window):
    stats = sums[:, :, :4] / sums[:, :, 4, None]
    stiffness, vortex, s0, xi = np.moveaxis(stats, 2, 0)
    chi = s0 / T
    corr = profiles[:, 1:] / profiles[:, :1]
    mask = (r >= window[0]) & (r <= window[1])
    eta = []
    for line in corr:
        use = mask & (line > 0)
        if np.sum(use) < 2:
            raise ValueError("No correlation fit window")
        eta.append(-np.polyfit(np.log(r[use]), np.log(line[use]), 1)[0])
    return stiffness, vortex, corr, np.array(eta), xi, chi


def sweep(obs, sizes, T, response=False):
    """Fit offsets independently at every temperature for each allowed size cutoff."""
    traces = []
    fits = []
    for start in range(len(sizes) - 2):
        L = sizes[start:]
        x = np.log(L)
        trace = []
        offsets = []
        for j, temp in enumerate(T):
            measured = obs[start:, j]
            norm = max(np.linalg.norm(measured), 1e-14)

            def loss(offset):
                if response:
                    basis = L**1.75 * (x + offset) ** 0.125
                    pred = basis * ((measured @ basis) / (basis @ basis))
                else:
                    pred = 2 * temp / np.pi * (1 + 0.5 / (x + offset))
                return np.linalg.norm(pred - measured) / norm

            result = minimize_scalar(loss, bounds=(max(-3.0, 0.05 - x.min()), 12.0), method="bounded")
            trace.append(result.fun)
            offsets.append(result.x)
        k = np.argmin(trace)
        fits.append((T[k], offsets[k], trace[k]))
        traces.append(trace)
    return np.array(fits), np.array(traces)


def crossing(T, y, goal):
    """Prefer a sign change near the most accurate sample. Avoid extrapolation."""
    delta = y - goal
    hits = np.flatnonzero(delta[:-1] * delta[1:] <= 0)
    if not len(hits):
        return T[np.argmin(abs(delta))]
    i = min(hits, key=lambda j: abs(delta[j]) + abs(delta[j + 1]))
    fraction = abs(delta[i]) / max(abs(delta[i]) + abs(delta[i + 1]), 1.0e-14)
    return T[i] + fraction * (T[i + 1] - T[i])


def diagnose(data, sizes, T):
    stiffness, defects, _, eta, xi, chi = data
    # Hasenbusch, arXiv:cond-mat/0502556, Eq. 36, square with periodic boundaries.
    xi_limit = 0.7506912
    nk = 2 / np.pi
    axis = 1 / np.log(sizes)
    raw = np.array([crossing(T, y / T, nk) for y in stiffness])
    average = np.average(raw, weights=sizes)
    diag = {
        "diagnostic_abscissa_values": axis,
        "size_transition_estimates": raw,
        "size_weighted_transition_estimate": average,
    }
    for tag, y, target in (("finite_size", stiffness / T, nk), ("dimensionless_ratio", xi, xi_limit)):
        slope, intercept = np.polyfit(axis, y, 1)
        temp = crossing(T, intercept, target)
        diag[tag + "_intercepts"] = intercept
        diag[tag + "_slopes"] = slope
        diag[tag + "_transition_estimate"] = temp
        diag[tag + "_transition_residual"] = np.interp(temp, T, intercept) - target
    exponent = crossing(T, eta, 0.25)
    diag["exponent_transition_estimate"] = exponent
    diag["exponent_transition_residual"] = np.interp(exponent, T, eta) - 0.25
    for response, y in ((False, stiffness), (True, chi)):
        fit, trace = sweep(y, sizes, T, response)
        key = "response_sweep" if response else "residual_sweep"
        name = "response" if response else "preferred"
        diag[key + "_min_axis_values"] = sizes[:-2]
        for col, field in enumerate(("axis_a", "offset", "residual")):
            diag[key + "_best_" + field + "_values"] = fit[:, col]
        diag[key + "_traces"] = trace
        # Select a stable row closest to the median with more sizes winning ties.
        k = np.argmin(abs(fit[:, 0] - np.median(fit[:, 0])))
        diag["selected_" + key + "_min_axis"] = sizes[k]
        diag[name + "_transition_temperature"] = fit[k, 0]
        diag[name + "_offset_value"] = fit[k, 1]
        diag[name + "_residual_value"] = fit[k, 2]
        diag[key + "_stability_spread"] = np.ptp(fit[:, 0])
    temp = diag["preferred_transition_temperature"]
    diag["preferred_inverse_temperature"] = 1 / temp
    parts = np.array(
        [
            temp,
            average,
            diag["finite_size_transition_estimate"],
            diag["dimensionless_ratio_transition_estimate"],
            exponent,
        ]
    )
    diag["transition_component_estimates"] = parts
    diag["consensus_transition_temperature"] = np.median(parts)
    diag["consensus_transition_spread"] = np.ptp(parts)
    ratio = np.interp(temp, T, stiffness[-1]) / temp
    summary = dict(
        scan_axis_a_values=T,
        scan_axis_b_values=sizes,
        transition_temperature_estimate=temp,
        inverse_transition_temperature_estimate=1 / temp,
        stiffness_jump_ratio_at_transition=ratio,
        stiffness_jump_residual=ratio - nk,
        correlation_exponent_at_transition=np.interp(temp, T, eta),
        defect_density_span=defects[-1, -1] - defects[-1, 0],
        dimensionless_ratio_at_transition=np.interp(temp, T, diag["dimensionless_ratio_intercepts"]),
        transition_estimate_spread=np.ptp(parts),
    )
    return summary, diag


def estimate(samples, profiles, sizes, T, r, window):
    m = samples.shape[2]
    if m < 2 or profiles.shape[1] != m:
        raise ValueError("At least two aligned jackknife blocks required")
    args = (sizes, T, r, window)
    data = observables(samples.sum(axis=2), profiles.sum(axis=1), *args)
    summary, diag = diagnose(data, sizes, T)
    jack = []
    for k in range(m):
        sub = observables(
            samples.sum(axis=2) - samples[:, :, k], profiles.sum(axis=1) - profiles[:, k], *args
        )
        jack.append(diagnose(sub, sizes, T)[1])
    diag["jackknife_block_count"] = m
    for name, key in (
        ("transition_component_uncertainties", "transition_component_estimates"),
        ("preferred_transition_uncertainty", "preferred_transition_temperature"),
        ("preferred_residual_uncertainty", "preferred_residual_value"),
        ("response_transition_uncertainty", "response_transition_temperature"),
        ("response_residual_uncertainty", "response_residual_value"),
        ("consensus_temperature_uncertainty", "consensus_transition_temperature"),
    ):
        diag[name] = np.std([sub[key] for sub in jack], axis=0) * np.sqrt(m - 1)
    return data, summary, diag
