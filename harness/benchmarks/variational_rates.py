"""Harmonic free energies and semiclassical transmission on a sampled 2D barrier."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import expit


def oscillator(wavenumbers, temperatures, constants):
    """Quantum harmonic free energy in kJ/mol including zero-point energy."""
    if any(
        np.ndim(a) != 1 or not len(a) or not np.all(np.isfinite(a) & (np.asarray(a) > 0))
        for a in (temperatures, wavenumbers)
    ):
        raise ValueError("Expected positive frequencies and temperatures")
    energy = constants["hc_kJ_mol_per_cm"] * np.asarray(wavenumbers)
    rt = constants["R_kJ_mol_K"] * np.asarray(temperatures)[:, None]
    return energy / 2 + rt * np.log(-np.expm1(-energy / rt))


def curvature(offsets, samples):
    # Estimate an effective local quadratic well around the low-energy part of each scan.
    out = []
    for row in samples:
        weight = np.exp(-0.5 * (row - row.min()) / 2.5)
        coef = np.polynomial.polynomial.polyfit(offsets, row, 2, w=weight)
        out.append(2 * coef[2])
    return np.array(out)


def actions(s, barrier, mass, grid, energies, scale):
    """Integrate along the supplied corridor and find a lower-action monotone grid path."""
    x, y, v = grid
    ml, mt = mass
    cost = np.sqrt(np.maximum(barrier[None, :] - energies[:, None], 0) * ml[None, :])
    fixed = scale * trapezoid(cost, s, axis=1)
    # Use nearest sampled wells as endpoints. Relax all adjacent x-column
    # connections within three y-steps using the trapezoid rule.
    left = int(np.argmin(np.min(v[: len(x) // 2], axis=1)))
    right = len(x) // 2 + int(np.argmin(np.min(v[len(x) // 2 :], axis=1)))
    start = int(np.argmin(v[left]))
    end = int(np.argmin(v[right]))
    count = len(energies)
    dp = np.full((count, len(y)), np.inf)
    dp[:, start] = 0.0
    prev = []
    idx = np.arange(len(y))[:, None] + np.arange(-3, 4)[None, :]
    invalid = (idx < 0) | (idx >= len(y))
    idx = np.clip(idx, 0, len(y) - 1)
    jump = y[:, None] - y[idx]
    root = np.sqrt(np.maximum(v[None] - energies[:, None, None], 0))
    for j in range(left + 1, right + 1):
        t = (j - left - 0.5) / (right - left)
        ds = np.sqrt(
            np.interp(t, s / s[-1], ml) * (x[j] - x[j - 1]) ** 2 + np.interp(t, s / s[-1], mt) * jump**2
        )
        ds[invalid] = np.inf
        edge = 0.5 * (root[:, j - 1, idx] + root[:, j, :, None])
        edge[:, invalid] = 1.0
        # Equal action in classically allowed regions. Prefer a short continuation.
        trial = dp[:, idx] + (edge + 1e-12) * ds
        choice = np.argmin(trial, axis=2)
        prev.append(idx[np.arange(len(y)), choice])
        dp = np.min(trial, axis=2)
    j = np.full(count, end, dtype=int)
    steps = [j]
    for a in prev[::-1]:
        j = a[np.arange(count), j]
        steps.append(j)
    trace = np.stack(steps[::-1], axis=1)
    col = np.arange(left, right + 1)
    path = np.stack([np.broadcast_to(x[col], trace.shape), y[trace], v[col, trace]], axis=-1)
    return fixed, scale * dp[:, end], path


def thermal_average(energy, transmission, top, rt):
    integral = trapezoid(
        transmission[None, :] * np.exp((top - energy[None, :]) / rt[:, None]), energy, axis=1
    )
    return 1 + integral / rt


def estimate(s, tube, offsets, grid, masses, temps, constants):
    x, y, v = grid
    if (
        any(
            np.ndim(t) != 1 or len(t) < limit or not np.all(np.diff(t) > 0)
            for t, limit in [(s, 6), (offsets, 5), (x, 2), (y, 2)]
        )
        or not np.isclose(s[0], 0.0)
        or not np.isclose(np.min(abs(offsets)), 0.0)
    ):
        raise ValueError("Expected increasing coordinates, a zero arc origin and a central scan")
    if (
        tube.shape != (len(s), len(offsets))
        or v.shape != (len(x), len(y))
        or np.shape(masses) != (2, len(s))
        or not np.all(np.asarray(masses) > 0)
        or any(not np.isfinite(t).all() for t in (s, offsets, x, y, tube, v, masses))
    ):
        raise ValueError("Invalid surface grid, masses or transverse scan")
    scale = constants["frequency_scale_cm1_per_sqrt_kj_mol_coord2"]
    ml, mt = masses
    potential = tube[:, np.argmin(abs(offsets))]
    saddle = int(np.argmax(potential))
    if not 2 <= saddle < len(s) - 2 or potential[saddle] <= potential[0]:
        raise ValueError("Need a positive barrier with an interior saddle")
    origin = potential[0]
    barrier = potential - origin
    height = barrier[saddle]
    transverse = curvature(offsets, tube)
    if not np.all(transverse > 0):
        raise ValueError("Nonpositive transverse curvature")
    freq = scale * np.sqrt(transverse / mt)
    z = oscillator(freq, temps, constants)
    # Include the bound longitudinal normal mode in the reactant partition function.
    long_k = 2 * np.polynomial.polynomial.polyfit(s[:6] - s[0], barrier[:6], 2)[2]
    if long_k <= 0:
        raise ValueError("Expected a bound longitudinal reactant mode")
    long = oscillator(np.array([scale * np.sqrt(long_k / ml[0])]), temps, constants)
    reactant = long[:, 0] + z[:, 0]
    free = barrier[None, :] + z - reactant[:, None]
    opt = free.argmax(axis=1)
    variational = free[np.arange(len(temps)), opt]
    local = free[:, saddle]
    rt = constants["R_kJ_mol_K"] * temps
    log_prefactor = np.log10(constants["kB_over_h_s_per_K"] * temps)

    def rate(b):
        return log_prefactor - b / (rt * np.log(10.0))

    region = slice(saddle - 2, saddle + 3)
    second = 2 * np.polynomial.polynomial.polyfit(s[region] - s[saddle], barrier[region], 4)[2]
    if second >= 0:
        raise ValueError("Expected negative saddle curvature")
    crossover = constants["hc_over_kB_K_cm"] / (2 * np.pi) * scale * np.sqrt(-second / ml[saddle])
    energy = np.linspace(0.01, 0.99, 56) * height
    x, y, V = grid
    act, minimum, path = actions(
        s, barrier, masses, (x, y, V - origin), energy, constants["semiclassical_action_scale"]
    )
    path[..., 2] += origin
    two = np.minimum(act, minimum)
    corr = expit(-2 * act)
    trans = expit(-2 * two)
    kappa = thermal_average(energy, corr, height, rt)
    boost = thermal_average(energy, trans, height, rt)
    return dict(
        freq=freq,
        free=free,
        opt=opt,
        saddle=saddle,
        crossover=crossover,
        variational=variational,
        local=local,
        local_rate=rate(local),
        opt_rate=rate(variational),
        enhanced=rate(variational) + np.log10(boost),
        kappa=kappa,
        boost=boost,
        energy=energy,
        act=act,
        two=two,
        trans=trans,
        corr=corr,
        path=path,
        ratio=two / act,
        raw=minimum,
    )
