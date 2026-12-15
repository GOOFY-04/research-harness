"""Daily water budget from a semi-implicit Richards column and a groundwater reservoir."""

import math

import numpy as np
from scipy.linalg import solve_banded


def _flux_step(theta, dz, z, sat, psi0, b, k0, dt, rain, demand, root, depth, aquifer, sy, fmax):
    # Internally the vertical coordinate and amounts are in meters, positive downward.
    residual = 0.05 * sat
    wet = np.clip(theta / sat, 0.05, 1.0)
    # Clapp-Hornberger / Campbell hydraulic functions.
    head = psi0 * wet ** (-b)
    dh = -b * head / theta
    k = k0 * wet ** (2 * b + 3)
    # Exponential saturated fraction and subsurface runoff, no frozen soil.
    runoff = rain * fmax * math.exp(-1.7 * depth)
    infiltration = min(rain - runoff, k0[0] * dt)
    runoff = rain - infiltration
    wilting = (abs(psi0) / 150.0) ** (1.0 / b)
    capacity = (abs(psi0) / 3.0) ** (1.0 / b)
    stress = np.clip((wet - wilting) / (capacity - wilting), 0.0, 1.0)
    uptake = np.minimum(np.maximum(0.0, (theta - residual) * dz), demand * root * stress)
    # A single tridiagonal linearization treats the capillary gradient implicitly.
    spacing = np.diff(z)
    a = k0[:-1] * ((theta[:-1] + theta[1:]) / (sat[:-1] + sat[1:])) ** (b[:-1] + b[1:] + 3)
    factor = dt * a / spacing
    internal = dt * a + factor * (head[:-1] - head[1:])
    to_aquifer = dt * k[-1] * (1 + head[-1] / max(depth - z[-1], 0.5 * dz[-1]))
    to_aquifer = max(-aquifer, to_aquifer)
    rhs = -uptake.copy()
    rhs[0] += infiltration
    rhs[-1] -= to_aquifer
    rhs[1:] += internal
    rhs[:-1] -= internal
    tri = np.zeros((3, len(dz)))
    tri[1] = dz
    tri[1, :-1] += factor * dh[:-1]
    tri[1, 1:] += factor * dh[1:]
    tri[0, 1:] = -factor * dh[1:]
    tri[2, :-1] = -factor * dh[:-1]
    delta = solve_banded((1, 1), tri, rhs)
    # Return any saturation excess upward. An overshoot at the top becomes runoff.
    water = (theta + delta) * dz
    for j in range(len(theta) - 1, -1, -1):
        excess = max(0.0, water[j] - dz[j] * sat[j])
        water[j] -= excess
        if j:
            water[j - 1] += excess
        else:
            runoff += excess
            infiltration = max(0.0, infiltration - excess)
    if np.any(water < dz * residual - 1e-11):
        raise ArithmeticError("Step exceeds available pore water")
    theta = water / dz
    baseflow = min(aquifer + to_aquifer, (0.00125 / 86400) * math.exp(-2.5 * depth) * dt)
    aquifer += to_aquifer - baseflow
    depth = max(0.0, depth + (baseflow - to_aquifer) / sy)
    return (
        theta,
        depth,
        aquifer,
        np.array([infiltration, runoff, to_aquifer, baseflow, max(0.0, to_aquifer), sum(uptake)]),
    )


def simulate(profile, site, rain_mm, pet_mm):
    """Compute daily moisture, groundwater and fluxes from an ASI-style column.

    The non-frozen soil model uses an exponential root distribution with
    0.4 m scale and a 0.2 specific yield. Inputs are daily totals in mm.
    Return volumetric moisture, water table depth (m) and storage (mm),
    and six daily fluxes in mm: infiltration, runoff, net recharge, baseflow,
    positive bottom drainage and actual evapotranspiration. Recharge may be
    negative when groundwater sustains an upward capillary flux.
    """
    dz, z, sat, psi0, b, k0, theta = [
        np.asarray(profile[name], dtype=float)
        for name in (
            "layer_thicknesses_m",
            "layer_centers_m",
            "theta_sat",
            "psi_sat_m",
            "b_param",
            "k_sat_m_s",
            "theta_init",
        )
    ]
    dt = site["dt_seconds"]
    n, days = profile["n_layers"], site["n_days"]
    if (
        type(n) is not int
        or n < 2
        or any(q.shape != (n,) or not np.isfinite(q).all() for q in (dz, z, sat, psi0, b, k0, theta))
        or np.any(dz <= 0)
        or np.any(z <= 0)
        or np.any(np.diff(z) <= 0)
        or np.any((sat <= 0) | (sat > 1))
        or np.any(k0 <= 0)
        or np.any((psi0 >= 0) | (psi0 <= -3))
        or np.any(b <= 0)
        or np.any((theta < 0.05 * sat) | (theta > sat))
    ):
        raise ValueError("Invalid layer geometry, hydraulic properties or initial moisture")
    rain_mm, pet_mm = (np.asarray(series, dtype=float) for series in (rain_mm, pet_mm))
    if (
        type(days) is not int
        or days < 1
        or any(
            q.shape != (days,) or np.any(q < 0) or not np.isfinite(q).all() for q in (rain_mm, pet_mm)
        )
    ):
        raise ValueError("Forcings must be finite, nonnegative daily totals")
    depth = site["init_water_table_m"]
    if (
        not all(math.isfinite(x) for x in (dt, depth, site["topo_index"]))
        or not 0 < dt <= 86400
        or depth < 0
    ):
        raise ValueError("Invalid site metadata")
    steps = round(86400 / dt)
    if abs(steps * dt - 86400) > 1e-8:
        raise ValueError("Time step must divide one day")
    sy = 0.2
    aquifer = sy * max(1.0, 10.0 - depth)
    fmax = 1 / (1 + math.exp(min(700.0, 8.0 - site["topo_index"])))
    root = dz * np.exp(-(z - z[0]) / 0.40)
    root /= sum(root)
    states, ground, budget = [], [], []
    for rain, pet in zip(rain_mm, pet_mm):
        before = theta @ dz + aquifer
        total = np.zeros(6)
        for step in range(steps):
            theta, depth, aquifer, q = _flux_step(
                theta,
                dz,
                z,
                sat,
                psi0,
                b,
                k0,
                dt,
                rain * 0.001 / steps,
                pet * 0.001 / steps,
                root,
                depth,
                aquifer,
                sy,
                fmax,
            )
            total += q
        after = theta @ dz + aquifer
        if (
            not np.isfinite(after)
            or abs(after - before - (rain * 0.001 - total[[1, 3, 5]].sum())) >= 1e-9
        ):
            raise ArithmeticError("Daily water balance did not close")
        states.append(theta.copy())
        ground.append([depth, aquifer * 1000])
        budget.append(total * 1000)
    return np.asarray(states), np.asarray(ground), np.asarray(budget)
