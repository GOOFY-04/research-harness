"""Five organic pools with daily implicit turnover and carbon-nitrogen accounting.

The transfer graph is a reduced CENTURY-style hypothesis. Rate constants are
per year. Mineral N is an implicit external reservoir. The starting pool
shares and turnover rates were screened on a public development example.
They are modeling assumptions and do not represent site measurements.
"""

import numpy as np


def turnover(clay):
    if not 0 <= clay <= 1:
        raise ValueError("Clay fraction must lie in [0, 1]")
    rates = np.array([18.0, 3.2, 6.0, 0.16, 0.0045])
    flow = np.zeros((5, 5))
    flow[2, 0] = 0.45
    flow[2, 1] = 0.45 * 0.8
    flow[3, 1] = 0.70 * 0.2
    flow[4, 2] = 0.003 + 0.032 * clay
    flow[3, 2] = 1 - (0.85 - 0.68 * clay) - flow[4, 2]
    flow[4, 3] = 0.003 + 0.009 * clay
    flow[2, 3] = 0.45 - flow[4, 3]
    flow[2, 4] = 0.45
    return rates / 365, flow


def simulate(site, temperature, water, litter_c, litter_n):
    """Return end-of-day C and N stocks and three daily fluxes, all in grams per m2.

    Columns of the flux array are respiration, net nitrogen mineralization and
    gross nitrogen immobilization. A negative net flux means mineral uptake.
    Water is volumetric moisture, temperature is in degrees Celsius, and both
    litter inputs are daily additions in grams per m2. Transfer N uses receiver
    C:N and donor N is updated implicitly with the same daily turnover as C.
    """
    temperature, water, litter_c, litter_n = (
        np.asarray(x, float) for x in (temperature, water, litter_c, litter_n)
    )
    if temperature.ndim != 1 or not temperature.size:
        raise ValueError("A nonempty time series is required")
    n = len(temperature)
    if any(
        x.shape != (n,) or not np.isfinite(x).all() for x in (temperature, water, litter_c, litter_n)
    ):
        raise ValueError("Expected aligned daily snapshots")
    if (litter_c < 0).any() or (litter_n < 0).any():
        raise ValueError("Negative litter")
    wp = site["theta_wilting_point"]
    fc = site["theta_field_capacity"]
    if not 0 <= wp < fc <= 1 or (water < 0).any() or (water > 1).any():
        raise ValueError("Invalid moisture limits")
    if not all(
        np.isfinite(site[k]) and site[k] > 0 for k in ("q10", "initial_soc_kgCm2", "initial_son_kgNm2")
    ):
        raise ValueError("Expected positive Q10 and initial stocks")
    activity = np.clip((water - wp) / (fc - wp), 0.0, 1.0) * site["q10"] ** (
        (temperature - 15.0) / 10.0
    )
    rates, M = turnover(site["clay_fraction"])
    ratios = np.asarray(site["pool_cn_ratios"], float)
    if (
        ratios.shape != (5,)
        or not np.isfinite(ratios).all()
        or not (ratios > 0).all()
        or ratios[0] >= ratios[1]
    ):
        raise ValueError("Invalid C:N ratios or litter order")
    expected = ["Metabolic Litter", "Structural Litter", "Active SOM", "Slow SOM", "Passive SOM"]
    if list(site.get("pool_names", expected)) != expected:
        raise ValueError("Unexpected pool order")
    if not np.isfinite(activity).all():
        raise ValueError("Invalid thermal response")
    fractions = np.array([0.03, 0.07, 0.10, 0.65, 0.15])
    C = 1000 * site["initial_soc_kgCm2"] * fractions
    N = 1000 * site["initial_son_kgNm2"] * (C / ratios) / (C / ratios).sum()
    carbon = np.empty((n, 5))
    nitrogen = np.empty_like(carbon)
    flux = np.empty((n, 3))
    identity = np.eye(5)
    for i in range(n):
        gain_c = np.zeros(5)
        gain_n = np.zeros(5)
        gain_c[0] = np.clip(
            (litter_n[i] - litter_c[i] / ratios[1]) / (1 / ratios[0] - 1 / ratios[1]), 0, litter_c[i]
        )
        gain_c[1] = litter_c[i] - gain_c[0]
        gain_n[0] = min(litter_n[i], gain_c[0] / ratios[0])
        gain_n[1] = litter_n[i] - gain_n[0]
        k = activity[i] * rates
        next_c = np.linalg.solve(identity + (identity - M) * k[None, :], C + gain_c)
        loss = k * next_c
        transfers = M @ loss
        N_needed = transfers / ratios
        next_n = (N + gain_n + N_needed) / (1 + k)
        released = next_n * k
        respiration = loss.sum() - transfers.sum()
        net = released.sum() - N_needed.sum()
        deficit = (M.T @ (1 / ratios)) * loss - released
        flux[i] = [respiration, net, np.maximum(deficit, 0).sum()]
        if not (np.isfinite(next_c).all() and np.isfinite(next_n).all() and np.isfinite(flux[i]).all()):
            raise ArithmeticError("Non-finite pools or fluxes")
        if (
            abs((next_c - C).sum() + respiration - litter_c[i]) > 1.0e-8
            or abs((next_n - N).sum() + net - litter_n[i]) > 1.0e-8
            or np.min(next_c) < 0
            or np.min(next_n) < 0
        ):
            raise ArithmeticError("Failed daily pool balance")
        carbon[i], nitrogen[i] = next_c, next_n
        C, N = next_c, next_n
    return carbon, nitrogen, flux
