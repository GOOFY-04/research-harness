"""Leaf-scale C3 and C4 assimilation coupled to a Ball-Berry stomatal closure."""

from math import exp, isfinite


def leaf_response(params, forcing, par, *, ci_init=None):
    """Solve for intercellular pressure by bracketing the diffusion residual.

    Inputs use Pa, K, boundary-layer resistance in s/m and PAR in W/m².
    Return net uptake (µmol m^-2 s^-1), resistance (s/m), intercellular CO2 (Pa),
    stomatal conductance (mol m^-2 s^-1) and the number of residual evaluations.
    When net uptake is nonpositive, use the intercept conductance.
    """
    T, P, ca, oxygen, vpd, rb, stress = (
        float(forcing[key])
        for key in ("t_air_K", "p_atm_Pa", "co2_pa", "o2_pa", "vpd_Pa", "rb_sm", "btran")
    )
    capacity, slope, b0, alpha, nitrogen = (
        float(params[key]) for key in ("vcmax25", "bb_slope", "bb_intercept", "alpha_q", "n_factor")
    )
    par = float(par)
    pathway = params["pathway"]
    if (
        pathway not in ("C3", "C4")
        or min(P, ca, b0) <= 0
        or not 200 <= T <= 350
        or min(oxygen, rb, stress, capacity, slope, alpha, nitrogen, par) < 0
        or stress > 1
        or not all(
            map(isfinite, (T, P, ca, oxygen, vpd, rb, stress, capacity, slope, b0, alpha, nitrogen, par))
        )
    ):
        raise ValueError("Invalid leaf parameters or forcing")
    # The supplied capacity convention includes a high-temperature inhibition term.
    R = 8.314
    Tc = T - 273.15
    exponent = (Tc - 25) / 10
    vcmax = capacity * nitrogen * stress * 2.4**exponent / (1 + exp((-2.2e5 / (Tc + 273.16) + 710) / R))
    Rd = 0.015 * vcmax
    Kc, Ko = 30 * 2.1**exponent, 30000 * 1.2**exponent
    gamma = 0.5 * (Kc / Ko) * oxygen * 0.21
    J = alpha * 4.6 * par
    cf = P / (R * T)
    esat = 610.8 * exp(17.27 * Tc / (Tc + 237.3))
    humidity = min(1.0, max(0.25, 1.0 - vpd / esat))

    def evaluate(ci):
        if par == 0:
            net = -Rd
        elif pathway == "C3":
            Wc = vcmax * (ci - gamma) / (ci + Kc * (1 + oxygen / Ko))
            Wj = J * (ci - gamma) / max(4 * ci + 8 * gamma, 1e-25)
            net = min(Wc, Wj, 0.5 * vcmax) - Rd
        else:
            net = min(vcmax, J, 4000 * vcmax * ci / P) - Rd
        mol = net * 1e-6
        surface = ca - 1.37 * rb * mol / cf * P
        if surface <= 0:
            return float("inf"), None
        gs = b0 + slope * max(mol, 0.0) * humidity * P / surface
        rs = cf / gs
        return ci - (surface - 1.65 * rs * mol / cf * P), (net, rs, ci, gs)

    # At compensation or higher, gross assimilation is nonnegative. The
    # respiratory pressure increase at minimum conductance thus bounds the root.
    low = 0.0
    high = ca + P * Rd * 1e-6 * (1.37 * rb / cf + 1.65 / b0)
    if pathway == "C3":
        high = max(high, gamma)
    if ci_init is None:
        ci_init = (0.7 if pathway == "C3" else 0.4) * ca
    if not isfinite(ci_init) or ci_init < 0:
        raise ValueError("Invalid initial pressure")
    guess = float(ci_init)
    for it in range(1, 65):
        residual, outputs = evaluate(guess)
        if abs(residual) <= 1e-9:
            return (*outputs, it)
        if residual > 0:
            high = min(high, guess)
        else:
            low = max(low, guess)
        # A light- or capacity-limited leaf has a constant net rate. Try the
        # pressure predicted by that rate once, then keep halving the bracket.
        trial = guess - residual
        if it == 1 and low <= trial <= high:
            guess = trial
        else:
            guess = 0.5 * (low + high)
    raise ArithmeticError("Intercellular carbon pressure did not converge")
