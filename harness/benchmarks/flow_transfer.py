"""Transfer positive excess resistance between concentration and flux measurements."""
import numpy as np


def transfer_excess(loading, flux, resistance, target, query, physical, gate, log_bulk):
    """Return a log blend for one target concentration.

    The activation gate runs from zero at low flux to one at high flux.
    The low-flow limit follows measured bulk excess viscosity ratios. The
    high-flow limit uses the concentration ratio. Only the measured part
    of the blend is clamped to the end of each observed flux interval.
    """
    loading, flux, resistance, query, physical, gate = (
        np.asarray(a, dtype=float) for a in (loading, flux, resistance, query, physical, gate)
    )
    if (loading.ndim != 1 or not loading.size or loading.shape != flux.shape
            or flux.shape != resistance.shape or query.ndim != 1 or not query.size
            or query.shape != physical.shape or query.shape != gate.shape
            or not np.isscalar(target) or not np.isfinite(target) or target <= 0):
        raise ValueError("Expected aligned measurement and query vectors with a positive target")
    for values in (loading, flux, resistance, query, physical):
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Measurements and predicted resistance must be positive and finite")
    if not np.all((gate >= 0) & (gate <= 1)):
        raise ValueError("Activation must be in [0, 1]")
    levels = np.unique(loading)
    left, right = levels[levels < target], levels[levels > target]
    if target in levels:
        anchors = [target]
    else:
        anchors = list(left[-1:]) + list(right[:1])
    estimates = []
    for anchor in anchors:
        mask = loading == anchor
        order = np.argsort(flux[mask])
        log_flux = np.log(flux[mask][order])
        if not np.all(np.diff(log_flux) > 0):
            raise ValueError("Duplicate flux for one concentration")
        log_rf = np.log(resistance[mask][order])
        apparent = np.exp(np.interp(np.log(query), log_flux, log_rf))
        ratio = np.log(target / anchor)
        bulk_ratio = float(log_bulk(target)) - float(log_bulk(anchor))
        if not np.isfinite(bulk_ratio):
            raise ValueError("No finite bulk index for target and anchors")
        power = ratio + np.sqrt(1. - gate) * (bulk_ratio - ratio)
        estimates.append(np.log1p(np.exp(power) * np.maximum(0., apparent - 1.)))
    mix = 0. if len(anchors) == 1 else np.log(target/anchors[0]) / np.log(anchors[1]/anchors[0])
    anchor_prediction = (1. - mix) * estimates[0] + mix * estimates[-1]
    result = np.exp(.75 * anchor_prediction + .25 * np.log(physical))
    if not np.all(np.isfinite(result) & (result > 0)):
        raise ValueError("Transfer exceeds numerical range")
    return result
