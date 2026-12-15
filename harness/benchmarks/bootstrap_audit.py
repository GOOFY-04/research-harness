"""Rank anonymized interval engines with calibration panels and jackknife checks."""

from statistics import NormalDist

import numpy as np


def statistic(x, case):
    kind = case["statistic_name"]
    params = case["statistic_parameters"]
    if kind == "mean":
        return np.mean(x, axis=-1)
    if kind == "coefficient_of_variation":
        return x.std(axis=-1, ddof=params["std_ddof"]) / x.mean(axis=-1)
    if kind == "upper_tail_rate" and params["comparison"] == ">=":
        return (x >= params["threshold"]).mean(axis=-1)
    if kind == "median":
        return np.median(x, axis=-1)
    raise ValueError("Unknown statistic")


def intervals(data, panels, case, level):
    """Deterministic bootstrap variants for each row of a sample matrix."""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    panels = np.asarray(panels)
    if (
        data.ndim != 2
        or not data.size
        or data.shape[1] < 2
        or not 0 < level < 1
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected finite samples and a confidence level between zero and one")
    if panels.ndim == 2:
        panels = panels[None]
    n = data.shape[1]
    if (
        panels.ndim != 3
        or panels.shape[0] not in (1, len(data))
        or panels.shape[1] < 2
        or panels.shape[2] != n
        or panels.dtype.kind not in "iu"
        or (panels < 0).any()
        or (panels >= n).any()
    ):
        raise ValueError("Bad bootstrap index panel")
    m = panels.shape[1]
    r = np.arange(len(data))
    target = statistic(data, case)
    draws = statistic(data[r[:, None, None], panels], case)
    alpha = (1 - level) / 2
    tails = np.array([alpha, 1 - alpha])
    ordinary = np.quantile(draws, tails, axis=1).T
    exclude = np.where(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)
    jack = statistic(data[:, exclude], case)
    if any(not np.isfinite(a).all() for a in (target, draws, jack)):
        raise ValueError("Undefined sample, bootstrap or jackknife statistic")
    centered = jack.mean(axis=1, keepdims=True) - jack
    accel = np.sum(centered**3, axis=1) / (
        6.0 * np.maximum(np.sum(centered**2, axis=1), 1.0e-25) ** 1.5
    )
    norm = NormalDist()
    z = np.array([norm.inv_cdf(q) for q in tails])
    out = {
        "percentile": ordinary,
        "basic": 2 * target[:, None] - ordinary[:, ::-1],
        "normal": target[:, None] + z * draws.std(axis=1, ddof=1)[:, None],
    }
    for weight, variant in [(0.0, "strict"), (0.5, "mid"), (1.0, "inclusive")]:
        p = (
            (draws < target[:, None]).sum(axis=1) + weight * (draws == target[:, None]).sum(axis=1)
        ) / m
        z0 = np.array([norm.inv_cdf(t) for t in np.clip(p, 0.5 / m, 1 - 0.5 / m)])[:, None]
        for factor, key in (
            [(1.0, variant), (0.0, "bias"), (-1.0, "reverse")] if weight == 0.5 else [(1.0, variant)]
        ):
            arg = z0 + (z0 + z) / (1 - factor * accel[:, None] * (z0 + z))
            probs = np.array([norm.cdf(t) for t in arg.ravel()]).reshape(arg.shape)
            out[key] = np.array([np.quantile(row, q) for row, q in zip(draws, probs)])
    return out, target


def load_study(p):
    import csv
    import json

    manifest = json.loads((p / "study_manifest.json").read_bytes())
    probes = json.loads((p / "probe_manifest.json").read_bytes())
    cases = manifest["cases"]
    info = np.load(p / "engine_interval_panels.npz")
    engines = [str(k) for k in info["engine_ids"]]
    if sorted(engines) != sorted(manifest["engine_ids"]) or list(info["case_ids"]) != [
        c["case_id"] for c in cases
    ]:
        raise ValueError("Engine or case index differs from study manifest")
    with (p / "observed_samples.csv").open() as f:
        records = list(csv.DictReader(f))
    observed = np.load(p / "resample_panels.npz")
    calibration = np.load(p / "calibration_samples.npz")
    resample = np.load(p / "calibration_resample_panels.npz")
    estimates = []
    pred = []
    cal = []
    targets = []
    values = []
    for case in cases:
        key = case["case_id"]
        data = sorted(
            [r for r in records if r["case_id"] == key], key=lambda r: int(r["observation_id"])
        )
        x = np.array([float(r["value"]) for r in data])
        level = manifest["confidence_level"]
        a, u = intervals(x, observed[key], case, level)
        b, v = intervals(calibration[key], resample[key], case, level)
        estimates.append(u[0])
        pred.append(a)
        cal.append(b)
        targets.append(statistic(calibration[key].ravel(), case))
        values.append(v)
    obs = {k: np.array([d[k][0] for d in pred]) for k in pred[0]}
    trials = {k: np.array([d[k] for d in cal]) for k in cal[0]}

    def panel(k):
        return np.stack([info[k + "_" + side] for side in ("low", "high")], axis=-1)

    if not np.allclose(estimates, info["observed_stat"]):
        raise ValueError("Observed statistics disagree with the supplied panel")
    return (
        manifest,
        probes,
        engines,
        np.array(estimates),
        np.array(targets),
        obs,
        trials,
        panel("observed"),
        panel("calibration"),
        panel("baseline"),
        panel("probe_panel_02"),
        panel("probe_panel_03"),
    )


def audit(level, engines, est, target, obs, trials, y, z, base, alt, splits):
    """Summarize miscoverage and probe evidence without using case identifiers as features."""
    e, c = len(engines), len(est)
    if (
        not 0 < level < 1
        or e < 2
        or len(set(engines)) != e
        or not c
        or est.shape != (c,)
        or target.shape != (c,)
        or base.shape != (c, 2)
        or y.shape != (e, c, 2)
        or alt.shape != y.shape
        or any(
            a.ndim != 4 or a.shape[:2] != (e, c) or not a.shape[2] or a.shape[-1] != 2
            for a in (z, splits)
        )
        or any(a.shape != (c, 2) for a in obs.values())
        or any(a.shape != z.shape[1:] for a in trials.values())
    ):
        raise ValueError("Inconsistent interval panel dimensions or identifiers")
    if not np.isfinite([est, target]).all() or any(
        not np.isfinite(a).all() or (a[..., 1] < a[..., 0]).any()
        for a in (base, y, z, alt, splits, *obs.values(), *trials.values())
    ):
        raise ValueError("Nonfinite observations or invalid interval bounds")
    w = np.diff(base, axis=-1).ravel()
    ref_width = np.diff(trials["percentile"], axis=-1)[..., 0]
    if (w <= 0).any() or (ref_width <= 0).any():
        raise ValueError("Calibration requires nondegenerate percentile intervals")
    miss_low = (target[:, None] < z[..., 0]).mean(axis=-1)
    miss_high = (target[:, None] > z[..., 1]).mean(axis=-1)
    cov = 1 - miss_low - miss_high
    gap = np.abs(cov - level)
    balance = np.abs(miss_low - miss_high)
    width = z[..., 1] - z[..., 0]
    ratios = width / ref_width
    dispersion = cov.std(axis=-1)

    def distance(method):
        calibration = np.mean(np.abs(z - trials[method]) / ref_width[None, :, :, None], axis=(-2, -1))
        observed = np.mean(np.abs(y - obs[method]) / w[None, :, None], axis=-1)
        return 0.85 * calibration + 0.15 * observed

    plain = distance("percentile")
    reflection = distance("basic")
    expected = trials["strict"].mean(axis=-1)
    bias = (z.mean(axis=-1) - expected) / ref_width
    shape = np.mean(np.abs(bias), axis=-1)
    scale = np.mean(np.abs(y - alt) / w[None, :, None], axis=-1)
    spread = np.mean(splits.std(axis=2) / w[None, :, None], axis=-1)
    instability = np.mean(np.abs(splits.mean(axis=2) - y) / w[None, :, None], axis=-1)
    probes = np.stack((plain, reflection, scale, spread, shape), axis=-1)

    # Evidence for an alias requires repeated near-equality, independent of ID and order.
    def mean(a):
        return a.mean(axis=1)

    # Check if the observed relative width is reproducible on calibration panels.
    mismatch = np.abs((y[..., 1] - y[..., 0]) / w - ratios.mean(axis=-1))
    signals = {
        "baseline_quantile_alias": 0.026 - mean(plain),
        "reflection_alias": 0.03 - mean(reflection),
        "discrete_boundary_mismatch": np.median(0.015 - distance("inclusive"), axis=1),
        "shape_correction_mismatch": 0.35 * (mean(shape) - 0.025),
        "scale_response_mismatch": np.maximum(mean(scale) - 0.021, 0.5 * (mean(mismatch) - 0.025)),
        "noise_amplifying_engine": mean(instability) - 0.026,
    }
    labels = {k: v.copy() for k, v in signals.items()}
    labels["reliable_engine"] = np.zeros(len(engines))
    quality = gap + 0.35 * balance + 0.08 * abs(ratios.mean(axis=-1) - 1.0)
    penalties = np.stack(
        (
            0.01 * np.exp(-plain / 0.025),
            0.01 * np.exp(-reflection / 0.025),
            0.20 * scale,
            0.12 * spread,
            0.31 * shape,
        ),
        axis=-1,
    )

    def scores(omit=None):
        costs = penalties.copy()
        if omit is not None:
            costs[:, :, omit] = 0
        return np.exp(-8 * (mean(quality) + 0.1 * dispersion + mean(costs.sum(axis=-1))))

    def ordering(s):
        return sorted(range(len(engines)), key=lambda i: (-s[i], engines[i]))

    full = scores()
    ranking = ordering(full)
    best = ranking[0]
    # Multiple engines can be consistent with the null of no detected failure.
    labels["reliable_engine"] = np.minimum(0.0, full / max(full[best], 1e-100) - 0.95)
    evidence = []
    failure = {}
    for i, e in enumerate(engines):
        rank = sorted(labels, key=lambda k: (-labels[k][i], k))
        failure[e] = rank[0]
        evidence.extend(
            [
                dict(
                    engine_id=e,
                    failure_label=k,
                    evidence_score=float(np.exp(10 * labels[k][i])),
                    label_rank=j + 1,
                    is_predicted_label=int(j == 0),
                )
                for j, k in enumerate(rank)
            ]
        )
    return dict(
        cov=cov,
        miss_low=miss_low,
        miss_high=miss_high,
        ratios=ratios,
        mean_width=width.mean(axis=-1),
        gap=gap,
        balance=balance,
        dispersion=dispersion,
        probes=probes,
        quality=quality,
        scores=full,
        ablation=[scores(i) for i in range(probes.shape[-1])],
        ranking=ranking,
        best=best,
        failure=failure,
        evidence=evidence,
    )
