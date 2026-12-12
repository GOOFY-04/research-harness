"""Audit matched ResearchGym CPD curves and export rows for grading/grade.py."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

from harness.benchmarks.cpd import SUBSTITUTIONS

# Real-world table only. Tuple entries give timesteps, features, output classes.
SHAPES = {"pam": (600, 17, 8), "boiler": (36, 20, 2), "epilepsy": (178, 1, 2),
          "wafer": (152, 1, 2), "freezer": (301, 1, 2)}
MATCH = ("model_sha256", "train_sha256", "test_sha256", "scorer_sha256",
         "n_test", "accuracy", "epochs", "seed")
HASHES = ("ranking_sha256", "model_sha256", "train_sha256", "test_sha256",
          "scorer_sha256", "explainer_sha256")


def _validate(row):
    name, fold = row["dataset"], row["fold"]
    if name not in SHAPES or type(fold) is not int or fold not in range(5):
        raise ValueError("Invalid dataset or fold")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", row["method"]):
        raise ValueError("Expected a lowercase method name")
    if (row["fraction"] != .1 or row["epochs"] != 100 or type(row["seed"]) is not int
            or type(row["n_test"]) is not int or row["n_test"] < 1
            or type(row["accuracy"]) not in (float, int) or not 0 <= row["accuracy"] <= 1):
        raise ValueError("Invalid CPD protocol or clean accuracy")
    for field in HASHES:
        if not re.fullmatch(r"[0-9a-f]{64}", row[field]):
            raise ValueError(f"Invalid digest for {field}")
    t, f, c = SHAPES[name]
    curves = row["curves"]
    if not isinstance(curves, dict) or set(curves) != set(SUBSTITUTIONS):
        raise ValueError("Both substitutions must be measured on one ranking")
    for curve in curves.values():
        # The L1 distance of two probability vectors is at most two.
        if (not isinstance(curve, list) or len(curve) != t * f // 10
                or any(type(x) not in (float, int) or not 0 <= x <= 2 / c + 1e-6 for x in curve)):
            raise ValueError("Invalid CPD increments or number of masking steps")


def _stats(values):
    return {"mean": statistics.fmean(values), "se": statistics.stdev(values) / math.sqrt(len(values))}


def _index(rows, baseline, candidate, datasets):
    methods = (baseline, candidate)
    if not datasets or len(set(datasets)) != len(datasets) or not set(datasets) <= SHAPES.keys():
        raise ValueError("Expected distinct real-world datasets")
    if baseline == candidate:
        raise ValueError("Select different methods")
    records = {}
    versions = {}
    for row in rows:
        if row["method"] not in methods or row["dataset"] not in datasets:
            continue
        _validate(row)
        key = row["dataset"], row["fold"], row["method"]
        if key in records:
            raise ValueError(f"Duplicate fold {key}")
        records[key] = row
        version = row["explainer_sha256"], row["scorer_sha256"], row["seed"]
        if versions.setdefault(row["method"], version) != version:
            raise ValueError("Mixed code versions or seeds within a method")
    for name in datasets:
        seen = set()
        for fold in range(5):
            if any((name, fold, m) not in records for m in methods):
                raise ValueError(f"Missing paired fold {name} {fold}")
            a, b = (records[name, fold, m] for m in methods)
            if any(a[k] != b[k] for k in MATCH):
                raise ValueError(f"Classifier, split or protocol mismatch in {name} {fold}")
            # Wafer and Freezer reuse the same official test set, but the
            # training subset is different on each of the five folds.
            if a["train_sha256"] in seen:
                raise ValueError(f"Repeated training split in {name}")
            seen.add(a["train_sha256"])
    return records


def compare(rows, baseline, candidate, *, datasets=tuple(SHAPES)):
    """Require five pairs per requested dataset. No overall claim for subsets."""
    records = _index(rows, baseline, candidate, datasets)
    columns = []
    quality = {}
    for name in datasets:
        quality[name] = _stats([records[name, f, baseline]["accuracy"] for f in range(5)])
        for sub in SUBSTITUTIONS:
            def values(method):
                return [math.fsum(records[name, f, method]["curves"][sub]) for f in range(5)]

            a, b = values(baseline), values(candidate)
            diffs = [v - u for u, v in zip(a, b)]
            columns.append({"dataset": name, "substitution": sub,
                            "baseline": _stats(a), "candidate": _stats(b),
                            "paired_delta": _stats(diffs), "fold_deltas": diffs})
    worst = min(columns, key=lambda col: col["paired_delta"]["mean"])
    complete = set(datasets) == SHAPES.keys()
    return {"scope": "researchgym-local-real-cpd", "complete_real_table": complete,
            "baseline": baseline, "candidate": candidate,
            "seed": next(iter(records.values()))["seed"], "clean_accuracy": quality,
            "columns": columns, "regressed_folds": sum(d < 0 for col in columns for d in col["fold_deltas"]),
            "worst_column": [worst["dataset"], worst["substitution"]],
            "improved_every_column": (worst["paired_delta"]["mean"] > 0 if complete else None)}


def _export(records, folder):
    # The native grader recursively scans filenames for a dataset token and
    # pools rows. Keep exports isolated to avoid counting stale or duplicate runs.
    folder.mkdir(parents=True, exist_ok=False)
    methods = sorted({key[2] for key in records})
    for (name, fold, method), row in sorted(records.items()):
        # Dataset names inside method labels can confuse the grader's path filter.
        with (folder / f"{name}_{fold}_{methods.index(method)}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            for sub in SUBSTITUTIONS:
                curve = row["curves"][sub]
                cpd = math.fsum(curve)
                # Trapezoidal integral of the cumulative curve on [0, 1].
                area = (math.fsum((len(curve) - i) * x for i, x in enumerate(curve))
                        - .5 * (curve[0] + cpd)) / (len(curve) - 1)
                writer.writerow([row["seed"], fold, sub, row["fraction"], method,
                                 "", "", "", math.fsum(curve[:50]), cpd, area])


def read_curves(folder):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]


def revision_context(suite, instruction, folder, baseline, candidate):
    """Feed back paired measurements only, never filenames, label vectors or raw logs."""
    if suite != "researchgym" or not all(k in instruction for k in ("PAM Avg.", "Freezer Zero", "CPD")):
        raise ValueError("Attribution feedback requires the ResearchGym time-series task")
    result = compare(read_curves(Path(folder)), baseline, candidate)
    lines = [f"Local development CPD, {baseline} vs {candidate}, higher is better.",
             "Five paired folds per column. Fixed classifier and shared ranking for both substitutions.",
             "Treat these as development results. Preserve the data split and metric. "
             "Test a hypothesis about the weakest column and check for regressions."]
    for col in sorted(result["columns"], key=lambda c: c["paired_delta"]["mean"]):
        lines.append(f"{col['dataset']} {col['substitution']}: "
                     f"{col['baseline']['mean']:.6f} -> {col['candidate']['mean']:.6f}, "
                     f"mean paired difference {col['paired_delta']['mean']:+.6f}, "
                     f"SE {col['paired_delta']['se']:.6f}, "
                     f"{sum(d < 0 for d in col['fold_deltas'])}/5 folds worse")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curves", type=Path)
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--dataset", action="append", choices=tuple(SHAPES))
    p.add_argument("--export", type=Path, help="Create a new native CSV directory")
    args = p.parse_args()
    datasets = args.dataset or tuple(SHAPES)
    rows = read_curves(args.curves)
    result = compare(rows, args.baseline, args.candidate, datasets=datasets)
    if args.export:
        _export(_index(rows, args.baseline, args.candidate, datasets), args.export)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
