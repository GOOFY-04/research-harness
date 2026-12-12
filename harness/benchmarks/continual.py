"""Audit and pair ResearchGym continual-learning logs from the native grader."""
import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path, PureWindowsPath

from harness.core.io import safe_path

# The grader also accepts appended runs. For development comparisons require
# exactly one seed and a complete, unrounded learning curve per file.
SPLITS = {"cifar100": ("CIFAR100", (10,)), "cub200": ("CUB200", (10,)),
          "imagenet_a": ("ImageNet-A", (10,)), "imagenet_r": ("ImageNet-R", (5, 10, 20))}
TOTAL = re.compile(r"CNN:\s*\{[^}]*?'total':\s*(?:np\.float64\()?(\d+(?:\.\d+)?)\)?(?=\s*[,}])")
AVERAGE = re.compile(r"Average Accuracy \(CNN\):\s*(\d+(?:\.\d+)?)\s*$")


def _curve(folder, log, stages):
    # Grader paths may be absolute or refer to a different OS. Only read
    # adjacent .log files. No imports, eval or traversal of recorded paths.
    name = PureWindowsPath(log).name
    path = safe_path(folder, name)
    if path != folder.resolve() / name or path.suffix != ".log" or not path.is_file():
        raise ValueError("Expected an adjacent regular .log file")
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    seeds = re.findall(r"\bseed\s*(?:[:=]\s*|\[)(\d+)", text)
    tasks = re.findall(r"\bnb_tasks\s*[:=]\s*(\d+)", text)
    if len(seeds) != 1 or tasks != [str(stages)]:
        raise ValueError("Require one seed and matching task count per log")
    values = []
    pending = False
    for line in text.splitlines():
        if "Average Accuracy (CNN):" in line:
            m = AVERAGE.search(line)
            if not pending or not m or abs(float(m[1]) - statistics.fmean(values)) > 1e-7:
                raise ValueError("Inconsistent running average")
            pending = False
        elif "CNN:" in line:
            m = TOTAL.search(line)
            if pending or not m or not 0 <= float(m[1]) <= 100:
                raise ValueError("Invalid stage accuracy")
            values.append(float(m[1]))
            pending = True
    if pending or len(values) != stages:
        raise ValueError("Incomplete stage history")
    return int(seeds[0]), {"sha256": hashlib.sha256(raw).hexdigest(),
                           "acc": values[-1], "aaa": statistics.fmean(values), "curve": values}


def audit(summary, *, used_logs=None):
    """Recover each seed's measurements and check them against grade.py."""
    result = {}
    used_logs = set() if used_logs is None else used_logs
    for table in json.loads(summary.read_text(encoding="utf-8"))["tables"]:
        name = table["table"]
        if name not in SPLITS:
            raise ValueError("Unknown continual-learning table")
        dataset, splits = SPLITS[name]
        if sorted(row["num_tasks"] for row in table["datasets"]) != list(splits):
            raise ValueError("Incomplete or duplicate task splits")
        for row in table["datasets"]:
            key = dataset, row["num_tasks"]
            if row["dataset"] != dataset or key in result:
                raise ValueError("Inconsistent or duplicate dataset")
            runs = {}
            for log in row["log_paths"]:
                path = (summary.parent / PureWindowsPath(log).name).resolve()
                if path in used_logs:
                    raise ValueError("Duplicate log in continual-learning reports")
                used_logs.add(path)
                seed, measurements = _curve(summary.parent, log, key[1])
                if seed in runs:
                    raise ValueError("Duplicate seed")
                runs[seed] = measurements
            if (not runs or any(type(seed) is not int for seed in row["seeds"])
                    or sorted(runs) != row["seeds"] or len(runs) != row["num_runs"]):
                raise ValueError("Incomplete seed set")
            for field in ("acc", "aaa"):
                values = [r[field] for r in runs.values()]
                se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0
                for tag, value in (("mean", statistics.fmean(values)), ("se", se)):
                    recorded = (row["metrics"] or {}).get(f"{field}_{tag}")
                    if type(recorded) not in (float, int) or not math.isclose(value, recorded, abs_tol=1e-7):
                        raise ValueError("Summary does not match per-stage measurements")
            result[key] = runs
    if not result:
        raise ValueError("Empty continual-learning summary")
    return result


def _paired(a, b):
    if a.keys() != b.keys() or any(a[k].keys() != b[k].keys() for k in a):
        raise ValueError("Dataset, task split or seed mismatch")
    pairs = []
    for key in sorted(a):
        for seed in sorted(a[key]):
            x, y = a[key][seed], b[key][seed]
            pairs.append({"dataset": key[0], "num_tasks": key[1], "seed": seed,
                          "baseline_sha256": x["sha256"], "candidate_sha256": y["sha256"],
                          "acc_delta": y["acc"] - x["acc"], "aaa_delta": y["aaa"] - x["aaa"],
                          "stage_deltas": [v - u for u, v in zip(x["curve"], y["curve"])]})
    changes = [p[k] for p in pairs for k in ("acc_delta", "aaa_delta")]
    return {"official": False, "units": "percentage_points", "pairs": pairs,
            "improved_endpoints_without_regression": min(changes) >= 0 and max(changes) > 0,
            "regressed_stages": sum(d < 0 for p in pairs for d in p["stage_deltas"])}


def compare(baseline, candidate):
    return _paired(audit(baseline), audit(candidate))


def _collect(reports):
    runs, used = {}, set()
    for summary in reports:
        records = audit(summary, used_logs=used)
        if runs.keys() & records.keys():
            raise ValueError("Duplicate continual-learning split")
        runs.update(records)
    expected = {(name, n) for name, splits in SPLITS.values() for n in splits}
    if runs.keys() != expected or any(set(row) != {1992, 1993, 1994} for row in runs.values()):
        raise ValueError("Expected six splits and seeds 1992, 1993, 1994 on each split")
    return runs


def compare_suite(baselines, candidates):
    """Audit the entire task before comparing two fixed sets of reports."""
    a, b = _collect(baselines), _collect(candidates)
    result = _paired(a, b)
    splits = []
    for dataset, count in sorted(a):
        key = dataset, count
        row = {"dataset": dataset, "num_tasks": count}
        for metric in ("acc", "aaa"):
            before = statistics.fmean(r[metric] for r in a[key].values())
            after = statistics.fmean(r[metric] for r in b[key].values())
            row[metric] = {"baseline": before, "candidate": after, "delta": after - before}
        splits.append(row)
    result["splits"] = splits
    result["regressed_pairs"] = sum(min(p["acc_delta"], p["aaa_delta"]) < 0 for p in result["pairs"])
    # The three ImageNet-R schedules share observations. Do not count
    # overlapping prefixes as independent trials or as three datasets.
    result["dataset_macro_delta"] = {
        metric: statistics.fmean(
            statistics.fmean(s[metric]["delta"] for s in splits if s["dataset"] == dataset)
            for dataset, _ in SPLITS.values()
        ) for metric in ("acc", "aaa")
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--suite", action="store_true", help="Require all six splits and three seeds")
    parser.add_argument("--also", nargs=2, action="append", type=Path, default=[],
                        metavar=("BASELINE", "CANDIDATE"), help="Extra reports for --suite")
    args = parser.parse_args()
    if args.suite:
        result = compare_suite(*zip((args.baseline, args.candidate), *args.also))
    elif args.also:
        parser.error("--also needs --suite")
    else:
        result = compare(args.baseline, args.candidate)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
