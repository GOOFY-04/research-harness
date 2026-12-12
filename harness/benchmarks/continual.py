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


def audit(summary):
    """Recover each seed's measurements and check them against grade.py."""
    result = {}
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
                seed, measurements = _curve(summary.parent, log, key[1])
                if seed in runs:
                    raise ValueError("Duplicate seed")
                runs[seed] = measurements
            if not runs or sorted(runs) != row["seeds"] or len(runs) != row["num_runs"]:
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


def compare(baseline, candidate):
    a, b = audit(baseline), audit(candidate)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
