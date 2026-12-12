"""Run the same candidate and time budgets for four policies, then open the holdouts."""
import argparse
import itertools
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from harness.autoresearch.runner import evaluate_holdout, search
from harness.autoresearch.task import Task
from harness.core.io import atomic_json


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("random", "iterative", "evolution", "adaptive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=["enwik8", "gaussian"], default=["enwik8", "gaussian"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--trials", type=int, default=18)
    parser.add_argument("--seconds", type=int, default=240)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate tasks or search seeds")
    tasks = {key: Task.load(ROOT / "examples/autoresearch" / key / "task.yaml") for key in args.tasks}
    configs = list(itertools.product(tasks, POLICIES, args.seeds))

    def run(config):
        name, strategy, seed = config
        directory = args.out / name / strategy / str(seed)
        state = search(tasks[name], directory, strategy=strategy, seed=seed,
                       trials=args.trials, seconds=args.seconds)
        print(f"{name}/{strategy}/{seed}: {state['stop_reason']}", flush=True)
        return directory, state

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, configs))
    rows = []
    for (name, strategy, seed), (directory, state) in zip(configs, runs):
        task = tasks[name]
        trials = state["trials"]
        row = {"task": name, "policy": strategy, "seed": seed, "attempts": len(trials),
               "public_evaluations": sum(split in t for t in trials for split in ("development", "validation")),
               "accepted": sum(t["accepted"] for t in trials), "stop": state["stop_reason"],
               "search_seconds": round(state["finished_unix"] - state["started_unix"], 3),
               "selected_id": state["incumbent"], "baseline": None, "selected": None, "feasible": False}
        if state["incumbent"]:
            report = evaluate_holdout(task, directory)
            base = report["measurements"][state["baseline"]]
            best = report["measurements"][state["incumbent"]]
            row.update(baseline=base["score"], selected=best["score"],
                       feasible=not (base["errors"] or base["violations"] or best["errors"] or best["violations"]))
        rows.append(row)
    groups = []
    for (name, strategy), group in itertools.groupby(rows, lambda r: (r["task"], r["policy"])):
        group = list(group)
        valid = all(r["feasible"] for r in group)
        groups.append({"task": name, "policy": strategy, "metric": tasks[name].metric,
                       "direction": tasks[name].direction, "valid_runs": sum(r["feasible"] for r in group),
                       "runs": len(group), "baseline_mean": fmean(r["baseline"] for r in group) if valid else None,
                       "selected_mean": fmean(r["selected"] for r in group) if valid else None})
    summary = {"kind": "local_development_experiment", "python": platform.python_version(),
               "proposer": "discrete", "seeds": args.seeds, "candidate_budget": args.trials,
               "search_seconds_limit": args.seconds, "task_hashes": {k: t.identity for k, t in tasks.items()},
               "groups": groups, "runs": rows}
    atomic_json(args.out / "comparison.json", summary)
    print(args.out.resolve() / "comparison.json")
    return int(any(not row["feasible"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
