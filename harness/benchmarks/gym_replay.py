"""Audit ResearchGym state-based MuJoCo development logs and replay comparisons."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, stdev


BUDGET = 100_000
NUM_SEEDS = 3
NATIVE_ENVIRONMENTS = ("Hopper-v2", "Walker2d-v2", "HalfCheetah-v2")
NATIVE_EXPERIMENTS = {("gym", name): (210, NUM_SEEDS) for name in NATIVE_ENVIRONMENTS}
NATIVE_EXPERIMENTS[("dmc_state", "cheetah-run-v0")] = (221, 5)
DMC_CONTROL = {"action_repeat": 1, "control_timestep": .01, "episode_limit": 1000}
PROTOCOL = (
    "environment", "category", "scope", "budget", "mujoco", "torch", "numpy", "training_device",
    "critic_width", "updates_per_step", "model_sha256", "engine_sha256", "simulator_c_sha256", "sources",
)
SHA256 = re.compile(r"[0-9a-f]{64}")


def _mean(episode, recorded):
    seeds, returns = episode["eval_seeds"], episode["returns"]
    if (
        not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or len(seeds) != len(returns)
        or any(type(value) not in (float, int) or not math.isfinite(value) for value in returns)
    ):
        raise ValueError("Invalid evaluation episodes")
    value = fmean(returns)
    if type(recorded) not in (float, int) or not math.isclose(value, recorded, rel_tol=0., abs_tol=1e-7):
        raise ValueError("Recorded return disagrees with individual episodes")
    return tuple(seeds), value


def select_development_checkpoint(rounds):
    """Select the highest mean on a fixed development seed cohort."""
    if not rounds:
        raise ValueError("Expected at least one development checkpoint")
    previous_step = 0
    development_seeds = None
    best = None
    for stage in rounds:
        step = stage["step"]
        if type(step) is not int or step <= previous_step:
            raise ValueError("Development checkpoints must have increasing positive steps")
        seeds, mean = _mean(stage, stage["mean"])
        if development_seeds is not None and seeds != development_seeds:
            raise ValueError("Development seed cohort changed between checkpoints")
        if best is None or mean > best["development_mean"]:
            best = {"step": step, "development_mean": mean, "development_seeds": list(seeds)}
        development_seeds = seeds
        previous_step = step
    return best


def _read_log(path):
    raw = path.read_bytes()
    log = json.loads(raw)
    expected = NATIVE_EXPERIMENTS.get((log["category"], log["environment"]))
    if (
        expected is None or log["scope"] != "native-physics-public-local" or log["mujoco"] != expected[0]
        or log["budget"] != BUDGET or type(log["seed"]) is not int or log["seed"] < 0
    ):
        raise ValueError("Expected a full local run under a supported native MuJoCo experiment protocol")
    protocol = {field: log[field] for field in PROTOCOL}
    if protocol["category"] == "dmc_state":
        controls = {k: log.get(k) for k in DMC_CONTROL}
        if any(type(controls[k]) is not type(v) or controls[k] != v for k, v in DMC_CONTROL.items()):
            raise ValueError("Cheetah-Run requires one action per 0.01-second step and a 1,000-step episode")
        protocol.update(controls)
    digests = [protocol[field] for field in ("model_sha256", "engine_sha256", "simulator_c_sha256")]
    sources = protocol["sources"]
    if not isinstance(sources, dict) or not sources or any(
        not isinstance(value, str) or not SHA256.fullmatch(value) for value in [*digests, *sources.values()]
    ):
        raise ValueError("Missing simulator or training source hashes")

    checkpoints = []
    previous = 0
    for stage in log["rounds"]:
        step = stage["step"]
        if type(step) is not int or not previous < step <= BUDGET:
            raise ValueError("Invalid checkpoint step or order")
        seeds, _ = _mean(stage, stage["mean"])
        checkpoints.append((step, seeds))
        previous = step
    if previous != BUDGET:
        raise ValueError("Missing final full-budget checkpoint")

    final_seeds, average = _mean(log["completion"], log["metrics"]["average_return"])
    if log["seed"] in final_seeds or any(set(final_seeds).intersection(seeds) for _, seeds in checkpoints):
        raise ValueError("Final evaluation seeds must be independent of training and checkpoints")
    design = {"protocol": protocol, "checkpoints": checkpoints, "final_seeds": final_seeds}
    run = {"seed": log["seed"], "average_return": average, "log_sha256": hashlib.sha256(raw).hexdigest()}
    return log["mode"], design, run


def audit(logs):
    """Recalculate full-budget scores across the environment's training seeds."""
    records = [_read_log(path) for path in logs]
    if not records:
        raise ValueError("Expected complete native MuJoCo seed logs")
    mode, design, _ = records[0]
    protocol = design["protocol"]
    _, count = NATIVE_EXPERIMENTS[(protocol["category"], protocol["environment"])]
    if len(records) != count or len({row["seed"] for _, _, row in records}) != count:
        raise ValueError(f"Expected one complete run for each of {count} distinct training seeds")
    if any(other != mode or spec != design for other, spec, _ in records):
        raise ValueError("Inconsistent replay mode, evaluation seeds or experiment protocol")
    runs = sorted((row for _, _, row in records), key=lambda row: row["seed"])
    final_seeds = set(design["final_seeds"])
    if final_seeds.intersection(row["seed"] for row in runs):
        raise ValueError("Final evaluation reuses a training seed")
    scores = [run["average_return"] for run in runs]
    return {
        "mode": mode, "official": False, "design": design, "runs": runs,
        "mean": fmean(scores), "sample_std": stdev(scores),
    }


def compare(baseline, candidate, *, compare_widths=False):
    """Pair complete runs that change only the replay mode or critic width."""
    old, new = audit(baseline), audit(candidate)
    if compare_widths:
        old_design, new_design = old["design"], new["design"]
        baseline_width = old_design["protocol"]["critic_width"]
        candidate_width = new_design["protocol"]["critic_width"]
        aligned = {**new_design, "protocol": dict(new_design["protocol"], critic_width=baseline_width)}
        if (
            old["mode"] != new["mode"] or old_design != aligned or baseline_width == candidate_width
            or any(type(width) is not int or width <= 0 for width in (baseline_width, candidate_width))
        ):
            raise ValueError("Expected the same replay mode and a change only in critic width")
    elif old["mode"] == new["mode"] or old["design"] != new["design"]:
        raise ValueError("Expected different replay modes under the same experimental design")
    pairs = []
    for a, b in zip(old["runs"], new["runs"]):
        if a["seed"] != b["seed"]:
            raise ValueError("Training seeds do not pair")
        pairs.append({
            "seed": a["seed"], "baseline": a["average_return"], "candidate": b["average_return"],
            "delta": b["average_return"] - a["average_return"],
        })
    result = {
        "baseline": old, "candidate": new, "pairs": pairs,
        "mean_delta": fmean(row["delta"] for row in pairs),
    }
    if compare_widths:
        result["critic_widths"] = {"baseline": baseline_width, "candidate": candidate_width}
    return result


def compare_checkpoints(baseline, candidate):
    """Pair final and selected checkpoints from a shared trajectory per seed."""
    baseline, candidate = list(baseline), list(candidate)
    result = compare(baseline, candidate)

    def read_runs(paths):
        docs = {}
        for path in paths:
            raw = path.read_bytes()
            docs[hashlib.sha256(raw).hexdigest()] = (json.loads(raw), path)
        return docs

    originals, selected = read_runs(baseline), read_runs(candidate)
    for old_run, new_run, row in zip(result["baseline"]["runs"], result["candidate"]["runs"], result["pairs"]):
        original = originals.get(old_run["log_sha256"])
        chosen_run = selected.get(new_run["log_sha256"])
        if original is None or chosen_run is None:
            raise ValueError("Checkpoint log changed during comparison")
        old, old_path = original
        new, new_path = chosen_run
        if old.get("evaluation_policy_step") != BUDGET or old["rounds"] != new["rounds"]:
            raise ValueError("Expected a shared training trajectory and the final policy as baseline")
        proof = new.get("selection", {})
        if not isinstance(proof, dict):
            raise ValueError("Invalid checkpoint selection record")
        selection = select_development_checkpoint(new["rounds"])
        measures = ("step", "eval_seeds", "returns")
        recorded = proof.get("development_rounds", [])
        if not isinstance(recorded, list) or len(recorded) != len(new["rounds"]) or any(
            not isinstance(c, dict) or any(c.get(key) != expected[key] for key in measures)
            for c, expected in zip(recorded, new["rounds"])
        ):
            raise ValueError("Selection record disagrees with the development episodes")
        chosen = selection["step"]
        digest = proof.get("checkpoint_sha256")
        reported_mean = proof.get("development_mean")
        if (type(digest) is not str or not SHA256.fullmatch(digest) or digest != new.get("actor_sha256")
                or proof.get("seed") != row["seed"] or proof.get("training_budget") != BUDGET
                or chosen != new.get("evaluation_policy_step") or chosen != proof.get("step")
                or proof.get("development_seeds") != selection["development_seeds"]
                or type(reported_mean) not in (float, int)
                or not math.isclose(reported_mean, selection["development_mean"], rel_tol=0, abs_tol=1e-7)):
            raise ValueError("Selected policy does not match the best development checkpoint")
        for log, path in ((old, old_path), (new, new_path)):
            actor = path.with_suffix(".pt")
            if not actor.is_file() or hashlib.sha256(actor.read_bytes()).hexdigest() != log.get("actor_sha256"):
                raise ValueError(f"Missing checkpoint or incorrect weight digest for seed {row['seed']}")
        row["selected_step"] = chosen
        row["selected_development_mean"] = selection["development_mean"]
    result["comparison"] = "last_vs_development_selected"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Complete seed-log directory or a single checkpoint log")
    parser.add_argument("candidate", type=Path, nargs="?", help="Directory for a paired candidate")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-widths", action="store_true", help="Vary only the critic width")
    mode.add_argument("--compare-checkpoints", action="store_true",
                      help="Pair a final policy and a development-selected policy from the same run")
    mode.add_argument("--select-checkpoint", action="store_true",
                      help="Select a checkpoint from development episodes in one JSON log")
    args = parser.parse_args()
    if args.select_checkpoint:
        if args.candidate is not None or not args.baseline.is_file():
            parser.error("--select-checkpoint needs one development log")
        log = json.loads(args.baseline.read_bytes())
        result = select_development_checkpoint(log["rounds"])
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if (args.compare_widths or args.compare_checkpoints) and args.candidate is None:
        parser.error("Paired comparison requires a candidate directory")
    baseline = sorted(args.baseline.glob("*.json"))
    if args.candidate is None:
        result = audit(baseline)
    elif args.compare_checkpoints:
        result = compare_checkpoints(baseline, sorted(args.candidate.glob("*.json")))
    else:
        result = compare(baseline, sorted(args.candidate.glob("*.json")), compare_widths=args.compare_widths)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
