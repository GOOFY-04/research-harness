"""Audit paired ResearchGym policies on evaluation seeds held out from training and selection."""

import argparse
import hashlib
import json
from itertools import chain
from pathlib import Path
from statistics import fmean, stdev

from .gym_replay import (
    BUDGET, DMC_CONTROL, NATIVE_EXPERIMENTS, SHA256, _mean, compare_checkpoints, select_development_checkpoint,
)

ENDPOINTS = ("last", "selected")
PHASES = ("holdout", "challenge")
POLICIES = tuple(f"{arm}_{point}" for arm in ("control", "candidate") for point in ENDPOINTS)
SIMULATOR = ("environment", "mujoco", "engine_sha256", "model_sha256")


def _valid_hash(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _endpoints(spec, budget):
    last, selected = (spec[label] for label in ENDPOINTS)
    if (
        any(type(row["step"]) is not int or not _valid_hash(row["actor_sha256"]) for row in (last, selected))
        or last["step"] != budget
        or not 0 < selected["step"] <= budget
    ):
        raise ValueError("Expected frozen last and selected actor digests at valid steps")
    return spec


def _check_replay_spans(plan, frozen):
    """Check how many targets of each length a fixed-duration DMC run emits."""
    sampler = plan["sampler"]
    if plan["category"] != "dmc_state" or sampler["mode"] not in ("uniform-nstep", "paired-return-nstep"):
        return
    horizon, gamma = sampler.get("horizon"), sampler.get("gamma")
    if (type(horizon) is not int or horizon < 1 or type(gamma) not in (float, int)
            or not 0 <= gamma <= 1):
        raise ValueError("Invalid registered replay horizon or discount")
    if "control_horizon" in plan and (
        type(frozen.get("horizon")) is not int or frozen["horizon"] != horizon
        or type(frozen.get("gamma")) not in (int, float) or frozen["gamma"] != gamma
    ):
        raise ValueError("Frozen replay horizon or discount differs from registration")
    duration = DMC_CONTROL["episode_limit"]
    episodes, remaining = divmod(plan["budget"], duration)
    if remaining:
        raise ValueError("Expected a whole number of DMC episodes")
    longest = min(horizon, duration)
    expected = {str(i): episodes for i in range(1, longest)}
    expected[str(longest)] = episodes * (duration - longest + 1)
    samples = frozen.get("samples")
    actual = samples.get("span_counts") if isinstance(samples, dict) else None
    if actual != expected or any(type(n) is not int for n in actual.values()):
        raise ValueError("Replay span counts disagree with episode boundaries")


def _check_update_counts(plan, frozen):
    """Audit cumulative learner work separately from the environment budget."""
    schedule = ("warmup_steps", "replay_batch_size", "actor_every")
    paired = plan["sampler"]["mode"] == "paired-return-nstep"
    if paired and (
        plan.get("category") != "dmc_state"
        or type(plan.get("replay_batch_size")) is not int or plan["replay_batch_size"] % 2
        or not isinstance(plan.get("priority_sha256"), str)
        or not SHA256.fullmatch(plan["priority_sha256"])
        or plan["priority_sha256"] != frozen.get("priority_sha256")
    ):
        raise ValueError("Invalid paired replay registration or sampler digest")
    if not any(field in plan for field in schedule):
        return  # Older protocols registered no counters.
    if any(type(plan.get(k)) is not int or plan[k] < int(k != "warmup_steps")
           for k in (*schedule, "updates_per_step")) or plan["warmup_steps"] >= plan["budget"]:
        raise ValueError("Invalid learner schedule")
    batch = plan["replay_batch_size"]

    def check(row, step, *, total=False):
        updates = max(0, step - plan["warmup_steps"]) * plan["updates_per_step"]
        expected = {"critic_updates": updates, "actor_updates": updates // plan["actor_every"]}
        if paired:
            half = updates * (batch // 2)
            expected.update(uniform=half, paired=half)
            if not isinstance(row, dict) or any(
                type(row.get(k)) is not int or row[k] < 0 for k in ("replaced","ties")
            ) or row["replaced"] + row["ties"] > half:
                raise ValueError("Invalid pair selection counters")
            if total:
                expected["batch"] = batch
            else:
                expected["critic_samples"] = updates * batch
        elif total:
            expected.update(batch=batch, uniform=updates * batch)
        else:
            expected["critic_samples"] = updates * batch
        if not isinstance(row, dict) or any(
            type(row.get(k)) is not int or row[k] != v for k, v in expected.items()
        ):
            raise ValueError(f"Learner counters disagree with the schedule at step {step}")

    for row in frozen["rounds"]:
        check(row, row["step"])
    check(frozen.get("samples"), plan["budget"], total=True)
    if paired:
        previous = (0, 0, 0)
        for row in [*frozen["rounds"], frozen["samples"]]:
            kept = row["paired"] - row["replaced"] - row["ties"]
            current = (row["replaced"], row["ties"], kept)
            if any(x < y for x,y in zip(current,previous)):
                raise ValueError("Pair outcome counts cannot decrease")
            previous = current


def candidate_endpoints(plan, plan_sha, seed, frozen):
    """Verify that the recorded candidate selection follows its fixed development cohort."""
    if (
        frozen["plan_sha256"] != plan_sha or type(frozen["seed"]) is not int or frozen["seed"] != seed
        or frozen["environment"] != plan["environment"] or frozen["budget"] != plan["budget"]
        or frozen["mode"] != plan["sampler"]["mode"]
    ):
        raise ValueError(f"Candidate log disagrees with the registered plan for training seed {seed}")
    for field in ("critic_width", "updates_per_step"):
        if field in plan and (type(plan[field]) is not int or plan[field] < 1
                              or type(frozen.get(field)) is not int or frozen[field] != plan[field]):
            raise ValueError(f"Candidate {field} differs from its registration")
    _check_replay_spans(plan, frozen)
    rounds = frozen["rounds"]
    best = select_development_checkpoint(rounds)
    _check_update_counts(plan, frozen)
    if rounds[-1]["step"] != plan["budget"] or best["development_seeds"] != plan["development_seeds"]:
        raise ValueError("Candidate did not complete the budget with its registered development seeds")
    endpoints = _endpoints(frozen["policies"], plan["budget"])
    if any(endpoints["selected"][key] != value for key, value in best.items()):
        raise ValueError("Candidate selection disagrees with development episode returns")
    return endpoints


def _cohort(plan):
    category = plan["category"]
    expected = NATIVE_EXPERIMENTS.get((category, plan["environment"]))
    training = plan["training_seeds"]
    groups = [training, plan["development_seeds"], *(plan[f"{phase}_seeds"] for phase in PHASES)]
    if (
        plan["official"] is not False or plan["budget"] != BUDGET
        or expected != (plan["mujoco"], len(training))
        or any(not group for group in groups)
        or not all(_valid_hash(plan[field]) for field in ("engine_sha256", "model_sha256"))
    ):
        raise ValueError("Expected a complete registered local ResearchGym experiment")
    seeds = tuple(chain.from_iterable(groups))
    if any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Training, development, holdout and challenge seeds must be distinct")
    if set(plan["control"]) != {str(seed) for seed in training}:
        raise ValueError("Control and candidate training seed cohorts disagree")
    return training


def _check_frozen_control(plan, root):
    """Use an earlier candidate as a control without translating its training logs."""
    parent, parent_sha = _read(root / "protocol.json")
    if parent_sha != plan.get("control_plan_sha256"):
        raise ValueError("The frozen control protocol differs from its registration")
    _cohort(parent)
    for field in (*SIMULATOR, "category", "budget", "training_seeds", "development_seeds"):
        if plan[field] != parent[field]:
            raise ValueError(f"Control and candidate disagree on {field}")
    if "control_source_sha256" in plan and plan["control_source_sha256"] != parent.get("source_sha256"):
        raise ValueError("Control training source does not match the parent protocol")
    if "control_horizon" in plan:
        sampler = plan["sampler"]
        expected = {"mode": "uniform-nstep", "horizon": plan["control_horizon"], "gamma": sampler.get("gamma")}
        if (type(plan["control_horizon"]) is not int or plan["control_horizon"] < 1
                or sampler["mode"] not in ("uniform-nstep", "paired-return-nstep") or parent["sampler"] != expected):
            raise ValueError("Control replay horizon or discount differs from registration")
    previous = set(parent["holdout_seeds"] + parent["challenge_seeds"])
    if previous.intersection(plan["holdout_seeds"] + plan["challenge_seeds"]):
        raise ValueError("New evaluation overlaps the frozen control's previous test cohort")
    schedule = None
    for seed in plan["training_seeds"]:
        folder = root / "training" / str(seed)
        frozen, log_sha = _read(folder / "frozen.json")
        policies = candidate_endpoints(parent, parent_sha, seed, frozen)
        rounds = [(row["step"], tuple(row["eval_seeds"])) for row in frozen["rounds"]]
        if schedule is not None and rounds != schedule:
            raise ValueError("Frozen control checkpoint schedules differ across seeds")
        schedule = rounds
        for point in ENDPOINTS:
            spec = plan["control"][str(seed)][point]
            if (log_sha != spec["log_sha256"]
                    or any(spec[key] != policies[point][key] for key in ("step", "actor_sha256"))):
                raise ValueError(f"Unregistered frozen control {point} for seed {seed}")
            digest = hashlib.sha256((folder / f"{point}.pt").read_bytes()).hexdigest()
            if digest != spec["actor_sha256"]:
                raise ValueError(f"Control {point} weight digest changed for seed {seed}")
    return schedule


def _check_control(plan, root):
    if plan.get("control_format") == "frozen-candidate":
        return _check_frozen_control(plan, root)
    if "control_format" in plan:
        raise ValueError("Unknown control log format")
    logs = [[root / point / f"{seed}.json" for seed in plan["training_seeds"]] for point in ENDPOINTS]
    previous = compare_checkpoints(*logs)
    design = previous["baseline"]["design"]
    if any(design["protocol"][key] != plan[key] for key in (*SIMULATOR, "category")):
        raise ValueError("Control logs use a different simulator")
    if set(design["final_seeds"]).intersection(plan["holdout_seeds"] + plan["challenge_seeds"]):
        raise ValueError("New evaluation overlaps the control's previous test cohort")
    for point, paths in zip(ENDPOINTS, logs):
        for seed, path in zip(plan["training_seeds"], paths):
            doc, sha = _read(path)
            spec = plan["control"][str(seed)][point]
            if (
                sha != spec["log_sha256"] or doc["seed"] != seed or doc["actor_sha256"] != spec["actor_sha256"]
                or doc["evaluation_policy_step"] != spec["step"]
            ):
                raise ValueError(f"Control checkpoint differs from the registered {point} policy for seed {seed}")
    return design["checkpoints"]


def _run(folder, plan, plan_sha, seed, control_rounds):
    frozen, frozen_sha = _read(folder / "training" / str(seed) / "frozen.json")
    evaluation, evaluation_sha = _read(folder / "evaluation" / f"{seed}.json")
    candidate = candidate_endpoints(plan, plan_sha, seed, frozen)
    control = _endpoints(plan["control"][str(seed)], plan["budget"])
    if control_rounds is not None:
        rounds = [(row["step"], tuple(row["eval_seeds"])) for row in frozen["rounds"]]
        if rounds != control_rounds:
            raise ValueError("Control and candidate checkpoint schedules differ")
        for point in ENDPOINTS:
            actor = folder / "training" / str(seed) / f"{point}.pt"
            if hashlib.sha256(actor.read_bytes()).hexdigest() != candidate[point]["actor_sha256"]:
                raise ValueError(f"Candidate {point} weight digest changed for seed {seed}")
    if (
        evaluation["official"] is not False or type(evaluation["seed"]) is not int or evaluation["seed"] != seed
        or evaluation["plan_sha256"] != plan_sha or evaluation["candidate_frozen_sha256"] != frozen_sha
        or any(evaluation[field] != plan[field] for field in SIMULATOR)
        or set(evaluation["policies"]) != set(POLICIES)
    ):
        raise ValueError(f"Evaluation disagrees with the plan or frozen candidate for training seed {seed}")

    records, seen, scores = evaluation["policies"], {}, {}
    physical_episodes = physical_steps = 0
    for role in POLICIES:
        family, point = role.split("_")
        expected = (control if family == "control" else candidate)[point]
        row = records[role]
        digest = row["state_dict_sha256"]
        if (
            not _valid_hash(digest) or type(row["step"]) is not int
            or any(row[key] != expected[key] for key in ("step", "actor_sha256"))
        ):
            raise ValueError(f"Evaluation used an unregistered {role} actor")
        peer = seen.setdefault(digest, role)
        reused = peer != role
        if row["replayed_from"] != (peer if reused else None):
            raise ValueError("Invalid duplicate-actor replay provenance")
        if point == "selected" and row["step"] == plan["budget"] and records[f"{family}_last"]["state_dict_sha256"] != digest:
            raise ValueError("Two different selected and last actors claim the same step")

        scores[role] = {}
        limit = DMC_CONTROL["episode_limit"]
        for phase in PHASES:
            batch = row[phase]
            seeds, score = _mean(batch, batch["mean"])
            steps = batch["steps"]
            if (
                seeds != tuple(plan[f"{phase}_seeds"]) or len(steps) != len(seeds)
                or any(type(step) is not int or not 0 < step <= limit for step in steps)
                or (plan["category"] == "dmc_state" and any(step != limit for step in steps))
            ):
                raise ValueError(f"Invalid {phase} episodes for training seed {seed}, {role}")
            if reused:
                if batch != records[peer][phase]:
                    raise ValueError("Duplicate actors have different replayed episodes")
            else:
                physical_episodes += len(seeds)
                physical_steps += sum(steps)
            scores[role][phase] = score
    return {"seed": seed, "scores": scores, "candidate_frozen_sha256": frozen_sha,
            "evaluation_sha256": evaluation_sha, "episodes_executed": physical_episodes,
            "steps_executed": physical_steps}


def check_exclusions(plan, protocols):
    """Verify all registered earlier evaluation cohorts against the new one."""
    fields = ("excluded_plan_sha256", "additional_exclusion_sha256")
    expected = [plan[name] for name in fields if name in plan]
    additional = plan.get("excluded_protocol_sha256", [])
    if not isinstance(additional, list):
        raise ValueError("Expected a list of exclusion digests")
    expected.extend(additional)
    if (not expected or any(not _valid_hash(key) for key in expected)
            or len(expected) != len(set(expected))):
        raise ValueError("Expected distinct registered exclusion digests")
    pending = set(expected)
    used = set(plan["holdout_seeds"] + plan["challenge_seeds"])
    for path in protocols:
        previous, digest = _read(path)
        if digest not in pending:
            raise ValueError("Unknown or repeated exclusion protocol")
        pending.remove(digest)
        _cohort(previous)
        if any(previous[field] != plan[field] for field in (*SIMULATOR, "category")):
            raise ValueError("Exclusion protocol is for another environment")
        if used.intersection(previous["holdout_seeds"] + previous["challenge_seeds"]):
            raise ValueError("New evaluation overlaps an excluded test cohort")
    if pending:
        raise ValueError("Missing exclusion protocol")
    return expected


def audit(folder, *, control_logs=None, excluded_plans=None):
    """Recompute paired seed differences from raw episodes and check frozen policy provenance."""
    plan, plan_sha = _read(folder / "protocol.json")
    seeds = _cohort(plan)
    extra = {}
    if excluded_plans is not None:
        extra["verified_exclusions"] = check_exclusions(plan, excluded_plans)
    checkpoints = _check_control(plan, control_logs) if control_logs is not None else None
    runs = [_run(folder, plan, plan_sha, seed, checkpoints) for seed in seeds]
    comparisons = {}
    for phase in PHASES:
        comparisons[phase] = {}
        for point in ENDPOINTS:
            control = [row["scores"][f"control_{point}"][phase] for row in runs]
            candidate = [row["scores"][f"candidate_{point}"][phase] for row in runs]
            differences = [b - a for a, b in zip(control, candidate)]
            comparisons[phase][point] = {
                "control_mean": fmean(control), "candidate_mean": fmean(candidate),
                "mean_delta": fmean(differences), "sample_std_delta": stdev(differences),
                "deltas": differences,
            }
    return {**extra, "official": False, "environment": plan["environment"], "plan_sha256": plan_sha,
            "training_seeds": seeds, "comparisons": comparisons, "runs": runs,
            "weight_files_verified": control_logs is not None,
            "episodes_executed": sum(row["episodes_executed"] for row in runs),
            "steps_executed": sum(row["steps_executed"] for row in runs)}


def seed_sensitivity(summary):
    """Omit whole training seeds, keeping every paired test cohort intact."""
    seeds = summary["training_seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected at least two distinct training seeds")
    results = {}
    for phase, points in summary["comparisons"].items():
        results[phase] = {}
        for point, comparison in points.items():
            deltas = comparison["deltas"]
            if len(deltas) != len(seeds):
                raise ValueError("Expected one paired difference per training seed")
            omitted = {str(seed): fmean(deltas[:i] + deltas[i + 1:]) for i, seed in enumerate(seeds)}
            results[phase][point] = {
                "wins": sum(v > 0 for v in deltas),
                "ties": sum(v == 0 for v in deltas),
                "losses": sum(v < 0 for v in deltas),
                "mean_delta_without_seed": omitted,
                "minimum": min(omitted.values()),
                "maximum": max(omitted.values()),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the protocol, policy logs and episode results")
    parser.add_argument("--control-logs", type=Path, help="check both methods' weights and original control logs")
    parser.add_argument("--exclude-plan", type=Path, action="append",
                        help="audit every registered earlier protocol file, once each")
    parser.add_argument("--sensitivity", action="store_true", help="recompute paired means omitting each training seed")
    args = parser.parse_args()
    summary = audit(args.folder, control_logs=args.control_logs, excluded_plans=args.exclude_plan)
    if args.sensitivity:
        summary["seed_sensitivity"] = seed_sensitivity(summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
