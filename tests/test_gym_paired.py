import hashlib
import json

import pytest

from harness.benchmarks import gym_paired


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _paired_runs(folder):
    training_seeds = [11, 13, 17, 19, 23]
    development_seeds = [28, 29]
    holdout_seeds = [31, 37]
    challenge_seeds = [41]
    control = {"last": {"step": 100_000, "actor_sha256": "1" * 64},
               "selected": {"step": 50_000, "actor_sha256": "2" * 64}}
    simulator = {"environment": "cheetah-run-v0", "mujoco": 221,
                 "model_sha256": "3" * 64, "engine_sha256": "4" * 64}
    plan = {"official": False, "category": "dmc_state", "budget": 100_000, "sampler": {"mode": "recent"},
            "training_seeds": training_seeds, "development_seeds": development_seeds,
            "holdout_seeds": holdout_seeds, "challenge_seeds": challenge_seeds,
            "control": {str(seed): control for seed in training_seeds}, **simulator}
    plan_sha = _write(folder / "protocol.json", plan)

    candidate_last = {"step": 100_000, "actor_sha256": "5" * 64}
    candidate_selected = {**candidate_last, "actor_sha256": "6" * 64,
                          "development_mean": 2, "development_seeds": development_seeds}
    for seed in training_seeds:
        frozen_sha = _write(folder / "training" / str(seed) / "frozen.json", {
            "seed": seed, "plan_sha256": plan_sha, "mode": "recent", "environment": plan["environment"],
            "budget": plan["budget"], "policies": {"last": candidate_last, "selected": candidate_selected},
            "rounds": [{"step": step, "eval_seeds": development_seeds, "returns": [value, value], "mean": value}
                       for step, value in ((50_000, 1), (100_000, 2))],
        })
        specs = [control["last"], control["selected"], candidate_last, candidate_selected]
        policies = {}
        for label, spec, char, value in zip(gym_paired.POLICIES, specs, "abcc", (2, 3, 4, 4)):
            policies[label] = {"step": spec["step"], "actor_sha256": spec["actor_sha256"], "state_dict_sha256": char * 64,
                               "replayed_from": "candidate_last" if label == "candidate_selected" else None}
            for phase, seeds in (("holdout", holdout_seeds), ("challenge", challenge_seeds)):
                policies[label][phase] = {"eval_seeds": seeds, "returns": [value] * len(seeds),
                                          "steps": [1000] * len(seeds), "mean": value}
        _write(folder / "evaluation" / f"{seed}.json", {
            "official": False, "plan_sha256": plan_sha, "candidate_frozen_sha256": frozen_sha,
            "seed": seed, "policies": policies, **simulator,
        })


def test_paired_heldout_audit_counts_only_distinct_actors(tmp_path):
    _paired_runs(tmp_path)
    report = gym_paired.audit(tmp_path)
    assert report["comparisons"]["holdout"]["last"]["mean_delta"] == 2
    assert report["comparisons"]["challenge"]["selected"]["mean_delta"] == 1
    assert report["episodes_executed"] == 45
    assert report["steps_executed"] == 45_000


def test_sensitivity_omits_entire_seed_pairs_and_keeps_zeros(tmp_path):
    _paired_runs(tmp_path)
    summary = gym_paired.audit(tmp_path)
    summary["comparisons"]["holdout"]["selected"]["deltas"] = [20, -3, -2, 0, 1]
    results = gym_paired.seed_sensitivity(summary)
    assert results["holdout"]["selected"] == {
        "wins": 2, "losses": 2, "ties": 1, "minimum": -1, "maximum": 4.75,
        "mean_delta_without_seed": {"11": -1, "13": 4.75, "17": 4.5, "19": 4, "23": 3.75},
    }
    assert results["challenge"]["selected"]["minimum"] == 1
    summary["comparisons"]["holdout"]["selected"]["deltas"].pop()
    with pytest.raises(ValueError, match="one paired"):
        gym_paired.seed_sensitivity(summary)


def test_three_step_dmc_spans_include_every_short_tail():
    sampler = {"mode": "uniform-nstep", "gamma": .99, "horizon": 3}
    plan = {"category": "dmc_state", "budget": 100_000, "sampler": sampler}
    counts = {"1": 100, "2": 100, "3": 99_800}
    gym_paired._check_replay_spans(plan, {"samples": {"span_counts": counts}})
    for actual in ({"3": 100_000}, {"1": 50, "2": 150, "3": 99_800}, dict(counts, **{"1": 100.0}), None):
        with pytest.raises(ValueError, match="span counts"):
            gym_paired._check_replay_spans(plan, {"samples": {"span_counts": actual}})
    for key, value in (("gamma", float("nan")), ("horizon", True), ("horizon", 0)):
        with pytest.raises(ValueError, match="horizon or discount"):
            gym_paired._check_replay_spans({**plan, "sampler": {**sampler, key: value}}, {})


@pytest.mark.parametrize("field, value, reason", [
    ("actor_sha256", "0" * 64, "unregistered"),
    ("replayed_from", "control_last", "provenance"),
    ("holdout", {"eval_seeds": [37, 31], "returns": [4, 4], "steps": [1000, 1000], "mean": 4}, "Invalid holdout"),
])
def test_paired_heldout_audit_checks_each_replayed_policy(tmp_path, field, value, reason):
    _paired_runs(tmp_path)
    path = tmp_path / "evaluation" / "13.json"
    report = json.loads(path.read_bytes())
    report["policies"]["candidate_selected"][field] = value
    _write(path, report)
    with pytest.raises(ValueError, match=reason):
        gym_paired.audit(tmp_path)
