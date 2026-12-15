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


def _previous_candidate(folder):
    _paired_runs(folder)
    file = folder / "protocol.json"
    plan = json.loads(file.read_bytes())
    child = {**plan, "holdout_seeds": [53, 59], "challenge_seeds": [61],
             "control_format": "frozen-candidate",
             "control_plan_sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "control": {}}
    for seed in plan["training_seeds"]:
        directory = folder / "training" / str(seed)
        frozen = json.loads((directory / "frozen.json").read_bytes())
        for point, entry in frozen["policies"].items():
            actor = f"actor-{seed}".encode()
            (directory / f"{point}.pt").write_bytes(actor)
            entry["actor_sha256"] = hashlib.sha256(actor).hexdigest()
        digest = _write(directory / "frozen.json", frozen)
        child["control"][str(seed)] = {
            point: {**row, "log_sha256": digest} for point, row in frozen["policies"].items()
        }
    return child


def test_prior_candidate_as_control_verifies_both_weight_files_and_logs(tmp_path):
    child = _previous_candidate(tmp_path)
    assert gym_paired._check_control(child, tmp_path) == [(50_000, (28, 29)), (100_000, (28, 29))]
    child["control"]["17"]["selected"]["log_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Unregistered frozen control"):
        gym_paired._check_control(child, tmp_path)
    (tmp_path / "training/11/last.pt").write_bytes(b"substitute")
    with pytest.raises(ValueError, match="weight digest"):
        gym_paired._check_control(child, tmp_path)


@pytest.mark.parametrize("field, value, reason", [
    ("holdout_seeds", [41], "overlaps"), ("challenge_seeds", [31], "overlaps"),
    ("control_plan_sha256", "0" * 64, "protocol"), ("development_seeds", [29, 28], "development"),
    ("model_sha256", "5" * 64, "model_sha256"), ("control_format", "unknown", "format"),
])
def test_prior_candidate_rejects_drift_and_leakage(tmp_path, field, value, reason):
    child = _previous_candidate(tmp_path)
    with pytest.raises(ValueError, match=reason):
        gym_paired._check_control({**child, field: value}, tmp_path)


def test_registered_learner_settings_must_match_each_seed(tmp_path):
    _paired_runs(tmp_path)
    plan = json.loads((tmp_path / "protocol.json").read_bytes())
    log = json.loads((tmp_path / "training/11/frozen.json").read_bytes())
    for field, expected, changed in (("critic_width", 1024, 512), ("updates_per_step", 1, True)):
        plan[field] = log[field] = expected
        gym_paired.candidate_endpoints(plan, log["plan_sha256"], 11, log)
        with pytest.raises(ValueError, match=field):
            gym_paired.candidate_endpoints(plan, log["plan_sha256"], 11, {**log, field: changed})


def _learner_run(tmp_path):
    _paired_runs(tmp_path)
    plan = json.loads((tmp_path / "protocol.json").read_bytes())
    log = json.loads((tmp_path / "training/11/frozen.json").read_bytes())
    plan.update(warmup_steps=2000, updates_per_step=2, actor_every=3, replay_batch_size=256)
    log.update(updates_per_step=2, samples=dict(critic_updates=196000, actor_updates=65333,
                                               uniform=50176000, batch=256))
    for row in log["rounds"]:
        updates = 2 * max(0, row["step"] - 2000)
        row.update(critic_updates=updates, actor_updates=updates // 3, critic_samples=updates * 256)
    gym_paired.candidate_endpoints(plan, log["plan_sha256"], 11, log)
    return plan, log


@pytest.mark.parametrize("field", ["critic_updates", "actor_updates", "critic_samples", "batch", "uniform"])
def test_registered_updates_at_each_checkpoint_and_total(tmp_path, field):
    plan, log = _learner_run(tmp_path)
    target = log["samples"] if field in ("batch", "uniform") else log["rounds"][0]
    target[field] += 1
    with pytest.raises(ValueError, match="counters"):
        gym_paired.candidate_endpoints(plan, log["plan_sha256"], 11, log)


@pytest.mark.parametrize("field, value", [("warmup_steps", -1), ("warmup_steps", 100000),
                                          ("actor_every", False), ("replay_batch_size", 0)])
def test_update_schedule_must_be_complete_and_valid(tmp_path, field, value):
    plan, log = _learner_run(tmp_path)
    for invalid in ({**plan, field: value}, {k: v for k, v in plan.items() if k != field}):
        with pytest.raises(ValueError, match="schedule"):
            gym_paired.candidate_endpoints(invalid, log["plan_sha256"], 11, log)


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


def test_exclusions_verify_every_digest_and_evaluation_cohort(tmp_path):
    _paired_runs(tmp_path)
    plan = json.loads((tmp_path / "protocol.json").read_bytes())
    earlier = [tmp_path / name for name in ("one.json", "two.json")]
    first = {**plan, "holdout_seeds": [50], "challenge_seeds": [51]}
    second = {**plan, "holdout_seeds": [52], "challenge_seeds": [53]}
    plan["excluded_plan_sha256"] = _write(earlier[0], first)
    plan["additional_exclusion_sha256"] = _write(earlier[1], second)
    assert gym_paired.check_exclusions(plan, earlier[::-1]) == [
        plan["excluded_plan_sha256"], plan["additional_exclusion_sha256"]
    ]
    with pytest.raises(ValueError, match="Missing"):
        gym_paired.check_exclusions(plan, earlier[:1])
    with pytest.raises(ValueError, match="repeated"):
        gym_paired.check_exclusions(plan, [earlier[1]] * 2)
    plan["challenge_seeds"] = [50]
    with pytest.raises(ValueError, match="overlaps"):
        gym_paired.check_exclusions(plan, earlier)
    _write(earlier[0], {**first, "holdout_seeds": [60]})
    with pytest.raises(ValueError, match="Unknown"):
        gym_paired.check_exclusions(plan, earlier)


@pytest.mark.parametrize("change", [{"gamma": .995}, {"horizon": 3}, {"horizon": 5.0}])
def test_horizon_contrast_checks_frozen_sampler(change):
    plan = {"category": "dmc_state", "budget": 100_000, "control_horizon": 3,
            "sampler": {"mode": "uniform-nstep", "horizon": 5, "gamma": .99}}
    spans = {"1": 100, "2": 100, "3": 100, "4": 100, "5": 99_600}
    log = {"samples": {"span_counts": spans}, "horizon": 5, "gamma": .99}
    gym_paired._check_replay_spans(plan, log)
    with pytest.raises(ValueError, match="Frozen replay"):
        gym_paired._check_replay_spans(plan, {**log, **change})


def test_exclusion_list_extends_legacy_registrations_and_rejects_repeats(tmp_path):
    _paired_runs(tmp_path)
    plan = json.loads((tmp_path / "protocol.json").read_bytes())
    earlier = [tmp_path / f"run-{i}.json" for i in range(4)]
    hashes = [_write(p, {**plan, "holdout_seeds": [100+i], "challenge_seeds": [200+i]})
              for i, p in enumerate(earlier)]
    plan.update(excluded_plan_sha256=hashes[0], additional_exclusion_sha256=hashes[1],
                excluded_protocol_sha256=hashes[2:])
    assert gym_paired.check_exclusions(plan, reversed(earlier)) == hashes
    plan["excluded_protocol_sha256"] = [hashes[1]]
    with pytest.raises(ValueError, match="distinct"):
        gym_paired.check_exclusions(plan, earlier)
    plan["excluded_protocol_sha256"] = hashes[2]
    with pytest.raises(ValueError, match="list"):
        gym_paired.check_exclusions(plan, earlier)
