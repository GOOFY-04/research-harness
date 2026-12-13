import hashlib
import json

import pytest

from harness.benchmarks import gym_replay


def suite(folder, mode, seeds=(9, 11, 18)):
    folder.mkdir()
    paths = []
    for seed in seeds:
        log = {
            "environment": "Hopper-v2", "category": "gym", "scope": "native-physics-public-local",
            "budget": 100_000, "mujoco": 210, "torch": "2.7.0", "numpy": "1.26.4",
            "training_device": "cuda", "critic_width": 512, "updates_per_step": 1,
            "model_sha256": "1" * 64, "engine_sha256": "2" * 64, "simulator_c_sha256": "3" * 64,
            "sources": {"learner": "4" * 64}, "mode": mode, "seed": seed,
            "rounds": [{"step": 100_000, "mean": 4, "eval_seeds": [8, 16], "returns": [3, 5]}],
            "completion": {"eval_seeds": [20, 30], "returns": [2, 2 * seed]},
            "metrics": {"average_return": seed + 1},
        }
        path = folder / f"{seed}.json"
        path.write_text(json.dumps(log), encoding="utf-8")
        paths.append(path)
    return paths


def rewrite(path, fn):
    log = json.loads(path.read_text(encoding="utf-8"))
    fn(log)
    path.write_text(json.dumps(log), encoding="utf-8")


def test_complete_replay_logs_pair_at_same_seed(tmp_path):
    a = suite(tmp_path / "uniform", "uniform")
    b = suite(tmp_path / "balanced", "balanced")
    def improve(log):
        log["completion"]["returns"][0] += 2
        log["metrics"]["average_return"] += 1

    for p in b:
        rewrite(p, improve)
    result = gym_replay.compare(a, b[::-1])
    assert result["mean_delta"] == 1
    assert [row["seed"] for row in result["pairs"]] == [9, 11, 18]


@pytest.mark.parametrize(("change", "error"), [
    (lambda log: log["rounds"][0].update(step=99_999), "full-budget"),
    (lambda log: log["rounds"][0].update(mean=9), "disagrees"),
    (lambda log: log["completion"].update(eval_seeds=[8, 30]), "independent"),
    (lambda log: log["metrics"].update(average_return=9999), "disagrees"),
])
def test_replay_rejects_incomplete_or_inconsistent_trials(tmp_path, change, error):
    paths = suite(tmp_path / "uniform", "uniform")
    rewrite(paths[1], change)
    with pytest.raises(ValueError, match=error):
        gym_replay.audit(paths)


def test_replay_rejects_different_learner_or_seed_cohort(tmp_path):
    a = suite(tmp_path / "uniform", "uniform")
    b = suite(tmp_path / "balanced", "balanced")
    rewrite(b[0], lambda log: log.update(seed=7))
    with pytest.raises(ValueError, match="Training seeds"):
        gym_replay.compare(a, b)
    for p in b:
        rewrite(p, lambda log: log.update(critic_width=1024))
    with pytest.raises(ValueError, match="same experimental design"):
        gym_replay.compare(a, b)


def test_critic_width_is_an_explicit_single_factor(tmp_path):
    a = suite(tmp_path / "baseline", "uniform")
    b = suite(tmp_path / "candidate", "uniform")
    for path in b:
        rewrite(path, lambda log: log.update(critic_width=1024))
    result = gym_replay.compare(a, b, compare_widths=True)
    assert result["critic_widths"] == {"baseline": 512, "candidate": 1024}
    assert result["mean_delta"] == 0
    with pytest.raises(ValueError, match="same experimental design"):
        gym_replay.compare(a, b)
    for path in b:
        rewrite(path, lambda log: log.update(updates_per_step=2))
    with pytest.raises(ValueError, match="only in critic width"):
        gym_replay.compare(a, b, compare_widths=True)


def test_checkpoint_cli_selects_earliest_best_development_mean(tmp_path, monkeypatch, capsys):
    log = tmp_path / "train.json"
    log.write_text(json.dumps({
        "rounds": [
            {"step": 10000, "mean": 5, "eval_seeds": [1, 2], "returns": [4, 6]},
            {"step": 20000, "mean": 5, "eval_seeds": [1, 2], "returns": [5, 5]},
            {"step": 30000, "mean": 3, "eval_seeds": [1, 2], "returns": [2, 4]},
        ],
        "completion": {"eval_seeds": [7, 11], "returns": [70, 80]},
    }), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["gym_replay", "--select-checkpoint", str(log)])
    gym_replay.main()
    assert json.loads(capsys.readouterr().out) == {
        "step": 10000, "development_mean": 5, "development_seeds": [1, 2],
    }


def test_checkpoint_selection_rejects_changes_to_development_cohort():
    with pytest.raises(ValueError, match="cohort changed"):
        gym_replay.select_development_checkpoint([
            {"step": 10000, "mean": 5, "eval_seeds": [1, 2], "returns": [4, 6]},
            {"step": 20000, "mean": 6, "eval_seeds": [1, 3], "returns": [5, 7]},
        ])


def test_checkpoint_pair_recomputes_policy_choice_from_shared_rounds(tmp_path):
    last = suite(tmp_path / "last", "uniform")
    selected = suite(tmp_path / "selected", "uniform-selected")
    early = {"step": 70_000, "mean": 6, "eval_seeds": [8, 16], "returns": [5, 7]}
    weights = b"same state for test fixture"

    def add_rounds(log):
        log["rounds"].insert(0, early)
        log["evaluation_policy_step"] = 100_000
        log["actor_sha256"] = hashlib.sha256(weights).hexdigest()

    def add_proof(log):
        add_rounds(log)
        log["evaluation_policy_step"] = 70_000
        log["selection"] = {
            "step": 70_000, "seed": log["seed"], "training_budget": 100_000,
            "checkpoint_sha256": log["actor_sha256"], "development_rounds": log["rounds"],
            "development_seeds": early["eval_seeds"], "development_mean": early["mean"],
        }

    for a, b in zip(last, selected):
        rewrite(a, add_rounds)
        rewrite(b, add_proof)
        a.with_suffix(".pt").write_bytes(weights)
        b.with_suffix(".pt").write_bytes(weights)
    result = gym_replay.compare_checkpoints(last, selected)
    assert result["comparison"] == "last_vs_development_selected"
    assert all(r["selected_step"] == 70_000 and r["selected_development_mean"] == 6
               for r in result["pairs"])
    rewrite(selected[0], lambda log: log.update(evaluation_policy_step=100_000))
    with pytest.raises(ValueError, match="best development checkpoint"):
        gym_replay.compare_checkpoints(last, selected)

    rewrite(selected[0], lambda log: log.update(evaluation_policy_step=70_000))
    selected[0].with_suffix(".pt").write_bytes(b"modified weights")
    with pytest.raises(ValueError, match="weight digest"):
        gym_replay.compare_checkpoints(last, selected)


@pytest.mark.parametrize("environment", ["Walker2d-v2", "HalfCheetah-v2"])
def test_native_gym_cohorts_can_pair_without_mixing_environments(tmp_path, environment):
    a = suite(tmp_path / "uniform", "uniform")
    b = suite(tmp_path / "candidate", "candidate")
    for path in a + b:
        rewrite(path, lambda log: log.update(environment=environment))
    result = gym_replay.compare(a, b)
    assert result["baseline"]["design"]["protocol"]["environment"] == environment
    for path in b:
        rewrite(path, lambda log: log.update(environment="Hopper-v2"))
    with pytest.raises(ValueError, match="same experimental design"):
        gym_replay.compare(a, b)


def test_native_dmc_state_requires_five_seeds_and_a_single_step_per_action(tmp_path):
    seeds = (4, 7, 9, 11, 18)
    a = suite(tmp_path / "last", "uniform", seeds)
    b = suite(tmp_path / "chosen", "chosen", seeds)
    for path in a + b:
        rewrite(path, lambda log: log.update(
            environment="cheetah-run-v0", category="dmc_state", mujoco=221,
            action_repeat=1, control_timestep=.01, episode_limit=1000,
        ))
    paired = gym_replay.compare(a, b)
    assert [row["seed"] for row in paired["pairs"]] == list(seeds)
    assert paired["candidate"]["design"]["protocol"]["mujoco"] == 221
    with pytest.raises(ValueError, match="5 distinct training seeds"):
        gym_replay.audit(a[:-1])
    rewrite(b[0], lambda log: log.update(action_repeat=2))
    with pytest.raises(ValueError, match="one action"):
        gym_replay.audit(b)
