import json
import time
import pytest
import yaml

import main
from harness.autoresearch.audit import verify_run
from harness.autoresearch.runner import evaluate_holdout, read_candidate, search
from harness.autoresearch.scoring import SCALE, summarize_grades
from harness.autoresearch.task import Task, fingerprint
from harness.core.llm import IncompleteModelResponse


@pytest.fixture()
def spec(tmp_path):
    (tmp_path / "grader.py").write_text(
        "import argparse, ast, json\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\np.add_argument('--candidate', type=Path)\n"
        "p.add_argument('--cases', nargs='+')\na = p.parse_args()\n"
        "body = json.loads(a.candidate.read_text(encoding='utf-8'))\n"
        "x = body['parameters'].get('x', 0)\n"
        "if body['files']: x = ast.literal_eval(body['files']['method.txt'])\n"
        "scores = {i: {'gain': (10 if i == 'v1' else -3) if x == 3 and i in ('v1','v2') else x,"
        "'size': 500 if x == 1 else 10} for i in a.cases}\n"
        "print('HARNESS_METRICS=' + json.dumps(scores))\n", encoding="utf-8")
    spec = {"name": "gate-test", "description": "Improve a measured value.",
            "metric": "gain", "direction": "maximize", "evaluator": ["{python}", "grader.py"],
            "cases": {"development": ["d"], "validation": ["v1", "v2"], "holdout": ["unseen"]},
            "constraints": {"size": {"max": 50}}, "parameters": {"x": [0, 1, 2, 3]},
            "baseline": {"x": 0}}
    file = tmp_path / "task.yaml"
    file.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return file


def update(file, **changes):
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    file.write_text(yaml.safe_dump({**data, **changes}), encoding="utf-8")
    return Task.load(file)


def test_cli_search_rejects_scene_regression_and_seals_before_holdout(spec, tmp_path):
    out = tmp_path / "run"
    args = ["autoresearch", "run", "--task", str(spec), "--out", str(out),
            "--trials", "10", "--seconds", "90"]
    assert main.main(args) == 0
    state = json.loads((out / "search.json").read_text(encoding="utf-8"))
    assert state["stop_reason"] == "search space exhausted"
    assert len(state["trials"]) == 4
    decisions = {t["parameters"]["x"]: t["decision"] for t in state["trials"]}
    assert decisions == {0: "accepted", 1: "development failed", 2: "accepted",
                         3: "validation case regressed: v2"}
    assert not (out / "holdout.json").exists()
    assert "unseen" not in json.dumps(state)
    assert main.main(["autoresearch", "holdout", "--task", str(spec), "--out", str(out)]) == 0
    report = evaluate_holdout(Task.load(spec), out)
    assert [report["measurements"][key]["score"] for key in report["candidates"].values()] == [0, 2]
    before = sorted((out / "logs").iterdir())
    assert main.main(args) == 0
    assert evaluate_holdout(Task.load(spec), out) == report
    assert sorted((out / "logs").iterdir()) == before
    assert main.main(args + ["--seed", "1"]) == 1
    evidence = state["trials"][0]["development"]["logs"]["stdout"]
    assert (out / evidence["path"]).stat().st_size == evidence["bytes"]


def test_model_sources_use_public_feedback_and_keep_parent_intact(spec, tmp_path):
    (tmp_path / "method.txt").write_text("0", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    task = update(spec, parameters={}, baseline={}, editable_files=["method.txt", "notes.txt"])

    class Model:
        model, max_tokens = "test", 256
        replies = iter(["invalid", '{"hypothesis":"larger","files":{"method.txt":"2"}}',
                        '{"hypothesis":"repeat","files":{"method.txt":"2"}}',
                        '{"hypothesis":"bad edit","files":{"grader.py":"wrong"}}'])

        def create(self, **kwargs):
            context = json.loads(kwargs["messages"][0]["content"])
            assert all(word not in str(context) for word in ("unseen", "'v1'", "'v2'", "grader.py"))
            return next(self.replies)

    out = tmp_path / "model"
    state = search(task, out, trials=5, seconds=60, client=Model())
    assert [t["accepted"] for t in state["trials"]] == [True, False, True, False, False]
    assert state["trials"][3]["decision"] == "duplicate candidate"
    assert read_candidate(out, state["incumbent"])["files"] == {"method.txt": "2", "notes.txt": "keep"}
    assert (tmp_path / "method.txt").read_text() == "0"
    assert evaluate_holdout(task, out)["measurements"][state["incumbent"]]["score"] == 2


def test_resume_reuses_measurements_and_rejects_changed_evaluator(spec, tmp_path, monkeypatch):
    task, out = Task.load(spec), tmp_path / "interrupted"
    original = task.measure
    calls = []

    def interrupt(file, split, limit, root):
        calls.append(split)
        if calls == ["development", "validation"]:
            raise KeyboardInterrupt
        return original(file, split, limit, root)

    monkeypatch.setattr(task, "measure", interrupt)
    with pytest.raises(KeyboardInterrupt):
        search(task, out, trials=1, seconds=60)
    with pytest.raises(ValueError, match="sealed"):
        evaluate_holdout(task, out)
    checkpoint = json.loads((out / "search.json").read_text(encoding="utf-8"))
    state = search(task, out, trials=1, seconds=60)
    assert state["deadline_unix"] == checkpoint["deadline_unix"]
    assert calls == ["development", "validation", "validation"]
    with (tmp_path / "grader.py").open("a", encoding="utf-8") as f:
        f.write("# new version\n")
    with pytest.raises(ValueError, match="settings changed"):
        search(Task.load(spec), out, trials=1, seconds=60)


def test_deadline_and_missing_constraint_cannot_promote(spec, tmp_path, monkeypatch):
    task = update(spec, constraints={"absent": {"max": 10}})
    out = tmp_path / "missing"
    assert search(task, out, trials=1, seconds=60)["incumbent"] is None
    with pytest.raises(ValueError, match="No candidate"):
        evaluate_holdout(task, out)
    clock = [1000.]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def slow(file, split, remaining, root):
        clock[0] += remaining + 1
        return {"errors": [], "violations": [], "score": 99, "scores": {"d": 99}}

    monkeypatch.setattr(task, "measure", slow)
    state = search(task, tmp_path / "late", trials=1, seconds=30)
    assert state["incumbent"] is None
    assert state["stop_reason"] == "time budget reached"


def test_transfer_requires_a_fresh_paired_measurement(spec, tmp_path):
    task = Task.load(spec)
    child = {"files": {}, "parameters": {"x": 3}}
    state = search(task, tmp_path / "warm", trials=2, seconds=60, warm_start=child)
    assert state["trials"][1]["strategy"] == "transfer"
    assert not state["trials"][1]["accepted"]
    assert state["incumbent"] != fingerprint(child)
    with pytest.raises(ValueError, match="unique"):
        update(spec, cases={"development": ["d"], "validation": ["d"], "holdout": ["h"]})


def test_parameter_shortlist_fallback_and_public_only_grader(spec, tmp_path):
    task = update(spec, cases={"development": ["public"]})

    class Model:
        model, max_tokens = "local", 64
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            options = json.loads(kwargs["messages"][0]["content"])["candidates"]
            assert len({fingerprint(c["parameters"]) for c in options}) == len(options)
            if self.calls == 1:
                return '{"choice": 100, "hypothesis": "outside shortlist"}'
            return '{"choice": 1, "hypothesis": "test the next change"}'

    model, out = Model(), tmp_path / "public"
    state = search(task, out, trials=8, seconds=90, client=model)
    assert state["selection_split"] == "development"
    assert state["stop_reason"] == "search space exhausted"
    assert model.calls == 3
    assert state["trials"][1]["proposal_source"] == "discrete_fallback"
    assert state["trials"][-1]["proposal_source"] == "model"
    assert "validation" not in state["trials"][-1]
    assert verify_run(task, out)["logs"] == 8
    with pytest.raises(ValueError, match="No local holdout"):
        evaluate_holdout(task, out)


def test_single_file_and_replay_detects_log_tampering(spec, tmp_path):
    (tmp_path / "method.txt").write_text("0", encoding="utf-8")
    task = update(spec, parameters={}, baseline={}, editable_files=["method.txt"])

    class Model:
        model, max_tokens = "local", 64

        def create(self, **kwargs):
            return "2"

    out = tmp_path / "source"
    state = search(task, out, trials=2, seconds=90, client=Model())
    assert state["trials"][-1]["accepted"]
    evaluate_holdout(task, out)
    assert verify_run(task, out)["holdout"]
    path = out / state["trials"][0]["development"]["logs"]["stdout"]["path"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed log"):
        verify_run(task, out)


def test_truncated_source_consumes_one_attempt_then_accepts_a_complete_block(spec, tmp_path):
    (tmp_path / "method.txt").write_text("0\n", encoding="utf-8")
    task = update(spec, parameters={}, baseline={}, editable_files=["method.txt"])

    class Model:
        model, max_tokens = "test", 64
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise IncompleteModelResponse("length")
            return "New value follows.\n```text\n2\n```\nEnd."

    out = tmp_path / "recover"
    state = search(task, out, trials=3, seconds=60, client=Model())
    assert "output budget" in state["trials"][1]["decision"]
    assert "candidate" not in state["trials"][1]
    assert read_candidate(out, state["incumbent"])["files"]["method.txt"] == "2\n"
    assert verify_run(task, out)["trials"] == 3


def grade(i, task, board, final):
    return {"id": str(i), "task": task, "board": board, "graded_final": final,
            "campaign_hours": 4, "qa_passed": True}


def test_grading_export_uses_separate_board_divisors_then_equal_task_weight():
    runs = [grade(i, task, board, div) for i, ((task, board), div) in enumerate(SCALE.items())]
    board = ("attribution-speedup", "ar-tracer-gpu-bench")
    runs.append(grade("extra", *board, 4 * SCALE[board]))
    runs.extend([{**runs[0], "id": "infra", "qa_passed": False, "graded_final": None},
                 {**runs[0], "id": "12h", "campaign_hours": 12, "graded_final": 100}])
    data = {"model": "sample", "harness": "sample", "runs": runs}
    report = summarize_grades(data)
    assert report["excluded_runs"] == ["infra", "12h"]
    assert report["per_task_mean"]["attribution-speedup"] == pytest.approx(2)
    assert report["full_coverage_mean"] == pytest.approx(1 + 1 / len(report["per_task_mean"]))
    assert summarize_grades({**data, "runs": runs[1:]})["full_coverage_mean"] is None
    with pytest.raises(ValueError, match="duplicate"):
        summarize_grades({**data, "runs": runs + [runs[0]]})
    with pytest.raises(ValueError, match="finite"):
        summarize_grades({**data, "runs": [{**runs[0], "graded_final": float("nan")}]})
