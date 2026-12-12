import asyncio
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from harness.benchmarks import feedback, workspace
from harness.core import conversation
from harness.core.io import atomic_json
from harness.core.llm import LLMClient


@pytest.fixture
def relay(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_CONVERSATION_DIR", str(tmp_path))
    return tmp_path


def wait_for_request(folder):
    end = time.monotonic() + 4
    while time.monotonic() < end:
        path = next(folder.glob("*.request.json"), None)
        if path:
            return path
        time.sleep(0.01)
    pytest.fail("No model request received")


@pytest.mark.parametrize("invalid", [False, True])
def test_relay_round_trip_and_cleanup(relay, invalid):
    client = LLMClient.from_config({"llm": {"protocol": "conversation", "timeout": 5}})
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.create, messages=[{"role": "user", "content": "测量"}], system="unit")
        path = wait_for_request(relay)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["system"] == "unit" and data["messages"][0]["content"] == "测量"
        assert "api_key" not in data
        if invalid:
            atomic_json(path.with_suffix(".reply"), {"id": "foreign", "text": "wrong"})
            with pytest.raises(ValueError, match="Invalid conversation"):
                pending.result()
        else:
            conversation.reply(path, "测量完成")
            assert pending.result() == "测量完成"
    assert not list(relay.glob("*.request.*"))


def test_relay_rejects_stale_duplicate_and_external_requests(relay):
    path = relay / "a.request.json"
    atomic_json(path, {"id": "a", "expires_at": time.time() - 1})
    with pytest.raises(ValueError, match="expired"):
        conversation.reply(path, "old")
    atomic_json(path, {"id": "a", "expires_at": time.time() + 60})
    with pytest.raises(ValueError, match="Empty"):
        conversation.reply(path, "  ")
    with pytest.raises(ValueError, match="path"):
        conversation.reply(relay.parent / path.name, "outside")
    conversation.reply(path, "ok")
    with pytest.raises(ValueError, match="already"):
        conversation.reply(path, "duplicate")


def test_expired_model_call_leaves_no_requests(relay):
    with pytest.raises(TimeoutError):
        conversation.ask("test", {"messages": []}, .01)
    assert not list(relay.glob("*.request.*"))
    with pytest.raises(ValueError):
        LLMClient(protocol="conversation", timeout=float("nan"))


def test_finish_requires_successful_execution_and_outputs():
    code = "```python\nprint('ok')\n```"
    replies = ["FINISH", code, "FINISH", code, "FINISH", code, "FINISH\ncomplete"]
    client = SimpleNamespace(model="unit", max_tokens=64, create=Mock(side_effect=replies))
    run = AsyncMock(side_effect=[(False, "exception"), (True, "ok"), (True, "saved")])
    check = AsyncMock(side_effect=["Missing: output", ""])
    result = asyncio.run(workspace.solve(client, "task", run, check, steps=7, seconds=5))
    assert result == "FINISH\ncomplete"
    assert check.await_count == 2
    prompt = client.create.call_args.kwargs["messages"][0]["content"]
    assert "Missing: output" in prompt and "exception" in prompt


def test_verification_requires_another_successful_execution_within_budget():
    code = "```python\nprint('saved')\n```"
    replies = [code, "FINISH", "FINISH", code, "FINISH", code, "FINISH\nmeasured"]
    client = SimpleNamespace(model="unit", max_tokens=64, create=Mock(side_effect=replies))
    run = AsyncMock(side_effect=[(True, "ok"), (False, "bad residual"), (True, "valid")])
    check = AsyncMock(return_value="")
    result = asyncio.run(workspace.solve(client, "task", run, check, steps=7, seconds=5, verify=True))
    assert result == "FINISH\nmeasured"
    assert check.await_count == 2 and run.await_count == 3
    prompt = client.create.call_args.kwargs["messages"][0]["content"]
    assert workspace.VERIFICATION in prompt and "bad residual" in prompt
    with pytest.raises(ValueError, match="at least four"):
        asyncio.run(workspace.solve(client, "task", run, check, steps=3, seconds=5, verify=True))


def test_budget_and_malformed_response():
    client = SimpleNamespace(model="test", max_tokens=9, create=Mock(return_value="```python\npass"))
    run, check = AsyncMock(), AsyncMock()
    with pytest.raises(TimeoutError):
        asyncio.run(workspace.solve(client, "task", run, check, steps=1, seconds=5))
    run.assert_not_awaited()
    with pytest.raises(ValueError):
        asyncio.run(workspace.solve(client, "task", run, check, steps=2, seconds=0))


@pytest.mark.parametrize("forbidden", ["reference", "framework_task_info.json", "target_study"])
def test_rejects_grader_directory(tmp_path, forbidden):
    (tmp_path / forbidden).mkdir()
    with pytest.raises(ValueError, match="prepared"):
        workspace.contract("asi", tmp_path)


def test_file_contracts(tmp_path):
    assert workspace.check_outputs(tmp_path, "ai4sci", [])
    (tmp_path / "submission").mkdir()
    (tmp_path / "submission/main.py").write_text("pass")
    assert not workspace.check_outputs(tmp_path, "ai4sci", [])
    (tmp_path / "report/images").mkdir(parents=True)
    (tmp_path / "report/report.md").write_text("![Result](images/foo.png)")
    assert "foo.png" in workspace.check_outputs(tmp_path, "researchclaw", ["report/report.md"])
    (tmp_path / "report/images/foo.png").write_bytes(b"fixture")
    assert not workspace.check_outputs(tmp_path, "researchclaw", ["report/report.md"])
    with pytest.raises(ValueError):
        workspace.check_outputs(tmp_path, "asi", ["../secret"])


def result(score=23, **options):
    return {"task_id": "math.unit", "instance_id": "math.unit__seed31415",
            "prompt_level": "b3", "attempt": 1, "evaluation_status": "completed",
            "scorer_internal_error": False, "final_score": score, "max_score": 100,
            "source_result": "math.unit/math.unit__seed31415__b3.json",
            "score_results": [{"scorer_name": "metric", "score": score, "max_score": 100,
                               "message": "sensitive", "details": {"hidden_table": "sensitive",
                               "channel_scores_raw_100": {"fit": 10}, "dimensions": {
                                   "coverage": {"weight": 2, "score": .5, "label": "sensitive"}}}}],
            **options}


def report(path, *rows, **options):
    atomic_json(path, {"repo": "seed31415", "schema_version": 2, "score_scope": "public_local",
                       "official": False, "instance_count": len(rows), "results": rows, **options})
    return path


def test_feedback_binds_inputs_and_filters_grader_details(tmp_path):
    work = tmp_path / "workspace"
    instances = tmp_path / "instances"
    row = result()
    previous = instances / row["instance_id"]
    for root, name in ((work, "prompt.md"), (previous, "prompt_b3.md")):
        (root / "data").mkdir(parents=True)
        (root / name).write_text("first public task")
        (root / "data/x").write_bytes(b"training")
    info = {"task_id": "task_" + hashlib.sha256(b"math.unit").hexdigest()[:12],
            "prompt_level": "b3", "expected_outputs": [{"name": "method.py"}]}
    atomic_json(work / "task_info.json", info)
    folder = (tmp_path / row["source_result"]).with_suffix(".outputs")
    folder.mkdir(parents=True)
    (folder / "method.py").write_text("candidate")
    path = report(tmp_path / "score.json", row)
    context = feedback.revision_context(work, path, instances)
    assert "candidate" in context and "23 / 100" in context and "fit: 10" in context
    assert "coverage: score 0.5" in context and "sensitive" not in context
    (work / "data/x").write_bytes(b"different")
    with pytest.raises(ValueError, match="data mismatch"):
        feedback.revision_context(work, path, instances)
    (work / "prompt.md").write_text("another task")
    with pytest.raises(ValueError, match="prompt mismatch"):
        feedback.revision_context(work, path, instances)


@pytest.mark.parametrize("override", [{"official": True}, {"repo": "seed42"}, {"instance_count": 2}])
def test_only_public_complete_reports(tmp_path, override):
    path = report(tmp_path / "trial.json", result(), **override)
    with pytest.raises(ValueError):
        feedback.compare(path, path)


@pytest.mark.parametrize("row,reason", [
    (result(None, scorer_internal_error=True), "unscored"),
    (result(prompt_level="b2"), "unmatched"),
    (result(max_score=50), "different scales"),
])
def test_unpaired_comparison(tmp_path, row, reason):
    before = report(tmp_path / "before", result())
    after = report(tmp_path / "after", row)
    comparison = feedback.compare(before, after)
    assert comparison["total_delta"] is None
    assert comparison["excluded"][0]["reason"] == reason
    assert not comparison["improved_without_regression"]


@pytest.mark.parametrize("flag", [
    {"scorer_internal_error": True}, {"evaluator_unavailable": True},
    {"evaluator_status": "unavailable"}, {"failure_kind": "evaluator_unavailable"},
])
def test_completed_row_with_unavailable_nested_evaluator(tmp_path, flag):
    incomplete = result(0)
    incomplete["score_results"][0]["details"]["raw_multimodal"] = flag
    baseline = report(tmp_path / "before", incomplete)
    candidate = report(tmp_path / "after", result(25))
    compared = feedback.compare(baseline, candidate)
    assert compared["total_delta"] is None and not compared["improved_without_regression"]
    assert compared["excluded"][0]["reason"] == "unscored"
    # A real zero with a working evaluator must still count.
    report(baseline, result(0))
    assert feedback.compare(baseline, candidate)["total_delta"] == 25


def test_development_comparison(tmp_path):
    before = report(tmp_path / "before", result(25), result(75, attempt=2))
    after = report(tmp_path / "after", result(50), result(75, attempt=2))
    assert feedback.compare(before, after)["improved_without_regression"]
    report(after, result(50), result(70, attempt=2))
    compared = feedback.compare(before, after)
    assert compared["total_delta"] == 20 and not compared["improved_without_regression"]
    for bad in ([result(), result()], [result(float("inf"))], [result(101)]):
        with pytest.raises(ValueError):
            feedback.compare(before, report(after, *bad))
