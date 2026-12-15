import asyncio
import base64
import hashlib
import json
import time
import zlib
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


def check_round_trip(relay, invalid):
    client = LLMClient.from_config({"llm": {"protocol": "conversation", "timeout": 5}})
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.create, messages=[{"role": "user", "content": "测量"}], system="unit")
        path = wait_for_request(relay)
        data = json.loads(conversation.read_message(path))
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


@pytest.mark.parametrize("invalid", [False, True])
def test_relay_round_trip_and_cleanup(relay, invalid):
    check_round_trip(relay, invalid)


@pytest.mark.parametrize("answer", [True, False])
def test_relay_attaches_inline_images_for_the_lifetime_of_a_request(relay, answer):
    encoded = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ow2QAAAAASUVORK5CYII="
    )
    inline = "data:image/png;base64," + encoded
    messages = [
        {"role": "user", "content": "Figure A", "inline_images": [inline, "/private/image.png"]},
        {"role": "tool", "content": "Figure B", "inline_images": [inline, "data:image/png;base64,bad!"]},
    ]
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(conversation.ask, "test", {"messages": messages}, 5 if answer else 0.7)
        request = wait_for_request(relay)
        raw = conversation.read_message(request)
        assert encoded not in raw and "/private/" not in raw
        a, b = json.loads(raw)["messages"]
        assert a["omitted_images"] == b["omitted_images"] == 1
        assert a["images"] == b["images"]
        attachment, = a["images"]
        image = relay / attachment["path"]
        data = base64.b64decode(encoded)
        assert image.read_bytes() == data and attachment["sha256"] == hashlib.sha256(data).hexdigest()
        if answer:
            conversation.reply(request, "checked")
            assert pending.result() == "checked"
        else:
            with pytest.raises(TimeoutError):
                pending.result()
    assert "inline_images" in messages[0]
    assert not image.parent.exists() and not request.exists()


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


@pytest.mark.parametrize("invalid", [False, True])
def test_relay_retries_briefly_locked_messages(relay, monkeypatch, invalid):
    attempts = {}

    def block_twice(operation):
        def locked(path, *args, **kwargs):
            if path.parent == relay and ".request." in path.name and not path.name.endswith(".tmp"):
                key = operation.__name__, path.suffix
                attempts[key] = attempts.get(key, 0) + 1
                if attempts[key] <= 2:
                    raise PermissionError("reader holds the file")
            return operation(path, *args, **kwargs)
        return locked

    monkeypatch.setattr(Path, "read_text", block_twice(Path.read_text))
    monkeypatch.setattr(Path, "unlink", block_twice(Path.unlink))
    check_round_trip(relay, invalid)
    assert set(attempts) == {(op, suffix) for op in ("read_text", "unlink")
                             for suffix in (".json", ".reply")}
    assert min(attempts.values()) >= 3


def test_relay_still_removes_reply_after_permanent_request_lock(relay, monkeypatch):
    original = Path.unlink
    attempts = []

    def locked(path, *args, **kwargs):
        if path.parent == relay and path.name.endswith(".request.json"):
            attempts.append(path)
            raise PermissionError("persistent lock")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(conversation.ask, "test", {"messages": []}, 5)
        request = wait_for_request(relay)
        conversation.reply(request, "done")
        with pytest.raises(PermissionError, match="persistent lock"):
            pending.result()
    assert attempts == [request] * 5
    assert not request.with_suffix(".reply").exists()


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


@pytest.mark.parametrize("nested", [False, True])
def test_sandbox_mounts_trusted_python_at_external_interpreter_alias(tmp_path, monkeypatch, nested):
    base, outer, inner = (tmp_path / name for name in ("base", "outer", "inner"))
    for root in (base, outer, inner):
        (root / "bin").mkdir(parents=True)
    binary = base / "bin/python3.12"
    binary.touch()
    alias = outer / "bin/python3.12"
    executable = inner / "bin/python"
    intermediate = executable.with_name(binary.name)
    try:
        alias.symlink_to(binary)
        if nested:
            intermediate.symlink_to(alias)
        executable.symlink_to(intermediate.name if nested else alias)
    except OSError:
        pytest.skip("Symlinks are unavailable for this test user")

    monkeypatch.setattr(workspace, "sys", SimpleNamespace(
        executable=str(executable), prefix=str(inner), base_prefix=str(base),
    ))
    monkeypatch.setattr(workspace, "shutil", SimpleNamespace(which=lambda _: True))
    cmd = workspace.sandbox_command(tmp_path / "workspace")
    mounts = [(cmd[i + 1], cmd[i + 2]) for i, arg in enumerate(cmd) if arg == "--ro-bind"]
    assert (str(base), str(outer)) in mounts
    assert all(source != str(outer) for source, _ in mounts)
    assert cmd[-4:] == [str(executable), "-B", "-u", "-"]


@pytest.mark.parametrize("forbidden", ["reference", "framework_task_info.json", "target_study"])
def test_rejects_grader_directory(tmp_path, forbidden):
    (tmp_path / forbidden).mkdir()
    with pytest.raises(ValueError, match="prepared"):
        workspace.contract("asi", tmp_path)


def test_ai4sci_contract_waits_for_each_explicit_submission_file(tmp_path):
    (tmp_path / "instruction.md").write_text("Submit a certificate")
    outputs = ("submission/proof.json", "submission/methods.md")
    _, required = workspace.contract("ai4sci", tmp_path, (*outputs, outputs[0]))
    assert required == list(outputs)
    (tmp_path / "submission").mkdir()
    (tmp_path / outputs[0]).write_text("{}")
    assert workspace.check_outputs(tmp_path, "ai4sci", required) == f"Missing or empty: {outputs[1]}"
    (tmp_path / outputs[1]).write_text("Verified")
    assert workspace.check_outputs(tmp_path, "ai4sci", required) == ""
    with pytest.raises(ValueError):
        workspace.contract("ai4sci", tmp_path, ("../outside.txt",))


def _png_chunk(name, data):
    return len(data).to_bytes(4, "big") + name + data + zlib.crc32(name + data).to_bytes(4, "big")


def _gray_pixel():
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", b"\0\0\0\1\0\0\0\1\x08\0\0\0\0")
            + _png_chunk(b"IDAT", zlib.compress(b"\0\x80")) + _png_chunk(b"IEND", b""))


def test_png_integrity_rejects_truncation_bad_crc_and_missing_data(tmp_path):
    path = tmp_path / "figure.png"
    valid = _gray_pixel()
    for invalid in (valid[:8], valid[:-1], valid[:33] + valid[-12:],
                    valid[:41] + bytes([valid[41] ^ 1]) + valid[42:],
                    valid[:33] + b"\x7f\xff\xff\xffIDAT"):
        path.write_bytes(invalid)
        assert not workspace._png_structure(path)


def test_file_contracts(tmp_path):
    assert workspace.check_outputs(tmp_path, "ai4sci", [])
    (tmp_path / "submission").mkdir()
    (tmp_path / "submission/main.py").write_text("pass")
    assert not workspace.check_outputs(tmp_path, "ai4sci", [])
    (tmp_path / "report/images").mkdir(parents=True)
    (tmp_path / "report/report.md").write_text("![Result](images/foo.png)")
    assert "foo.png" in workspace.check_outputs(tmp_path, "researchclaw", ["report/report.md"])
    (tmp_path / "report/images/foo.png").write_bytes(b"fixture")
    assert "Invalid PNG" in workspace.check_outputs(tmp_path, "researchclaw", ["report/report.md"])
    (tmp_path / "report/images/foo.png").write_bytes(_gray_pixel())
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


def test_extra_aggregate_scores_are_bounded_and_never_include_records():
    component = result()["score_results"][0]
    component["details"].update(diverged_recall=1.0, predicted_precision=.5,
                                label_accuracy=2, truth=12, per_root=[{"precision": 0.0}],
                                pairs={"score": 17, "auprc": .42, "truth": [3, 4]})
    lines = list(feedback._score_lines(component))
    assert "diverged_recall: fraction 1.0" in lines
    assert "predicted_precision: fraction 0.5" in lines
    assert "pairs.auprc: fraction 0.42" in lines
    assert not any(k in " ".join(lines) for k in ("truth", "per_root", "label_accuracy", "sensitive"))


def test_periodic_feedback_keeps_only_bounded_aggregate_fractions():
    means = {"forecast": .3, "observation_fit": 1., "parameters": -1, "case_id": 7,
             "background_decomposition": float("nan"), "reference": .88}
    item = dict(scorer_name="planet_activity_sep_score", score=45, max_score=100,
                details={"component_means": means, "per_case": {"score": .75}, "private_score": 9})
    assert list(feedback._score_lines(item)) == [
        "planet_activity_sep_score: 45 / 100", "observation_fit: fraction 1.0", "forecast: fraction 0.3"]


def test_stellar_feedback_never_emits_reference_radii_or_individual_stars():
    item = dict(scorer_name="white_dwarf_sparse_inference", score=73, max_score=100,
                details=dict(holdout_curve_relative_l2=.025, mid_branch_radius_max_relative_error=-1,
                             curve_fraction=.6, profiles_fraction=.8, mid_branch_fraction=True,
                             summary_fraction=1.1, mid_branch_reference_radii_km=[12345],
                             summary_details={"score": .14}, per_star_score=5))
    assert list(feedback._score_lines(item)) == [
        "white_dwarf_sparse_inference: 73 / 100", "holdout_curve_relative_l2: 0.025",
        "curve_fraction: fraction 0.6", "profiles_fraction: fraction 0.8"]


def test_only_registered_snowpack_channel_errors_reach_revisions():
    channels = dict(temperature_K=.5, ice_mm=0, liquid_mm=False, thickness_m=-1,
                    density_kg_m3=float("inf"), reference=33, trajectory=[.35])
    layer = dict(score=5, channel_errors=channels)
    item = dict(scorer_name="snowpack_process_score", score=9, max_score=100,
                details=dict(state_all_layers=layer))
    assert list(feedback._score_lines(item))[2:] == [
        "state_all_layers.ice_mm: normalized error 0",
        "state_all_layers.temperature_K: normalized error 0.5"]
    assert len(list(feedback._score_lines(dict(item, scorer_name="other")))) == 2


def test_scientific_aggregate_feedback_excludes_examples_and_labels():
    component = dict(scorer_name="numerical:relative_l2", score=75, max_score=100, details={
        "relative_l2": .04, "outlier_detection": {"precision": .9, "recall": 3, "examples": [1]},
        "component_scores": {"mean_performance": 22, "x\ny": 99},
        "per_category": {"late": {"earned": 20, "available": 60, "reference": 5},
                         "invalid": {"earned": 5, "available": "unknown"}},
        "per_case": {"case1": {"score": 99}}, "brier": float("nan")})
    assert list(feedback._score_lines(component)) == [
        "numerical:relative_l2: 75 / 100", "relative_l2: 0.04", "outlier_detection.precision: 0.9",
        "mean_performance: 22 points", "late: 20 / 60"]
    for name in ("a:b:c", "a:b\nunsafe", "a:" + "x" * 100, None):
        with pytest.raises(ValueError):
            list(feedback._score_lines(dict(component, scorer_name=name)))


def test_candidate_is_bound_to_input_and_exact_collected_outputs(tmp_path):
    work, instances = tmp_path / "work", tmp_path / "instances"
    row = result()
    previous = instances / row["instance_id"]
    for root, prompt in ((work, "prompt.md"), (previous, "prompt_b3.md")):
        (root / "data").mkdir(parents=True)
        (root / prompt).write_text("same public prompt")
        (root / "data/x").write_text("measurements")
    info = {"task_id": "task_" + hashlib.sha256(b"math.unit").hexdigest()[:12],
            "prompt_level": "b3", "expected_outputs": [{"name": "a"}, {"name": "b"}]}
    atomic_json(work / "task_info.json", info)
    path = report(tmp_path / "score.json", row)
    archive = tmp_path / "private"
    store = feedback.CandidateStore(archive, work, ["a", "b"])

    async def run(code, timeout):
        if code == "fit()":
            for key in ["a", "b"]:
                (work / key).write_text(key)
        return True, "unrelated private logs"

    asyncio.run(store.capture(run, "fit()", 5))
    asyncio.run(store.capture(run, "check()", 5))
    assert store.save()
    outputs = (tmp_path / row["source_result"]).with_suffix(".outputs")
    outputs.mkdir(parents=True)
    for key in ["a", "b"]:
        (outputs / key).write_text(key)
    context = feedback.revision_context(work, path, instances, store=store)
    assert "fit()" in context and "check()" not in context and "private logs" not in context
    assert "fit()" not in feedback.revision_context(work, path, instances)
    (outputs / "b").write_text("other result")
    assert store.lookup(outputs) is None
    (outputs / "b").write_text("b")
    (work / "data/x").write_text("new measurements")
    assert store.lookup(outputs) is None
    (work / "data/x").write_text("measurements")
    stored, = archive.glob("*.json")
    record = json.loads(stored.read_text())
    atomic_json(stored, {**record, "source": "changed()"})
    with pytest.raises(ValueError, match="Invalid candidate"):
        store.lookup(outputs)


def test_candidate_store_rejects_partial_and_failed_attempts(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ValueError, match="outside"):
        feedback.CandidateStore(work / "store", work, ["a"])
    store = feedback.CandidateStore(tmp_path / "store", work, ["a", "b"])

    async def run(code, timeout):
        (work / "a").write_text(code)
        if code != "partial":
            (work / "b").write_text(code)
        return code != "failed", ""

    asyncio.run(store.capture(run, "failed", 5))
    assert not store.save()
    asyncio.run(store.capture(run, "complete", 5))
    asyncio.run(store.capture(run, "partial", 5))
    assert not store.save()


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


def test_select_baseline_never_combines_or_regresses_attempts(tmp_path):
    paths = [report(tmp_path / str(i), result(a), result(b, attempt=2))
             for i, (a, b) in enumerate([(20, 50), (30, 50), (60, 45), (20, 10), (30, 50)])]
    best, decisions = feedback.select_baseline(paths)
    assert best == paths[1]
    assert [step["promoted"] for step in decisions] == [True, False, False, False]
    assert decisions[1]["total_delta"] == 25 and decisions[1]["regressions"] == 1
    assert decisions[2]["total_delta"] == -50
    with pytest.raises(ValueError, match="unmatched"):
        feedback.select_baseline([*paths, report(tmp_path / "partial", result(80))])
    with pytest.raises(ValueError, match="complete"):
        feedback.select_baseline([report(tmp_path / "broken", result(scorer_internal_error=True))])
