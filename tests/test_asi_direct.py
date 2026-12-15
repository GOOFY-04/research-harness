import hashlib
import http.client
import json
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from harness.benchmarks import asi_direct, asi_transfer, asi_trials, feedback


def test_rootless_namespace_maps_the_user_and_requires_the_matching_owner():
    assert asi_direct._mapped_uid("0 1000 1\n1 100000 65536", 1000) == 100999
    assert asi_direct._mapped_uid("0 1000 1\n1 200000 100\n101 60000 2000", 1000) == 60899
    for bad in ("0 0 4294967295", "0 1001 1\n1 100000 65536", "0 1000 1\n1 50000 99"):
        with pytest.raises(ValueError):
            asi_direct._mapped_uid(bad, 1000)


def test_rootless_scratch_is_opt_in_and_refuses_remote_daemons(monkeypatch, tmp_path):
    with asi_direct.rootless_tmp(None) as env:
        assert env == {}
    monkeypatch.setenv("DOCKER_HOST", "tcp://example.invalid")
    with pytest.raises(ValueError, match="local Linux"):
        with asi_direct.rootless_tmp(tmp_path / "pid"):
            pytest.fail("Unexpected rootless context")


def request(url, token, **overrides):
    parsed = urlsplit(url)
    client = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    payload = {"model": "current-conversation", "messages": [
        {"role": "system", "content": "one block"},
        {"role": "user", "content": "Compute a sum"}], **overrides}
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(payload),
                       {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
        r = client.getresponse()
        return r.status, r.read()
    finally:
        client.close()


def test_relay_delivers_rejections_for_large_requests_without_parsing_them(monkeypatch):
    calls = []
    monkeypatch.setattr(asi_direct, "ask", lambda *a: calls.append(a) or "ok")
    with asi_direct.relay(5) as (url, token, done):
        parsed = urlsplit(url)
        for auth, status in [("wrong", 401), (token, 400), (token, 409)]:
            if status == 409:
                assert request(url, token)[0] == 200 and done.wait(1)
            client = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
            try:
                client.request("POST", "/v1/chat/completions", b"!" * 262144,
                               {"Authorization": "Bearer " + auth})
                response = client.getresponse()
                assert response.status == status
                assert token.encode() not in response.read()
            finally:
                client.close()
        assert len(calls) == 1


def test_relay_has_finite_authenticated_text_requests(monkeypatch):
    asked = []
    monkeypatch.setattr(asi_direct, "ask", lambda *a: asked.append(a) or "print(1)")
    with asi_direct.relay(10, count=2) as (url, key, done):
        assert url.startswith("http://127.0.0.1:") and not done.is_set()
        assert request(url, "wrong")[0] == 401
        for invalid in ({"stream": True}, {"model": "other"}, {"n": 2}, {"tools": [{}]},
                        {"messages": [{"role": "user", "content": "task"}]}):
            assert request(url, key, **invalid)[0] == 400
        assert not asked
        status, raw = request(url, key)
        data = json.loads(raw)
        assert status == 200 and data["choices"][0]["message"]["content"] == "print(1)"
        assert "usage" not in data and key not in raw.decode()
        assert not done.is_set()
        assert request(url, key)[0] == 200 and done.wait(1)
        assert request(url, key)[0] == 409
        assert len(asked) == 2
        assert asked[0][0] == asi_direct.MODEL and asked[0][2] == 10


def test_failed_turn_is_not_silently_replayed(monkeypatch):
    def fail(*args):
        raise TimeoutError("private error")
    monkeypatch.setattr(asi_direct, "ask", fail)
    with asi_direct.relay(2) as (url, key, done):
        code, data = request(url, key)
        assert code == 504 and b"private error" not in data
        assert not done.is_set()
        assert request(url, key)[0] == 409


def result(output, task):
    instance = task + "__seed31415"
    folder = output / task
    folder.mkdir(parents=True)
    path = folder / (instance + "__b4.json")
    row = {"status": "completed", "prompt_level": "b4", "task_id": task, "instance_id": instance,
           "agent_output": {"status": "completed", "model_call_observability": {
               "summary": {"calls_attempted": 1, "calls_with_nonempty_content": 1}}},
           "provenance": {"agent": {"agent_name": "direct_llm", "config": {"model": "current-conversation"}},
                          "network": {"effective": "model-only", "enforced": True, "allowed_routes": []},
                          "sandbox": {"effective_mode": "os", "requested_mode": "os",
                                      "enforcement_status": "fail_closed",
                                      "verification_status": "docker_container",
                                      "image_identity": "sha256:" + "0" * 64}}}
    path.write_text(json.dumps(row))
    return path, row


def write_run(folder, seed, *, script=b"print(3)", image=None):
    task = "math.unit"
    old, row = result(folder, task)
    old.unlink()
    row.update(instance_id=task + "__seed" + str(seed), attempt=1)
    if image:
        row["provenance"]["sandbox"]["image_identity"] = image
    path = old.parent / (row["instance_id"] + "__b4.json")
    outputs = path.with_suffix(".outputs")
    outputs.mkdir()
    files = []
    for name, content in {"solution.py": script, "data.csv": str(seed).encode()}.items():
        (outputs / name).write_bytes(content)
        files.append(dict(path=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
    row["agent_output"]["persisted_outputs"] = dict(dir=outputs.name, files=files)
    path.write_text(json.dumps(row))
    if seed == 31415:
        score = dict(task_id=task, prompt_level="b4", attempt=1, instance_id=row["instance_id"],
                     evaluation_status="completed", scorer_internal_error=False,
                     source_result=task + "/" + path.name, final_score=0, max_score=100)
        report = dict(repo="seed31415", official=False, score_scope="public_local", schema_version=2,
                      instance_count=1, results=[score])
        (folder / "local_score_seed31415.json").write_text(json.dumps(report))
    return outputs


def _trial(folder, score=0, script=b"print(3)", **kwargs):
    write_run(folder, 31415, script=script, **kwargs)
    workspace = folder / "instances/_workspaces/math.unit__seed31415/workspace_b4"
    (workspace / "data").mkdir(parents=True)
    (workspace / "prompt.md").write_bytes(b"Compute")
    (workspace / "data/input").write_bytes(b"123")
    (workspace / "reference").mkdir()
    (workspace / "reference/truth").write_bytes(b"private")
    (folder / "run_metadata.json").write_text(json.dumps({
        "task_versions": {"math.unit": "1.0"}, "framework_version": "0.3.0"}))
    path = folder / "local_score_seed31415.json"
    data = json.loads(path.read_bytes())
    data["results"][0].update(
        hard_gates_passed=True, final_score=score,
        score_results=[dict(scorer_name="numerical:relative_l2", score=score, max_score=100)])
    path.write_text(json.dumps(data))
    return workspace


def test_freeze_selects_score_first_and_preserves_ties_and_zero(tmp_path):
    a, b, c, d = (tmp_path / k for k in "abcd")
    _trial(a)
    workspace = _trial(b, 94, b"print(2)")
    _trial(c, 94)
    write_run(d, 42, script=b"print(2)")
    runs = [("a", a), ("b", b), ("c", c)]
    record = asi_trials.select(runs)
    assert record["frozen_method"] == "b" and record["trials"][0]["public_score"] == 0
    assert record["seed42_score"] is None and "private" not in json.dumps(record)
    (workspace / "reference/truth").unlink()
    assert asi_trials.verify(record, runs, d)["frozen_method"] == "b"
    for changed in (list(reversed(runs)), runs[1:]):
        with pytest.raises(ValueError, match="changed"):
            asi_trials.verify(record, changed, d)
    record["frozen_method"] = "c"
    with pytest.raises(ValueError, match="changed"):
        asi_trials.verify(record, runs, d)


@pytest.mark.parametrize("field", ["prompt.md", "data/input", "version", "image", "scale", "score",
                                   "incomplete", "program", "output", "duplicate", "unsafe"])
def test_freeze_detects_mismatched_or_changed_trials(tmp_path, field):
    a, b = tmp_path / "a", tmp_path / "b"
    _trial(a, 3)
    work = _trial(b, 2)
    runs = [("a", a), ("b", b)]
    record = asi_trials.select(runs)
    if field in ("prompt.md", "data/input"):
        (work / field).write_bytes(b"changed")
    elif field == "version":
        meta = b / "run_metadata.json"
        meta.write_text(meta.read_text().replace("1.0", "1.1"))
    elif field == "image":
        result, = b.glob("math.unit/*.json")
        result.write_text(result.read_text().replace("0" * 64, "1" * 64))
    elif field in ("score", "scale", "incomplete"):
        path = b / "local_score_seed31415.json"
        report = json.loads(path.read_bytes())
        report["results"][0].update({"score": {"final_score": 4}, "scale": {"max_score": 10},
                                     "incomplete": {"score_results": []}}[field])
        path.write_text(json.dumps(report))
    elif field in ("program", "output"):
        outputs, = b.glob("math.unit/*.outputs")
        (outputs / ("solution.py" if field == "program" else "data.csv")).write_bytes(b"changed")
    else:
        runs[1] = ("a" if field == "duplicate" else "../unsafe", b)
    with pytest.raises(ValueError):
        asi_trials.verify(record, runs, tmp_path / "absent")


def test_freeze_cli_refuses_overwrite(tmp_path, monkeypatch):
    _trial(tmp_path / "run")
    path = tmp_path / "frozen.json"
    monkeypatch.setattr(sys, "argv", ["asi_trials", str(path), "--trial", "x", str(tmp_path / "run")])
    asi_trials.main()
    assert json.loads(path.read_bytes())["frozen_method"] == "x"
    with pytest.raises(FileExistsError):
        asi_trials.main()


@pytest.mark.parametrize("name, label, metric", [
    ("farquhar_coupled_process_score", "A_sun", "relative_l2"),
    ("richards_topmodel_process_score", "flux_et_actual", "error"),
    ("richards_topmodel_process_score", "water_balance_closure", "relative_residual"),
])
def test_soil_and_leaf_feedback_only_reports_known_aggregates(name, label, metric):
    good = {"score": 2, metric: .4, "secret": 9, "samples": [8]}
    component = dict(scorer_name=name, score=2, max_score=97, details={label: good, "private": good})
    assert list(feedback._score_lines(component)) == [
        f"{name}: 2 / 97", f"{label}: score 2", f"{label}: {metric} 0.4",
    ]
    good[metric] = float("inf")
    assert len(list(feedback._score_lines(component))) == 2


def test_transfer_checks_real_outputs_and_keeps_the_second_seed_unscored(tmp_path):
    a, b = tmp_path / "public", tmp_path / "next"
    write_run(a, 31415)
    outputs = write_run(b, 42)
    summary = asi_transfer.audit_transfer(a, b)
    assert summary["pairs"][0]["public_score"] == 0 and summary["pairs"][0]["file_count"] == 2
    assert summary["seed42_score"] is None and not summary["official"]
    (outputs / "data.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        asi_transfer.audit_transfer(a, b)


@pytest.mark.parametrize("change", ["script", "image", "task", "source", "seed", "scorer"])
def test_transfer_rejects_mixed_runs(tmp_path, change):
    a, b = tmp_path / "public", tmp_path / "next"
    write_run(a, 31415)
    write_run(b, 50 if change == "seed" else 42, script=b"pass" if change == "script" else b"print(3)",
              image="sha256:" + "a" * 64 if change == "image" else None)
    if change == "task":
        (a / "math.missing").mkdir()
    if change in ("source", "scorer"):
        path = a / "local_score_seed31415.json"
        report = json.loads(path.read_text())
        if change == "source":
            report["results"][0]["source_result"] = "../wrong.json"
        else:
            report["results"][0]["details"] = {"evaluator_unavailable": True}
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        asi_transfer.audit_transfer(a, b)


@pytest.mark.parametrize("field,change", [
    ("network", {"enforced": False}), ("network", {"allowed_routes": ["external"]}),
    ("agent", {"agent_name": "cli"}), ("sandbox", {"effective_mode": "none"}),
    ("sandbox", {"image_identity": None}), ("sandbox", {"verification_status": "unknown"}),
])
def test_verify_run_rejects_missing_evidence(tmp_path, field, change):
    task = "math.unit"
    path, row = result(tmp_path, task)
    info = asi_direct.verify_run(tmp_path, task, "b4")
    assert not info["official"] and info["provider_usage"] is None
    row["provenance"][field].update(change)
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        asi_direct.verify_run(tmp_path, task, "b4")


@pytest.mark.parametrize("mode", [None, "figures", "artifacts"])
def test_local_asi_command_uses_upstream_sandbox_and_does_not_submit(tmp_path, monkeypatch, mode):
    task = "math.unit"
    output = tmp_path / "out"
    source = tmp_path / "public"
    source.mkdir()
    monkeypatch.setenv("HARNESS_CONVERSATION_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("OPENAI_API_KEY", "not-for-local-use")
    monkeypatch.setattr(sys, "argv", ["asi_direct", "--task", task, "--prompt-level", "b4",
                                      "--instances-dir", str(source), "--tasks-dir", str(source),
                                      "--output-dir", str(output)] + ([f"--collect-{mode}"] if mode else []))
    monkeypatch.setattr(asi_direct, "ask", lambda *a: "print(1)")

    def runner(cmd, *, env):
        module = f"harness.benchmarks.asi_{mode}" if mode else "ai4sci_bench.cli"
        assert cmd[1:4] == ["-m", module, "run"]
        assert cmd[cmd.index("--sandbox") + 1] == "os"
        assert "submit" not in cmd and "--agent-cmd" not in cmd
        assert env["OPENAI_API_KEY"] != "not-for-local-use" and env["OPENAI_API_KEY"] not in str(cmd)
        cfg = json.loads(cmd[cmd.index("--agent-config") + 1])
        assert cfg["api_base"] == env["OPENAI_BASE_URL"]
        assert cfg["network_policy"] == "model-only"
        assert request(cfg["api_base"], env["OPENAI_API_KEY"])[0] == 200
        path, row = result(output, task)
        assert cfg.get("collect_declared_figures", False) is (mode == "figures")
        assert cfg.get("collect_declared_artifacts", False) is (mode == "artifacts")
        if mode:
            row["agent_name"] = f"{mode[:-1].title()}Adapter"
            row["provenance"]["agent"]["config"][f"collect_declared_{mode}"] = True
            path.write_text(json.dumps(row))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(asi_direct.subprocess, "run", runner)
    assert asi_direct.main() == 0
    with pytest.raises(SystemExit):
        asi_direct.main()


def test_collect_only_declared_existing_figures(tmp_path):
    from harness.benchmarks.asi_figures import include_figures

    (tmp_path / "results").mkdir()
    for name in ("results/plot.png", "draft.png", "analysis.py"):
        (tmp_path / name).write_bytes(b"content")
    selected = [{"type": "figure", "name": "results/plot.png"}] * 2
    selected += [{"type": "code", "name": "analysis.py"}, {"type": "figure", "name": "absent.png"}]
    assert include_figures(tmp_path, selected, ["stats.csv"]) == ["stats.csv", "results/plot.png"]
    for name in ("", "../outside.png", "/root.png", "C:/a.png", "a//b.png"):
        with pytest.raises(ValueError):
            include_figures(tmp_path, [{"type": "figure", "name": name}], [])


def test_figure_collection_rejects_linked_files(tmp_path):
    from harness.benchmarks.asi_figures import include_figures

    original = tmp_path / "private"
    original.write_bytes(b"not a figure")
    (tmp_path / "plot.png").hardlink_to(original)
    with pytest.raises(ValueError, match="Linked"):
        include_figures(tmp_path, [{"type": "figure", "name": "plot.png"}], [])


def test_artifact_collection_includes_declared_reports(tmp_path):
    from harness.benchmarks.asi_artifacts import include_declared_outputs
    from harness.benchmarks.asi_figures import include_figures

    (tmp_path / "results").mkdir()
    for path in ("results/report.md", "results/conclusion.txt", "results/image.png", "draft.md", "analysis.py"):
        (tmp_path / path).write_text("A result")
    files = [{"type": "markdown", "name": "results/report.md"},
             {"type": "conclusion", "name": "results/conclusion.txt"},
             {"type": "image", "name": "results/image.png"},
             {"type": "code", "name": "analysis.py"}]
    assert not include_figures(tmp_path, files, [])
    assert include_declared_outputs(tmp_path, files, ["stats.csv"], kinds=None) == [
        "stats.csv", "results/report.md", "results/conclusion.txt", "results/image.png"
    ]
    files.append({"type": "text", "name": "../other.txt"})
    with pytest.raises(ValueError, match="Unsafe"):
        include_declared_outputs(tmp_path, files, [], kinds=None)


def test_transfer_rejects_unmatched_figure_extension(tmp_path):
    a, b = tmp_path / "public", tmp_path / "next"
    write_run(a, 31415)
    write_run(b, 42)
    path = next(b.glob("*/*__b4.json"))
    data = json.loads(path.read_text())
    data["agent_name"] = "FigureAdapter"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metadata"):
        asi_transfer.audit_transfer(a, b)
    data["provenance"]["agent"]["config"]["collect_declared_figures"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Different figure"):
        asi_transfer.audit_transfer(a, b)


def test_partial_diagnostics_keep_duplicate_names_and_distinguish_missing_from_zero(tmp_path):
    a, b = tmp_path / "public", tmp_path / "next"
    write_run(a, 31415)
    write_run(b, 42)
    path = a / "local_score_seed31415.json"
    report = json.loads(path.read_text())
    row, = report["results"]
    judge = dict(scorer_name="multimodal:judge", score=0, max_score=10, passed=False)
    row.update(hard_gates_passed=True, score_results=[
        dict(judge, details={"reference": "private"}),
        dict(judge, details={"parts": [{"evaluator_unavailable": True}]}),
        dict(judge, scorer_internal_error=True, score=8),
    ])
    path.write_text(json.dumps(report))
    result = asi_transfer.audit_transfer(a, b, report_incomplete=True)
    pair, = result["pairs"]
    assert pair["public_score"] is pair["public_max"] is None
    assert pair["public_components"] == [
        dict(index=i, scorer_name="multimodal:judge", available=i == 0,
             score=0 if i == 0 else None, max_score=10) for i in range(3)]
    assert "private" not in json.dumps(result)
    assert asi_transfer._component_diagnostics(dict(row, hard_gates_passed=False)) == []


@pytest.mark.parametrize("change", [
    {"score": True}, {"score": None}, {"score": -1}, {"score": 11}, {"max_score": 0},
    {"score": float("nan")}, {"max_score": float("inf")}, {"scorer_name": "x\ny"},
])
def test_component_diagnostics_validate_inputs(change):
    item = {"scorer_name": "numerical:relative_l2", "score": 0, "max_score": 10, **change}
    with pytest.raises(ValueError):
        asi_transfer._component_diagnostics(dict(hard_gates_passed=True, score_results=[item]))


def test_incomplete_judge_still_requires_exact_transfer(tmp_path):
    a, b = tmp_path / "public", tmp_path / "next"
    write_run(a, 31415)
    files = write_run(b, 42)
    path = a / "local_score_seed31415.json"
    report = json.loads(path.read_text())
    report["results"][0]["details"] = {"parts": [{"evaluator_unavailable": True}]}
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="public score"):
        asi_transfer.audit_transfer(a, b)
    result = asi_transfer.audit_transfer(a, b, report_incomplete=True)
    assert result["incomplete_public_tasks"] == ["math.unit"]
    pair, = result["pairs"]
    assert pair["public_score"] is None and pair["public_max"] is None
    assert result["seed42_score"] is None and not result["official"]
    (files / "data.csv").write_text("tampered")
    with pytest.raises(ValueError, match="digest"):
        asi_transfer.audit_transfer(a, b, report_incomplete=True)


def _missing_image_trial(folder, points, *, name="multimodal:vlm_judge", missing=1):
    _trial(folder, script=b"print(3)")
    path = folder / "local_score_seed31415.json"
    report = json.loads(path.read_bytes())
    row, = report["results"]
    scores = [dict(scorer_name="numerical", score=points, max_score=90),
              dict(scorer_name=name, score=0, max_score=5),
              dict(scorer_name=name, score=0, max_score=5)]
    scores[missing]["details"] = {"evaluator_unavailable": True}
    row.update(evaluation_status="evaluation_invalid", scorer_internal_error=True,
               final_score=None, soft_gate_failures=0, score_results=scores)
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("judge", ["multimodal:vlm_judge", "llm_judge"])
def test_missing_judge_is_opt_in_and_never_becomes_a_total(tmp_path, judge):
    a, b, transfer = (tmp_path / name for name in "abt")
    _missing_image_trial(a, 0, name=judge)
    _missing_image_trial(b, 84, name=judge)
    runs = [("a", a), ("b", b)]
    with pytest.raises(ValueError, match="complete"):
        asi_trials.select(runs)
    record = asi_trials.select(runs, allow_missing_judge=True)
    assert record["frozen_method"] == "b"
    assert record["trials"][0]["available_points"] == 0
    assert record["trials"][1]["available_max"] == 95
    assert record["trials"][1]["public_score"] is None
    write_run(transfer, 42, script=b"print(3)")
    pair, = asi_trials.verify(record, runs, transfer)["pairs"]
    assert pair["public_score"] is pair["public_max"] is None
    record["trials"][1]["available_points"] += 1
    with pytest.raises(ValueError, match="changed"):
        asi_trials.verify(record, runs, transfer)


@pytest.mark.parametrize("case", ["mixed", "position", "numeric", "gates", "scale", "failure", "judge", "other"])
def test_missing_judge_rejects_mismatched_evidence(tmp_path, case):
    a, b = tmp_path / "a", tmp_path / "b"
    _missing_image_trial(a, 0)
    if case == "mixed":
        _trial(b)
    else:
        _missing_image_trial(b, 84, missing={"position": 2, "numeric": 0}.get(case, 1))
        path = b / "local_score_seed31415.json"
        report = json.loads(path.read_bytes())
        row, = report["results"]
        if case == "gates":
            row["soft_gate_failures"] = 1
        if case == "scale":
            row["score_divisor"] = 2
        if case in ("judge", "other"):
            row["score_results"][1]["scorer_name"] = "llm_judge" if case == "judge" else "other_judge"
        if case == "failure":
            row["score_results"][1]["details"] = {"scorer_internal_error": True}
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        asi_trials.select([("a", a), ("b", b)], allow_missing_judge=True)


def test_unknown_judge_kind_never_counts_as_an_outage(tmp_path):
    run = tmp_path / "unknown"
    _missing_image_trial(run, 88, name="unknown_judge")
    with pytest.raises(ValueError, match="explicitly unavailable"):
        asi_trials.select([("test", run)], allow_missing_judge=True)
