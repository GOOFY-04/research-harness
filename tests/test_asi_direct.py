import http.client
import json
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from harness.benchmarks import asi_direct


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


def test_local_asi_command_uses_upstream_sandbox_and_does_not_submit(tmp_path, monkeypatch):
    task = "math.unit"
    output = tmp_path / "out"
    source = tmp_path / "public"
    source.mkdir()
    monkeypatch.setenv("HARNESS_CONVERSATION_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("OPENAI_API_KEY", "not-for-local-use")
    monkeypatch.setattr(sys, "argv", ["asi_direct", "--task", task, "--prompt-level", "b4",
                                      "--instances-dir", str(source), "--tasks-dir", str(source),
                                      "--output-dir", str(output)])
    monkeypatch.setattr(asi_direct, "ask", lambda *a: "print(1)")

    def runner(cmd, *, env):
        assert cmd[1:4] == ["-m", "ai4sci_bench.cli", "run"]
        assert cmd[cmd.index("--sandbox") + 1] == "os"
        assert "submit" not in cmd and "--agent-cmd" not in cmd
        assert env["OPENAI_API_KEY"] != "not-for-local-use" and env["OPENAI_API_KEY"] not in str(cmd)
        cfg = json.loads(cmd[cmd.index("--agent-config") + 1])
        assert cfg["api_base"] == env["OPENAI_BASE_URL"]
        assert cfg["network_policy"] == "model-only"
        assert request(cfg["api_base"], env["OPENAI_API_KEY"])[0] == 200
        result(output, task)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(asi_direct.subprocess, "run", runner)
    assert asi_direct.main() == 0
    with pytest.raises(SystemExit):
        asi_direct.main()
