import json
from pathlib import Path
import sys
from types import SimpleNamespace

from harness.benchmarks import asi_score


def test_scorer_uses_an_isolated_report_directory(tmp_path, monkeypatch):
    results, instances, tasks = (tmp_path / part for part in ("results", "inputs", "tasks"))
    for folder in (results, instances, tasks):
        folder.mkdir()
    package = tmp_path / "asibench" / "ai4sci_bench" / "__init__.py"
    monkeypatch.setattr(sys, "argv", [
        "asi_score", "--results-dir", str(results), "--instances-dir", str(instances),
        "--tasks-dir", str(tasks), "--parallel", "2",
    ])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(asi_score.shutil, "which", lambda _: "/usr/bin/bwrap")
    monkeypatch.setattr(asi_score.importlib.util, "find_spec", lambda _: SimpleNamespace(origin=str(package)))
    report = {
        "repo": "seed31415", "official": False, "score_scope": "public_local", "schema_version": 2,
        "instance_count": 1,
        "results": [{
            "task_id": "math.demo", "instance_id": "math.demo__seed31415", "prompt_level": "b4",
            "evaluation_status": "evaluation_invalid", "scorer_internal_error": True,
        }],
    }

    def launch(command):
        assert "--unshare-net" in command and "--clearenv" in command
        run = command.index("/run-results")
        assert command[run-2:run] == ["--ro-bind", str(results)]
        assert command[command.index("score")+1:][:2] == ["--repo", "seed31415"]
        write_mount = command.index("--bind")
        assert command[write_mount+2] == "/score-output"
        Path(command[write_mount+1], asi_score.REPORT).write_text(json.dumps(report), encoding="utf-8")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(asi_score.subprocess, "run", launch)
    assert asi_score.main() == 1
    assert json.loads((results / asi_score.REPORT).read_text(encoding="utf-8")) == report


def test_scorer_binds_only_named_cache_read_only(tmp_path, monkeypatch):
    import pytest
    root = tmp_path / "upstream"
    key = "1234567890abcdef"
    env = tmp_path / "cache" / key
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").touch()
    (env / "pyvenv.cfg").touch()
    meta = env / "task_env.json"
    meta.write_text('{"cache_key":"wrong"}')
    with pytest.raises(ValueError, match="mismatch"):
        asi_score.cached_environment(env, root)
    meta.write_text(json.dumps({"cache_key": key}))
    with pytest.raises(ValueError, match="mount point"):
        asi_score.cached_environment(env, root)
    target = root / ".ai4sci-bench" / "task-envs" / key
    target.mkdir(parents=True)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(asi_score.shutil, "which", lambda name: "bwrap")
    package = root / "ai4sci_bench/__init__.py"
    monkeypatch.setattr(asi_score.importlib.util, "find_spec", lambda _: SimpleNamespace(origin=package))
    args = (tmp_path, tmp_path, tmp_path, tmp_path, 1)
    assert str(env) not in asi_score.sandbox_command(*args)
    cmd = asi_score.sandbox_command(*args, task_env=env)
    pos = cmd.index(str(env))
    assert cmd[pos-1:pos+2] == ["--ro-bind", str(env), str(target)]
    assert "--unshare-net" in cmd and str(env.parent) not in cmd
    (env / "bin/python").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        asi_score.cached_environment(env, root)
