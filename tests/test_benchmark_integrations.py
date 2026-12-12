"""Run with the corresponding optional upstream packages in isolated environments."""
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.fixture
def ds():
    pytest.importorskip("inspect_ai")
    pytest.importorskip("inspect_evals.ds1000.ds1000")
    from harness.benchmarks import ds1000
    return ds1000


def test_validation_split_and_exact_prompt(ds, tmp_path):
    wrapper = tmp_path / "astabench/evals/inspect_eval_wrappers"
    wrapper.mkdir(parents=True)
    (wrapper / "ds1000_splits.json").write_text('{"validation_ids": [2]}', encoding="utf-8")
    (wrapper / "ds1000.py").write_text('FORMAT_INSTRUCTIONS = " suffix"\nraise RuntimeError',
                                      encoding="utf-8")
    records = tmp_path / "data.jsonl"
    rows = [json.dumps({"metadata": {"problem_id": i, "library": "pandas",
                                     "perturbation_type": "Origin"},
                        "prompt": "task", "code_context": "private tests",
                        "reference_code": "private answer"}) for i in (1, 2)]
    records.write_text("\n".join(rows), encoding="utf-8")
    sample, = ds.validation_samples(tmp_path, records)
    assert sample.id == 2 and sample.input == "task suffix"
    for bad in ([rows[0]], [rows[1], rows[1]]):
        records.write_text("\n".join(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="Missing or duplicate"):
            ds.validation_samples(tmp_path, records)


def test_development_scores_belong_to_same_completions(ds):
    answers = {"3": {"completion": "a"}, "8": {"completion": "b"}}
    prior = {"official": False, "split": "validation", "answers_sha256": ds.answer_digest(answers),
             "samples": {"3": {"correct": True}, "8": {"correct": False}}}
    assert ds.failed_ids(prior, answers) == {"8"}
    with pytest.raises(ValueError):
        ds.failed_ids(prior, {**answers, "3": {"completion": "different"}})
    with pytest.raises(ValueError):
        ds.failed_ids({**prior, "official": True}, answers)


def validation_attempt(ds, folder, grades):
    folder.mkdir()
    answers = {key: {"prompt_sha256": hashlib.sha256(key.encode()).hexdigest(),
                     "completion": f"{folder.name}/{key}"} for key in grades}
    path = folder / "answers.json"
    path.write_text(json.dumps(answers))
    (folder / "scores.json").write_text(json.dumps({
        "official": False, "split": "validation", "answers_sha256": ds.answer_digest(answers),
        "samples": {key: {"correct": ok} for key, ok in grades.items()}}))
    return path


def test_targeted_validation_preserves_order_and_rechecks_all_samples(ds, tmp_path):
    samples = [SimpleNamespace(id=n, input=str(n)) for n in (7, 2, 4)]
    full = validation_attempt(ds, tmp_path / "first", {"4": False, "2": True, "7": False})
    subset, _, failed, source = ds.validation_plan(samples, full)
    assert [s.id for s in subset] == [7, 4] and failed == {"4", "7"}
    valid = validation_attempt(ds, tmp_path / "fix", {"7": True})
    chosen, answers, retry, origins = ds.validation_plan(samples, full, fixes=valid)
    assert chosen == samples and not retry and origins["replaced"] == 1
    assert answers["7"]["completion"] == "fix/7" and answers["4"]["completion"] == "first/4"
    assert json.loads(full.read_text())["7"]["completion"] == "first/7"
    assert origins["base_answers_sha256"] == source["base_answers_sha256"]
    with pytest.raises(ValueError, match="No failed"):
        ds.validation_plan(samples, valid)


def test_targeted_validation_rejects_incompatible_or_unverified_fixes(ds, tmp_path):
    samples = [SimpleNamespace(id=n, input=str(n)) for n in (7, 8)]
    base = validation_attempt(ds, tmp_path / "first", {"7": True, "8": False})
    for i, grades in enumerate(({"8": False}, {"7": True}, {"9": True})):
        path = validation_attempt(ds, tmp_path / str(i), grades)
        with pytest.raises(ValueError):
            ds.validation_plan(samples, base, fixes=path)
    partial = validation_attempt(ds, tmp_path / "partial", {"8": False})
    with pytest.raises(ValueError, match="complete"):
        ds.validation_plan(samples, partial, fixes=base)
    samples[0].input = "changed"
    with pytest.raises(ValueError, match="prompt"):
        ds.validation_plan(samples, base)


def test_replay_and_revision(ds, monkeypatch):
    state = SimpleNamespace(sample_id=7, input_text="original", metadata={}, messages=[])
    live = AsyncMock(return_value=state)
    monkeypatch.setattr(ds, "research_harness", lambda: live)
    replay = {"7": {"prompt_sha256": hashlib.sha256(b"original").hexdigest(), "completion": "old"}}
    result = asyncio.run(ds.validation_agent(replay)(state, None))
    assert result.output.completion == "old" and state.metadata["replayed"] is True
    live.assert_not_called()
    asyncio.run(ds.validation_agent(replay, {"7"})(state, None))
    live.assert_awaited_once()
    assert state.metadata["replayed"] is False and "old" in state.messages[-1].text
    state.input_text = "changed"
    with pytest.raises(ValueError, match="mismatch"):
        asyncio.run(ds.validation_agent(replay)(state, None))


def test_isolated_execution_and_missing_runtime(ds, monkeypatch):
    monkeypatch.setenv("HARNESS_DS1000_IMAGE", "ds:local")
    process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"ok", b"")))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(ds.asyncio, "create_subprocess_exec", spawn)
    sandbox = asyncio.run(ds.ValidationSandbox.sample_init("task", None, {}))["default"]
    file = "/ds1000/test_5.py"
    with pytest.raises(ValueError):
        asyncio.run(sandbox.write_file("/unexpected/file", "print(1)"))
    asyncio.run(sandbox.write_file(file, "print(1)"))
    with pytest.raises(ValueError):
        asyncio.run(sandbox.exec(["bash", file], cwd="/ds1000"))
    assert asyncio.run(sandbox.exec(["python", file], cwd="/ds1000")).success
    assert {"--pull=never", "--network=none", "--cap-drop=ALL"} <= set(spawn.call_args.args)
    process.communicate.assert_awaited_once_with(b"print(1)")
    process.returncode = 125
    with pytest.raises(RuntimeError, match="environment"):
        asyncio.run(sandbox.exec(["python", file], cwd="/ds1000"))


def test_harbor_agent(tmp_path, monkeypatch):
    pytest.importorskip("harbor.agents.base")
    from harness.benchmarks.harbor import ResearchHarness
    config = Path(__file__).resolve().parents[1] / "configs/conversation.yaml"
    monkeypatch.setenv("HARNESS_CONVERSATION_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="differ"):
        ResearchHarness(logs_dir=tmp_path, config_path=config, model_name="different")
    agent = ResearchHarness(logs_dir=tmp_path, config_path=config, model_name="current-conversation")
    agent.client.create = Mock(side_effect=["```python\nprint('ok')\n```", "FINISH\nchecked"])
    env = SimpleNamespace(exec=AsyncMock(side_effect=[
        SimpleNamespace(return_code=0, stdout="ok", stderr=""),
        SimpleNamespace(return_code=0, stdout="/workspace/submission/result.py")
    ]))
    context = SimpleNamespace(metadata={"preserved": True})
    asyncio.run(agent.run("test", env, context))
    assert env.exec.await_count == 2
    assert context.metadata == {"preserved": True, "model": "current-conversation",
                                "protocol": "conversation", "summary": "FINISH\nchecked"}
