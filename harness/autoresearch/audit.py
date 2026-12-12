"""Replay measured decisions from content-addressed candidates and archived process logs."""
import hashlib
import json
from pathlib import Path

from harness.core.io import file_lock, safe_path
from harness.tools.metrics import capture_metrics
from .runner import check_promotion, read_candidate
from .task import fingerprint


def verify_measurement(task, out, split, recorded, used):
    metrics, errors = {}, []
    for name in ("stdout", "stderr"):
        record = recorded["logs"][name]
        path = safe_path(out, record["path"])
        if path in used:
            raise ValueError(f"Reused log: {path.name}")
        used.add(path)
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            if stream.tell() != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Changed log: {path.name}")
            if name == "stdout":
                metrics, errors = capture_metrics(stream)
    if recorded["returncode"] != 0 or recorded["timed_out"]:
        errors.append("process failed")
    actual = task.summarize(split, metrics, errors)
    if any(actual[key] != recorded[key] for key in ("metrics", "score", "scores", "violations")):
        raise ValueError(f"Cached {split} measurement differs from its log")
    if bool(actual["errors"]) != bool(recorded["errors"]):
        raise ValueError(f"Inconsistent evaluator status on {split}")


def verify_run(task, out):
    out = Path(out).resolve()
    with file_lock(out / ".search.lock"):
        state = json.loads((out / "search.json").read_text(encoding="utf-8"))
        if state.get("task_hash") != task.identity or not state.get("sealed"):
            raise ValueError("Verification needs a sealed run matching this task")
        if state["baseline"] != fingerprint(task.baseline):
            raise ValueError("Baseline differs from the task")
        logs, candidates = set(), set()
        incumbent, anchor = None, None
        gate = "validation" if task.cases["validation"] else "development"
        for index, trial in enumerate(state["trials"]):
            if index != trial["number"] or any(key not in candidates for key in trial["parents"]):
                raise ValueError(f"Invalid trial lineage at {index}")
            key = trial.get("candidate")
            if key is not None:
                task.validate(read_candidate(out, key))
                candidates.add(key)
            if index == 0 and key is not None and key != state["baseline"]:
                raise ValueError("First measured candidate must be the baseline")
            for split in ("development", "validation"):
                if split in trial:
                    if key is None:
                        raise ValueError(f"Missing measured candidate at {index}")
                    verify_measurement(task, out, split, trial[split], logs)
            dev = trial.get("development")
            improved = bool(dev and not dev["violations"] and not dev["errors"] and
                            (incumbent is None or task.utility(dev["score"]) >
                             task.utility(incumbent["development"]["score"])))
            expected = bool(improved and gate in trial and
                            trial["decision"] != "time budget reached" and
                            check_promotion(task, trial[gate], incumbent[gate] if incumbent else None,
                                            anchor) == "accepted")
            if expected != trial["accepted"] or expected != (trial["decision"] == "accepted"):
                raise ValueError(f"Promotion disagrees with the measurements at trial {index}")
            if expected:
                incumbent = trial
                if anchor is None:
                    anchor = trial[gate]
        selected = incumbent["candidate"] if incumbent else None
        if selected != state["incumbent"]:
            raise ValueError("Selected candidate disagrees with the recorded promotions")
        report_path = out / "holdout.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            expected = {"baseline": state["baseline"], "selected": selected}
            if (report["task_hash"] != task.identity or report["candidates"] != expected
                    or set(report["measurements"]) != set(expected.values())):
                raise ValueError("Holdout report refers to different or missing candidates")
            for record in report["measurements"].values():
                verify_measurement(task, out, "holdout", record, logs)
        return {"candidates": len(candidates), "trials": len(state["trials"]), "logs": len(logs),
                "holdout": report_path.is_file(), "selected": selected}
