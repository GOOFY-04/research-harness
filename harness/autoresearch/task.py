"""The operator owns the evaluation command, cases and metric contract."""
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import yaml

from harness.core.io import safe_path
from harness.tools.process import run_command
from harness.tools.validation import metric_constraint_errors, validate_metric_constraints


def fingerprint(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def string_list(value, label):
    if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
        raise ValueError(f"{label} must be a list of nonempty strings")
    return value


@dataclass
class Task:
    root: Path
    name: str
    description: str
    command: list
    metric: str
    direction: str
    constraints: dict
    tolerance: float
    cases: dict
    space: dict
    baseline: dict
    timeout: float
    identity: str

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("Task must be a YAML mapping")
        for key in ("name", "description", "metric"):
            if not isinstance(spec.get(key), str) or not spec[key].strip():
                raise ValueError(f"Task requires {key}")
        direction = spec.get("direction")
        if direction not in ("maximize", "minimize"):
            raise ValueError("direction must be maximize or minimize")
        cases = spec.get("cases")
        if (not isinstance(cases, dict) or not cases.get("development")
                or set(cases) - {"development", "validation", "holdout"}):
            raise ValueError("Declare development cases and optional validation/holdout case lists")
        cases = {"validation": [], "holdout": [], **cases}
        case_ids = []
        for split, ids in cases.items():
            string_list(ids, split)
            if any("." in item or item.startswith("-") for item in ids):
                raise ValueError(f"Invalid case IDs for {split}")
            case_ids.extend(ids)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("Case IDs must be unique across splits")
        space = spec.get("parameters", {})
        if not isinstance(space, dict):
            raise ValueError("parameters must map names to discrete choices")
        for key, choices in space.items():
            if (not isinstance(key, str) or not key or not isinstance(choices, list) or not choices
                    or any(type(v) not in (int, float, bool, str) or
                           (type(v) is float and not math.isfinite(v)) for v in choices)
                    or len({fingerprint(v) for v in choices}) != len(choices)):
                raise ValueError(f"Invalid parameter choices for {key}")
        raw_command = string_list(spec.get("evaluator"), "evaluator")
        if not raw_command:
            raise ValueError("evaluator needs a command")
        # Local evaluator sources and explicit supporting inputs bind a run to its contract.
        inputs = set(string_list(spec.get("inputs", []), "inputs"))
        for arg in raw_command:
            if not Path(arg).is_absolute() and (path.parent / arg).is_file():
                inputs.add(arg)
        sources = string_list(spec.get("editable_files", []), "editable_files")
        files = {name: safe_path(path.parent, name).read_text(encoding="utf-8") for name in sources}
        if set(files) & inputs:
            raise ValueError("Evaluator inputs and editable files overlap")
        if not space and not files:
            raise ValueError("Task needs editable files or parameter choices")
        deps = {name: hashlib.sha256(safe_path(path.parent, name).read_bytes()).hexdigest()
                for name in sorted(inputs)}
        command = [sys.executable if part == "{python}" else part for part in raw_command]
        timeout = spec.get("evaluation_seconds", 120)
        tolerance = spec.get("max_case_regression", 0)
        for value in (timeout, tolerance):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Evaluation timeout and regression tolerance must be finite")
        if timeout <= 0 or tolerance < 0:
            raise ValueError("Invalid evaluation timeout or regression tolerance")
        baseline = {"parameters": spec.get("baseline", {}), "files": files}
        contract = fingerprint({"spec": spec, "inputs": deps, "baseline": baseline})
        task = cls(path.parent, spec["name"], spec["description"], command, spec["metric"],
                   direction, validate_metric_constraints(spec.get("constraints")), tolerance,
                   cases, space, baseline, timeout, contract)
        task.validate(baseline)
        return task

    def validate(self, candidate):
        if not isinstance(candidate, dict) or set(candidate) != {"parameters", "files"}:
            raise ValueError("A candidate must have parameters and files")
        params, files = candidate["parameters"], candidate["files"]
        if not isinstance(params, dict) or set(params) != set(self.space):
            raise ValueError("Candidate parameter names differ from the task")
        for key, value in params.items():
            if not any(type(value) is type(choice) and value == choice for choice in self.space[key]):
                raise ValueError(f"Unknown choice for {key}")
        if (not isinstance(files, dict) or set(files) != set(self.baseline["files"])
                or not all(isinstance(body, str) for body in files.values())):
            raise ValueError("Candidate can only replace declared source files")

    def utility(self, score):
        return score if self.direction == "maximize" else -score

    def measure(self, candidate_path, split, limit, run_dir):
        ids = self.cases[split]
        command = [*self.command, "--candidate", str(candidate_path), "--cases", *ids]
        run = run_command(command, self.root, min(limit, self.timeout), log_dir=run_dir / "logs")
        errors = list(run["metric_capture_errors"])
        if not run["success"]:
            errors.append("evaluator timed out" if run["timed_out"] else
                          f"evaluator exited {run['returncode']}: {run['stderr'][-1000:]}")
        result = self.summarize(split, run["emitted_metrics"], errors)
        logs = run["logs"]
        for record in logs.values():
            record["path"] = Path(record["path"]).relative_to(run_dir).as_posix()
        return {**result, "logs": logs, "returncode": run["returncode"], "timed_out": run["timed_out"]}

    def summarize(self, split, metrics, errors):
        scores, violations, observations = {}, [], {}
        for case in self.cases[split]:
            required = {self.metric, *self.constraints}
            values = {key: metrics[f"{case}.{key}"] for key in sorted(required)
                      if f"{case}.{key}" in metrics}
            observations[case] = values
            missing = required - values.keys()
            if missing:
                errors.append(f"{case}: missing {sorted(missing)}")
                continue
            scores[case] = values[self.metric]
            violations.extend(f"{case}: {msg}" for msg in metric_constraint_errors(values, self.constraints))
        return {"score": fmean(scores.values()) if not errors else None, "scores": scores,
                "metrics": observations, "violations": violations, "errors": errors}
