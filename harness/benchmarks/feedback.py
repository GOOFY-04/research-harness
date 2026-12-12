"""Carry a scored development candidate into a fresh, matching public ASI run."""
import hashlib
import json
import math
import re
from pathlib import Path

from harness.core.io import safe_path


def _load(report):
    data = json.loads(report.read_text(encoding="utf-8"))
    if (data.get("repo") != "seed31415" or data.get("official") is not False
            or data.get("score_scope") != "public_local" or data.get("schema_version") != 2):
        raise ValueError("Expected a public ASI seed31415 development score report (schema v2)")
    rows = data["results"]
    if not isinstance(rows, list) or data.get("instance_count") != len(rows):
        raise ValueError("Incomplete development score report")
    for row in rows:
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", row["task_id"])
                or row["instance_id"] != row["task_id"] + "__seed31415"
                or row["prompt_level"] not in ("b1", "b2", "b3", "b4")):
            raise ValueError("Invalid seed31415 instance or prompt level")
    return rows


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _evaluator_failed(value):
    """Custom scorers can bury an unavailable judge under a completed parent."""
    if isinstance(value, list):
        return any(_evaluator_failed(item) for item in value)
    if not isinstance(value, dict):
        return False
    if (value.get("scorer_internal_error") is True or value.get("evaluator_unavailable") is True
            or value.get("evaluator_status") == "unavailable"
            or value.get("failure_kind") == "evaluator_unavailable"):
        return True
    return any(_evaluator_failed(item) for item in value.values() if isinstance(item, (dict, list)))


def _scored(row):
    if (row.get("evaluation_status") != "completed" or row.get("scorer_internal_error") is not False
            or _evaluator_failed(row)):
        return False
    score, total = row.get("final_score"), row.get("max_score")
    if not all(_number(x) for x in (score, total)):
        raise ValueError("Invalid development scores")
    if not 0 <= score <= total or total <= 0:
        raise ValueError("Development score outside valid range")
    return True


def _inputs(root):
    """Fingerprint only the visible inputs. Never traverse an instance's reference tree."""
    files = {}
    data = root / "data"
    if data.is_symlink():
        raise ValueError("Refusing linked development inputs")
    for path in data.rglob("*"):
        if path.is_symlink():
            raise ValueError("Refusing linked development inputs")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[path.relative_to(data).as_posix()] = digest.hexdigest()
    return files


def _score_lines(component):
    if not all(_number(component[k]) for k in ("score", "max_score")):
        raise ValueError("Invalid component scores")
    name = component["scorer_name"]
    if not re.fullmatch(r"[\w. -]{1,100}", name):
        raise ValueError("Invalid scorer name")
    yield f"{name}: {component['score']} / {component['max_score']}"
    details = component.get("details")
    if not isinstance(details, dict):
        return
    # Some scorers wrap every channel in a single custom component. Expose
    # just the aggregate points, never raw labels, per-record data or messages.
    for label, value in details.items():
        if not re.fullmatch(r"[\w.-]{1,80}", label):
            continue
        if isinstance(value, dict) and _number(value.get("score")):
            yield f"{label}: score {value['score']}"
        elif label.endswith("_score") and _number(value):
            yield f"{label}: {value} points"
    for key in ("channel_scores_raw_100", "dimensions"):
        scores = details.get(key)
        if not isinstance(scores, dict):
            continue
        for label, value in scores.items():
            if not re.fullmatch(r"[\w.-]{1,80}", label):
                continue
            if key == "dimensions":
                if isinstance(value, dict) and all(_number(value.get(k)) for k in ("score", "weight")):
                    yield f"{label}: score {value['score']}, weight {value['weight']}"
            elif _number(value):
                yield f"{label}: {value} points"


def compare(baseline, candidate):
    """Pair like-for-like public attempts. Never drop failed rows to declare a win."""
    def index(path):
        rows = {}
        for row in _load(path):
            key = row["instance_id"], row["prompt_level"], row["attempt"]
            if key in rows:
                raise ValueError("Duplicate development attempt")
            rows[key] = row
        return rows

    before, after = index(baseline), index(candidate)
    pairs, excluded = [], []
    for key in sorted(before.keys() | after.keys()):
        a, b = before.get(key), after.get(key)
        record = dict(zip(("instance_id", "prompt_level", "attempt"), key))
        if not a or not b:
            excluded.append({**record, "reason": "unmatched"})
        elif not _scored(a) or not _scored(b):
            excluded.append({**record, "reason": "unscored"})
        elif a["max_score"] != b["max_score"]:
            excluded.append({**record, "reason": "different scales"})
        else:
            pairs.append({**record, "before": a["final_score"], "after": b["final_score"],
                          "max_score": a["max_score"], "delta": b["final_score"] - a["final_score"]})
    complete = bool(pairs) and not excluded
    delta = sum(p["delta"] for p in pairs) if complete else None
    return {"repo": "seed31415", "official": False, "pairs": pairs, "excluded": excluded,
            "total_delta": delta,
            "improved_without_regression": complete and delta > 0 and all(p["delta"] >= 0 for p in pairs)}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compare ASI public development reports")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2, allow_nan=False))


def revision_context(workspace: Path, report: Path, instances: Path):
    """Only expose prior source and numeric scores, never evaluator messages or references."""
    info = json.loads(safe_path(workspace, "task_info.json").read_text(encoding="utf-8"))
    level = info["prompt_level"]
    matches = []
    for row in _load(report):
        alias = "task_" + hashlib.sha256(row["task_id"].encode()).hexdigest()[:12]
        if alias == info["task_id"] and row["prompt_level"] == level and _scored(row):
            matches.append(row)
    if len(matches) != 1:
        raise ValueError("Expected a single scored development attempt at the same prompt level")
    row = matches[0]
    instance = row["instance_id"]
    previous = safe_path(instances, instance)
    prompt = safe_path(previous, f"prompt_{level}.md").read_text(encoding="utf-8")
    current = safe_path(workspace, "prompt.md").read_text(encoding="utf-8")
    if prompt.strip() != current.strip():
        raise ValueError("Development prompt mismatch")
    if _inputs(workspace) != _inputs(previous):
        raise ValueError("Development input data mismatch")
    expected = f"{row['task_id']}/{instance}__{level}.json"
    if row["source_result"] != expected:
        raise ValueError("Mismatched score source")
    outputs = safe_path(report.parent, row["source_result"]).with_suffix(".outputs")
    if (not outputs.is_dir() or outputs.is_symlink()
            or not outputs.resolve().is_relative_to(report.parent.resolve())):
        raise ValueError("Unsafe previous output path")
    parts = [f"Public development score: {row['final_score']} / {row['max_score']}."]
    for component in row["score_results"]:
        parts.extend(_score_lines(component))
    for entry in info["expected_outputs"]:
        name = entry["name"]
        path = safe_path(outputs, name)
        if name.endswith(".py") and path.is_file() and path.stat().st_size <= 60000:
            parts.append(f"Earlier candidate {name}:\n{path.read_text(encoding='utf-8')}")
    parts.append("Keep successful behavior. Address the weakest component through a real algorithmic "
                 "change and run independent correctness and performance checks before finishing.")
    return "\n".join(parts)


if __name__ == "__main__":
    main()
