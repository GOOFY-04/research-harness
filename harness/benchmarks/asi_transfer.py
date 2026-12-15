"""Check frozen ASI direct-LLM programs on two separate seeds, offline."""
import argparse
import json
import re
from pathlib import Path

from harness.benchmarks.asi_direct import verify_run
from harness.benchmarks.feedback import (
    _digest, _evaluator_failed, _load, _number, _scored, _scorer_name,
)


def _program(folder, task, instance, level):
    run = verify_run(folder, task, level)
    if run["instance_id"] != instance:
        raise ValueError("Unexpected ASI seed")
    result = folder / task / f"{instance}__{level}.json"
    meta = json.loads(result.read_text(encoding="utf-8"))
    outputs = result.with_suffix(".outputs")
    stored = meta["agent_output"].get("persisted_outputs") or {}
    if (meta.get("attempt") != 1 or stored.get("dir") != outputs.name
            or outputs.is_symlink() or not outputs.is_dir()):
        raise ValueError("Missing ASI output directory or wrong attempt")
    # Only open local files discovered under the adjacent output tree.
    # Metadata is untrusted. Never follow paths from a score report.
    found = {}
    for path in outputs.rglob("*"):
        if path.is_symlink() or path.resolve() != outputs.resolve() / path.relative_to(outputs):
            raise ValueError("Linked ASI output")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Non-regular ASI output")
        found[path.relative_to(outputs).as_posix()] = (path.stat().st_size, _digest(path))
    expected = stored.get("files", [])
    if (len(found) != len(expected)
            or found != {r["path"]: (r["bytes"], r["sha256"]) for r in expected}):
        raise ValueError("Output digest or file list mismatch")
    scripts = [key for key in found if key.endswith(".py")]
    if len(scripts) != 1 or not re.fullmatch(r"[A-Za-z0-9_]+\.py", scripts[0]):
        raise ValueError("Expected exactly one top-level Python program")
    return run, scripts[0], found


def _check_tasks(folder, expected):
    tasks = {p.name for p in folder.iterdir() if p.is_dir() and p.name != "instances"}
    if tasks != expected.keys():
        raise ValueError("Task coverage differs between the report and runs")
    for task, stem in expected.items():
        directory = folder / task
        if directory.is_symlink() or directory.resolve() != folder.resolve() / task:
            raise ValueError("Linked task directory")
        rows = list(directory.glob("*__b[1-4].json"))
        if len(rows) != 1 or rows[0].stem != stem:
            raise ValueError("Require one matching prompt level per task")


def _component_diagnostics(row):
    """Preserve repeated scorer names, with no subtotal or inferred task score."""
    if row.get("hard_gates_passed") is not True:
        return []
    components = row.get("score_results", [])
    if not isinstance(components, list):
        raise ValueError("Invalid component list")
    diagnostics = []
    for index, item in enumerate(components):
        if not isinstance(item, dict):
            raise ValueError("Invalid score component")
        maximum, score = item.get("max_score"), item.get("score")
        available = not _evaluator_failed(item)
        if (not _number(maximum) or maximum <= 0
                or ((available or score is not None) and
                    (not _number(score) or not 0 <= score <= maximum))):
            raise ValueError("Invalid component scores")
        diagnostics.append({"index": index, "scorer_name": _scorer_name(item),
                            "available": available, "score": score if available else None,
                            "max_score": maximum})
    return diagnostics


def audit_transfer(public, candidate, *, report_incomplete=False):
    """Compare both programs and output inventories without inferring a seed42 score.

    By default every public evaluation must be complete. For artifact diagnostics
    only, report_incomplete lists unfinished tasks and withholds both score fields.
    No missing task, broken transfer or malformed score is tolerated.
    """
    report = public / "local_score_seed31415.json"
    if report.is_symlink():
        raise ValueError("Linked ASI score report")
    rows = _load(report)
    if not rows or len(rows) != len({r["task_id"] for r in rows}):
        raise ValueError("Expected one public result per task")
    incomplete = set()
    for row in rows:
        task, level = row["task_id"], row["prompt_level"]
        if (not re.fullmatch(r"[A-Za-z0-9_]+\.[A-Za-z0-9_]+", task)
                or row.get("attempt") != 1
                or row.get("source_result") != f"{task}/{task}__seed31415__{level}.json"):
            raise ValueError("Missing or mismatched public score")
        if not _scored(row):
            if not report_incomplete:
                raise ValueError("Missing or mismatched public score")
            incomplete.add(task)
    for folder, seed in ((public, 31415), (candidate, 42)):
        _check_tasks(folder, {r["task_id"]: f"{r['task_id']}__seed{seed}__{r['prompt_level']}" for r in rows})
    pairs = []
    for row in sorted(rows, key=lambda r: r["task_id"]):
        task, level = row["task_id"], row["prompt_level"]
        a, name, before = _program(public, task, task + "__seed31415", level)
        b, other, after = _program(candidate, task, task + "__seed42", level)
        if a["image_identity"] != b["image_identity"]:
            raise ValueError("Different Docker images")
        if a.get("collect_declared_figures") != b.get("collect_declared_figures"):
            raise ValueError("Different figure collection modes")
        if a.get("collect_declared_artifacts") != b.get("collect_declared_artifacts"):
            raise ValueError("Different artifact collection modes")
        if before.keys() != after.keys() or name != other or before[name] != after[other]:
            raise ValueError("Different program or output contract")
        pairs.append({"task_id": task, "prompt_level": level, "image_identity": a["image_identity"],
                      **({"collect_declared_figures": True} if a.get("collect_declared_figures") else {}),
                      **({"collect_declared_artifacts": True} if a.get("collect_declared_artifacts") else {}),
                      "program": name, "program_sha256": before[name][1], "file_count": len(after),
                      "public_score": None if task in incomplete else row["final_score"],
                      "public_max": None if task in incomplete else row["max_score"]})
        if task in incomplete:
            pairs[-1]["public_components"] = _component_diagnostics(row)
    return {"official": False, "provider_usage": None, "seed42_score": None,
            **({"incomplete_public_tasks": sorted(incomplete)} if report_incomplete else {}),
            "public_report_sha256": _digest(report), "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path, help="Scored seed31415 run directory")
    parser.add_argument("candidate", type=Path, help="Fresh seed42 run directory")
    parser.add_argument("--report-incomplete", action="store_true",
                        help="Verify all transfers while withholding incomplete public scores")
    args = parser.parse_args()
    result = audit_transfer(args.public, args.candidate, report_incomplete=args.report_incomplete)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
