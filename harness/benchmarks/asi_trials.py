"""Freeze a single-task ASI development choice before acquiring the transfer input."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from . import asi_transfer, feedback


def _fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _local(root, name, *, directory=False):
    path = root / name
    if (path.is_symlink() or path.resolve() != path or
            not (path.is_dir() if directory else path.is_file())):
        raise ValueError("Missing or linked ASI trial input")
    return path


def _trial(folder):
    """Inspect only a scored public run and the inputs visible to its solver."""
    folder = folder.resolve(strict=True)
    report = _local(folder, "local_score_seed31415.json")
    rows = feedback._load(report)
    if len(rows) != 1:
        raise ValueError("Expected a single task per trial")
    row = rows[0]
    task, level, instance = row["task_id"], row["prompt_level"], row["instance_id"]
    filename = f"{task}/{instance}__{level}.json"
    if (not re.fullmatch(r"[A-Za-z0-9_]+\.[A-Za-z0-9_]+", task)
            or row.get("hard_gates_passed") is not True or type(row.get("attempt")) is not int
            or row["attempt"] != 1 or row.get("source_result") != filename or not feedback._scored(row)):
        raise ValueError("A complete, scored, single-attempt public trial is required")
    result = _local(folder, filename)
    asi_transfer._check_tasks(folder, {task: f"{instance}__{level}"})
    descriptor, program, files = asi_transfer._program(folder, task, instance, level)
    metadata = json.loads(_local(folder, "run_metadata.json").read_bytes())
    version = metadata["task_versions"][task]
    if not all(isinstance(v, str) and v for v in (metadata["framework_version"], version)):
        raise ValueError("Missing ASI version")
    workspace = _local(folder, f"instances/_workspaces/{instance}/workspace_{level}", directory=True)
    prompt = _local(workspace, "prompt.md")
    inputs = feedback._inputs(workspace)
    if not inputs or not prompt.stat().st_size:
        raise ValueError("Expected visible ASI instance data and prompt")
    components = asi_transfer._component_diagnostics(row)
    if not components or any(not item["available"] for item in components):
        raise ValueError("Missing trial score components")
    divisor = row.get("score_divisor", 1.)
    if not feedback._number(divisor) or divisor <= 0:
        raise ValueError("Invalid score divisor")
    identity = {
        "task_id": task, "level": level, "instance_id": instance,
        "framework_version": metadata["framework_version"], "task_version": version,
        "image_identity": descriptor["image_identity"],
        "prompt_sha256": feedback._digest(prompt), "visible_data_sha256": _fingerprint(inputs),
        "program": program, "file_names": sorted(files),
        "collection": [key for key in ("collect_declared_artifacts", "collect_declared_figures")
                       if descriptor.get(key)],
        "scale": row["max_score"], "divisor": divisor,
        "components": [[v["scorer_name"], v["max_score"]] for v in components],
    }
    return identity, {
        "public_score": row["final_score"], "program_sha256": files[program][1],
        "outputs_sha256": _fingerprint(files), "report_sha256": feedback._digest(report),
        "result_sha256": feedback._digest(result), "components": components,
    }


def select(runs):
    """Choose the highest native total. The caller's order breaks exact ties."""
    identity, trials = None, []
    seen = set()
    for label, folder in runs:
        if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", label) or label in seen:
            raise ValueError("Use distinct plain trial names")
        seen.add(label)
        current, row = _trial(Path(folder))
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError("Trial inputs, version, sandbox, output contract or scoring scale differ")
        trials.append({"method": label, **row})
    if not trials:
        raise ValueError("No development trials")
    selected = max(trials, key=lambda trial: trial["public_score"])
    return {
        "official": False, "seed42_score": None, "scope": "ASI public local development",
        "identity": identity, "trials": trials, "frozen_method": selected["method"],
        "selection": "highest complete native development total, first supplied trial on ties",
    }


def verify(record, runs, candidate):
    """Check every original trial again before comparing the chosen transfer."""
    runs = list(runs)
    if _fingerprint(select(runs)) != _fingerprint(record):
        raise ValueError("Development evidence or selection order changed")
    folder = dict(runs)[record["frozen_method"]]
    report = asi_transfer.audit_transfer(Path(folder), Path(candidate))
    report["selection_sha256"] = _fingerprint(record)
    report["frozen_method"] = record["frozen_method"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="A new record, or the original when checking a transfer")
    parser.add_argument("--trial", action="append", required=True, nargs=2, metavar=("LABEL", "RUN"))
    parser.add_argument("--transfer", type=Path, help="Unscored seed42 run using the selected program")
    args = parser.parse_args()
    if args.transfer is None:
        result = select(args.trial)
        with args.record.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    else:
        result = verify(json.loads(args.record.read_bytes()), args.trial, args.transfer)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
