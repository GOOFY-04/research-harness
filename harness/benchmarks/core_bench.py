"""Audit local Inspect runs of AstaBench CORE-Bench Hard on the public train split."""
import argparse
import hashlib
import json
import re
from pathlib import Path

# This is the 45-capsule, unencrypted public dataset used for development.
# Pin the bytes so a local file with test labels cannot be loaded by mistake.
PUBLIC_TRAIN_SHA256 = "3df47f1b3fa1cb60045018eb1a0f1ad4ecf6a53f72318c845a879ce0313b0730"
TYPES = ("written", "vision")


def public_records(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PUBLIC_TRAIN_SHA256:
        raise ValueError("Expected the pinned siegelz/core-bench core_train.json")
    return {r["capsule_id"]: r for r in json.loads(raw)}


def _counts(fields, size):
    counts = {}
    for kind in TYPES:
        good = fields[f"correct_{kind}_answers"]
        total = fields[f"total_{kind}_questions"]
        if type(good) is not int or type(total) is not int or not 0 <= good <= total:
            raise ValueError("Invalid question counts")
        counts[kind] = {"correct": good, "total": total}
    if not size or sum(c["total"] for c in counts.values()) != size:
        raise ValueError("Question count does not match the public capsule")
    return counts


def audit(records, logs, capsule_ids, *, regrade=None):
    """Require a declared sample set. Return only aggregate values and public IDs.

    regrade, if provided, must take the capsule ID and the complete list of
    public reference runs and return the native evaluate_results dictionary.
    """
    ids = list(capsule_ids)
    if (not ids or len(ids) != len(set(ids)) or
            any(not re.fullmatch(r"capsule-\d{7}", k) or k not in records for k in ids)):
        raise ValueError("Declare distinct public training capsule IDs")
    rows = {}
    models = set()
    for log in logs:
        if log.status != "success" or not log.samples or log.error:
            raise ValueError("Incomplete Inspect log")
        models.add(log.eval.model)
        for sample in log.samples:
            k = sample.id
            if k not in ids or k in rows or sample.error or sample.epoch != 1:
                raise ValueError("Unexpected, duplicated or failed sample")
            record = records[k]
            prompt = sample.input
            if (not isinstance(prompt, str) or not prompt.startswith("Task: codeocean_hard\n")
                    or record["task_prompt"] not in prompt or sample.metadata["capsule_id"] != k
                    or json.loads(sample.metadata["results"]) != record["results"]):
                raise ValueError("Hard prompt or public scorer metadata mismatch")
            if not any(getattr(m, "role", None) == "tool" for m in sample.messages):
                raise ValueError("No tool observations in the reproduction log")
            if set(sample.scores or {}) != {"evaluate_task_questions"}:
                raise ValueError("Expected the native CORE-Bench scorer")
            score = sample.scores["evaluate_task_questions"]
            fields = json.loads(score.explanation)
            counts = _counts(fields, len(record["results"][0]))
            passed = all(c["correct"] == c["total"] for c in counts.values())
            if score.value != ("C" if passed else "I"):
                raise ValueError("Inconsistent question and capsule grades")
            if regrade is not None and regrade(k, record["results"]) != fields:
                raise ValueError("Regraded report does not match the original log")
            rows[k] = {"capsule_id": k, "passed": passed, **counts}
    if set(ids) != rows.keys() or len(models) != 1:
        raise ValueError("Missing capsules or mixed Inspect models")
    return {
        "scope": "core-bench-public-train-hard", "official": False,
        "model": models.pop(), "regraded": regrade is not None,
        "capsules": len(rows), "available": len(records),
        "passed": sum(row["passed"] for row in rows.values()),
        "questions": {kind: {key: sum(row[kind][key] for row in rows.values())
                             for key in ("correct", "total")} for kind in TYPES},
        "samples": [rows[k] for k in sorted(rows)],
    }


def audit_logs(train, logs, capsule_ids, *, predictions=None, evaluate_results=None):
    """Load Inspect only in its own environment. Never execute capsule code here."""
    from inspect_ai.log import read_eval_log

    records = public_records(train)
    paths = [Path(path) for path in logs]
    regrade = None
    if predictions is not None:
        if evaluate_results is None:
            from inspect_evals.core_bench.scorer import evaluate_results
        folder = Path(predictions).resolve(strict=True)

        def regrade(k, answers):
            path = folder / (k + ".json")
            if path.resolve() != path or not path.is_file():
                raise ValueError("Expected a regular local report for each selected capsule")
            prediction = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(prediction, dict) or set(prediction) != set(answers[0]):
                raise ValueError("Incomplete or unexpected report fields")
            return evaluate_results(prediction, answers)

    result = audit(records, (read_eval_log(p) for p in paths), capsule_ids, regrade=regrade)
    result["train_sha256"] = PUBLIC_TRAIN_SHA256
    result["logs_sha256"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--capsule", action="append", required=True, help="Expected capsule-XXXXXXX (repeat)")
    parser.add_argument("--predictions", type=Path, help="Also regrade saved capsule-XXXXXXX.json reports")
    args = parser.parse_args()
    result = audit_logs(args.train, args.logs, args.capsule, predictions=args.predictions)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
