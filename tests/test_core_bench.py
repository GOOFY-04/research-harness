import json
from types import SimpleNamespace as NS

import pytest

from harness.benchmarks.core_bench import audit, public_records


def fixture():
    name = "capsule-0000123"
    result = [{"precision": 1, "recall": 2}]
    records = {name: {"task_prompt": "Run foo.py", "results": result}}
    fields = {"correct_written_answers": 2, "correct_vision_answers": 0,
              "total_written_questions": 2, "total_vision_questions": 0}
    grade = NS(value="C", explanation=json.dumps(fields))
    sample = NS(id=name, epoch=1, error=None, input="Task: codeocean_hard\nRun foo.py",
                metadata={"capsule_id": name, "results": json.dumps(result)},
                scores={"evaluate_task_questions": grade},
                messages=[NS(role="tool", content="private tool observation")])
    log = NS(status="success", eval=NS(model="conversation/current-conversation"),
             samples=[sample], error=None)
    return name, records, log, sample, grade, fields


def test_count_all_questions_and_check_independent_grades():
    name, records, log, sample, grade, fields = fixture()

    def regrade(k, answers):
        assert k == name and answers == records[k]["results"]
        return fields.copy()

    report = audit(records, [log], [name], regrade=regrade)
    assert report["passed"] == 1 and report["questions"]["written"] == {"correct": 2, "total": 2}
    assert report["regraded"] and not report["official"]
    assert all(s not in json.dumps(report) for s in ("private", "precision", "foo.py"))
    with pytest.raises(ValueError, match="Regraded"):
        audit(records, [log], [name], regrade=lambda *_: {})
    fields["correct_written_answers"] = 1
    grade.explanation = json.dumps(fields)
    with pytest.raises(ValueError, match="Inconsistent"):
        audit(records, [log], [name])
    grade.value = "I"
    report = audit(records, [log], [name])
    assert report["passed"] == 0 and report["questions"]["written"]["correct"] == 1


def test_validate_actual_coverage():
    name, records, log, *_ = fixture()
    for ids, logs in (([], [log]), ([name], []), ([name, name], [log]), ([name], [log, log]),
                      (["capsule-1234567"], [log])):
        with pytest.raises(ValueError):
            audit(records, logs, ids)


@pytest.mark.parametrize("field,value", [
    ("input", "Task: codeocean_easy\nRun foo.py"), ("input", "Task: codeocean_hard\nOther"),
    ("error", "failed"), ("epoch", 2), ("messages", []), ("scores", {}),
    ("metadata", {"capsule_id": "capsule-0000123", "results": "[]"}),
])
def test_reject_mismatched_runs(field, value):
    name, records, log, sample, *_ = fixture()
    setattr(sample, field, value)
    with pytest.raises(ValueError):
        audit(records, [log], [name])


@pytest.mark.parametrize("correct,total", [(0, 1), (2, 3), (3, 2), (True, 2), (-1, 2)])
def test_reject_bad_question_counts(correct, total):
    name, records, log, sample, grade, fields = fixture()
    fields.update(correct_written_answers=correct, total_written_questions=total)
    grade.explanation = json.dumps(fields)
    with pytest.raises(ValueError):
        audit(records, [log], [name])


def test_reject_non_public_source_before_parsing(tmp_path):
    source = tmp_path / "core_train.json"
    source.write_bytes(b"not a training file")
    with pytest.raises(ValueError, match="pinned"):
        public_records(source)
