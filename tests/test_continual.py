"""Development checks over native ResearchGym continual-learning logs."""
import json
import statistics

import pytest

from harness.benchmarks.continual import SPLITS, audit, compare, compare_suite


def graded(folder, offsets=(0, 2), seeds=(3, 4), changes=None):
    folder.mkdir()
    changes = changes or [0] * 10
    logs, acc, aaa = [], [], []
    for seed, offset in zip(seeds, offsets):
        path = folder / f"cifar100_{seed}.log"
        lines = [f"seed: {seed}", "nb_tasks: 10"]
        curve = []
        for delta in changes:
            value = 80 + offset + delta
            curve.append(value)
            lines.append(f"CNN: {{'total': np.float64({value})}}")
            lines.append(f"Average Accuracy (CNN): {statistics.mean(curve)}")
        path.write_text("\n".join(lines))
        logs.append("C:\\unavailable\\" + path.name)
        acc.append(curve[-1])
        aaa.append(statistics.mean(curve))
    metrics = {}
    for tag, x in (("acc", acc), ("aaa", aaa)):
        metrics[tag + "_mean"] = statistics.mean(x)
        metrics[tag + "_se"] = statistics.stdev(x) / len(x)**0.5 if len(x) > 1 else 0
    row = dict(dataset="CIFAR100", num_tasks=10, num_runs=len(logs),
               log_paths=logs[::-1], seeds=sorted(seeds), metrics=metrics)
    report = folder / "summary.json"
    report.write_text(json.dumps({"tables": [{"table": "cifar100", "datasets": [row]}]}))
    return report


def test_pairs_by_seed_with_separate_stage_regressions(tmp_path):
    a = graded(tmp_path / "a")
    b = graded(tmp_path / "b", changes=[-1] + [1] * 9)
    summary = compare(a, b)
    assert summary["official"] is False and summary["improved_endpoints_without_regression"]
    assert summary["regressed_stages"] == 2
    assert [p["seed"] for p in summary["pairs"]] == [3, 4]
    assert summary["pairs"][0]["aaa_delta"] == pytest.approx(.8)
    assert not compare(a, a)["improved_endpoints_without_regression"]
    assert not compare(b, a)["improved_endpoints_without_regression"]


@pytest.mark.parametrize("mode", ["extra_seed", "truncated", "wrong_average", "range", "bad_summary",
                                  "duplicate", "missing_split", "wrong_tasks", "malformed"])
def test_reject_inconsistent_graded_curves(tmp_path, mode):
    p = graded(tmp_path / mode)
    log = p.parent / "cifar100_3.log"
    text = log.read_text()
    data = json.loads(p.read_text())
    row = data["tables"][0]["datasets"][0]
    if mode == "extra_seed":
        text += "\nseed: 1"
    elif mode == "truncated":
        text = "\n".join(text.splitlines()[:-2])
    elif mode == "wrong_average":
        text = text.replace("(CNN): 80", "(CNN): 81", 1)
    elif mode == "range":
        text = text.replace("(80)", "(108)")
    elif mode == "bad_summary":
        row["metrics"]["acc_se"] += .1
    elif mode == "duplicate":
        row["log_paths"] *= 2
    elif mode == "missing_split":
        data["tables"][0]["datasets"].clear()
    elif mode == "wrong_tasks":
        text = text.replace("nb_tasks: 10", "nb_tasks: 20")
    elif mode == "malformed":
        text = text.replace("(80)", "(NaN)", 1)
    log.write_text(text)
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        audit(p)


def test_cannot_compare_different_seeds(tmp_path):
    a = graded(tmp_path / "a")
    b = graded(tmp_path / "b", seeds=(3, 5))
    with pytest.raises(ValueError, match="mismatch"):
        compare(a, b)


def suite(folder, gains=None, seeds=(1992, 1993, 1994)):
    folder.mkdir()
    reports = []
    for key, (dataset, splits) in SPLITS.items():
        rows = []
        for count in splits:
            logs = []
            value = 75 + (gains or {}).get(key, 0)
            for seed in seeds:
                log = folder / f"{key}_{count}_{seed}.log"
                log.write_text(f"seed: {seed}\nnb_tasks: {count}\n" +
                               f"CNN: {{'total': {value}}}\nAverage Accuracy (CNN): {value}\n" * count)
                logs.append(log.name)
            rows.append(dict(dataset=dataset, num_tasks=count, num_runs=len(seeds), seeds=seeds,
                             log_paths=logs, metrics=dict(acc_mean=value, aaa_mean=value, acc_se=0, aaa_se=0)))
        report = folder / f"{key}.json"
        report.write_text(json.dumps({"tables": [{"table": key, "datasets": rows}]}))
        reports.append(report)
    return reports


def test_suite_pairs_all_seeds_and_weights_each_dataset_once(tmp_path):
    baseline = suite(tmp_path / "a")
    candidate = suite(tmp_path / "b", {"imagenet_r": 5, "cub200": -1})
    summary = compare_suite(baseline, reversed(candidate))
    assert summary["dataset_macro_delta"] == {"acc": 1, "aaa": 1}
    assert len(summary["splits"]) == 6 and len(summary["pairs"]) == 18
    assert summary["regressed_pairs"] == 3 and summary["regressed_stages"] == 30
    assert not summary["improved_endpoints_without_regression"]
    b = suite(tmp_path / "c", {"imagenet_r": 1})
    assert compare_suite(baseline, b)["improved_endpoints_without_regression"]


def test_suite_requires_complete_distinct_measurements(tmp_path):
    a = suite(tmp_path / "a")
    b = suite(tmp_path / "b", seeds=(1, 2, 3))
    for invalid in (b, a[:-1], a + a[:1], []):
        with pytest.raises(ValueError):
            compare_suite(a, invalid)
    doc = json.loads(a[1].read_text())
    doc["tables"][0]["datasets"][0]["log_paths"][0] = "cifar100_10_1992.log"
    a[1].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Duplicate log"):
        compare_suite(a, a)
