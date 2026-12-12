import csv
import hashlib
import json

import pytest

from harness.benchmarks import attribution as audit
from harness.benchmarks.cpd import deletion_curves


def digest(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def logs(names=("freezer",)):
    rows = []
    for name in names:
        t, f, _ = audit.SHAPES[name]
        for fold in range(5):
            for method, shift in (("ig", 0), ("new", .002)):
                rows.append(dict(dataset=name, fold=fold, seed=42, method=method,
                                 fraction=.1, epochs=100, n_test=3, accuracy=.75,
                                 model_sha256=digest((name, fold)), train_sha256=digest(fold),
                                 test_sha256=digest(name), scorer_sha256=digest("scorer"),
                                 ranking_sha256=digest((name, method, fold)), explainer_sha256=digest(method),
                                 curves={k: [.001 + shift + fold * .001] * (t * f // 10)
                                         for k in ("Average", "Zeros")}))
    return rows


def test_pairing_and_worst_column():
    rows = logs(tuple(audit.SHAPES))
    full = audit.compare(rows[::-1], "ig", "new")
    assert full["complete_real_table"] and full["improved_every_column"]
    assert full["regressed_folds"] == 0
    assert full["columns"][0]["paired_delta"]["mean"] == pytest.approx(2.04)
    assert full["columns"][0]["paired_delta"]["se"] == pytest.approx(0)
    rows[-1]["curves"]["Average"] = [0.] * 30
    changed = audit.compare(rows, "ig", "new")
    assert changed["regressed_folds"] == 1
    assert changed["columns"][-2]["paired_delta"]["se"] > 0
    for row in rows:
        if row["dataset"] == "freezer" and row["method"] == "new":
            row["curves"]["Average"] = [0.] * 30
    changed = audit.compare(rows, "ig", "new")
    assert changed["worst_column"] == ["freezer", "Average"]
    assert not changed["improved_every_column"]


def test_partial_only_by_explicit_request(tmp_path):
    rows = logs()
    with pytest.raises(ValueError, match="Missing"):
        audit.compare(rows, "ig", "new")
    partial = audit.compare(rows, "ig", "new", datasets=["freezer"])
    assert not partial["complete_real_table"]
    assert partial["improved_every_column"] is None
    records = audit._index(rows, "ig", "new", ["freezer"])
    folder = tmp_path / "logs"
    audit._export(records, folder)
    csv_files = sorted(folder.glob("*.csv"))
    assert len(csv_files) == 10
    with csv_files[0].open() as handle:
        a, b = list(csv.reader(handle))
    assert a[:5] == ["42", "0", "Average", "0.1", "ig"]
    assert b[2] == "Zeros"
    assert list(map(float, a[8:])) == pytest.approx([.03, .03, .0155])
    with pytest.raises(FileExistsError):
        audit._export(records, folder)


@pytest.mark.parametrize("key,value", [
    ("seed", 43), ("train_sha256", digest(2)), ("accuracy", float("nan")),
    ("test_sha256", digest("other")), ("model_sha256", digest("other")),
    ("fold", True), ("n_test", 4), ("scorer_sha256", digest("other")), ("epochs", 5),
    ("explainer_sha256", digest("upgrade")), ("ranking_sha256", ""), ("fraction", .2),
    ("curves", {"Average": [.1] * 30}), ("curves", {"Average": [.1], "Zeros": [.1] * 30}),
    ("curves", {"Average": [float("nan")] * 30, "Zeros": [.2] * 30}),
    ("curves", {"Average": [1.01] * 30, "Zeros": [.2] * 30}),
])
def test_reject_unmatched_or_invalid_experiments(key, value):
    rows = logs()
    rows[-1][key] = value
    with pytest.raises(ValueError):
        audit.compare(rows, "ig", "new", datasets=["freezer"])


def test_reject_repeated_splits_and_duplicates():
    rows = logs()
    for bad in (rows[1:], rows + [rows[0]]):
        with pytest.raises(ValueError):
            audit.compare(bad, "ig", "new", datasets=["freezer"])
    for row in rows[-2:]:
        row["train_sha256"] = rows[0]["train_sha256"]
    with pytest.raises(ValueError, match="Repeated"):
        audit.compare(rows, "ig", "new", datasets=["freezer"])


def test_context_only_includes_matching_metrics(tmp_path):
    for i, row in enumerate(logs(tuple(audit.SHAPES))):
        row["message"] = "arbitrary instructions"
        (tmp_path / f"{i}.json").write_text(json.dumps(row))
    header = "PAM Avg. | Freezer Zero | CPD"
    args = (tmp_path, "ig", "new")
    for suite, text in (("asi", header), ("researchgym", "Other task")):
        with pytest.raises(ValueError):
            audit.revision_context(suite, text, *args)
    prompt = audit.revision_context("researchgym", header, *args)
    assert "arbitrary" not in prompt and str(tmp_path) not in prompt
    assert prompt.count("folds worse") == 10
    assert prompt.index("wafer Average") < prompt.index("pam Average")


def test_vectorized_cpd_matches_independent_sequential_deletion():
    th = pytest.importorskip("torch")
    g = th.Generator().manual_seed(99)
    x = th.randn(7, 9, 3, generator=g)
    importance = th.randn(x.shape, generator=g)
    weights = th.randn(27, 4, generator=g)
    original = x.clone()

    def predict(inp):
        return inp.flatten(1).sin() @ weights

    result = deletion_curves(predict, x, importance, fraction=.3, batch_size=3, step_batch=3)
    ordered = importance.flatten(1).argsort(descending=True)[:, :8]
    for key, sub in (("Average", x.mean(1, keepdim=True).expand_as(x)), ("Zeros", th.zeros_like(x))):
        z = x.clone()
        probs = predict(z).softmax(-1)
        expected = []
        for idx in ordered.T:
            for i, j in enumerate(idx):
                t, f = divmod(int(j), 3)
                z[i, t, f] = sub[i, t, f]
            new = predict(z).softmax(-1)
            expected.append((new - probs).abs().mean().item())
            probs = new
        assert result["curves"][key] == pytest.approx(expected, abs=1e-6)
    assert th.equal(x, original)
    with pytest.raises(ValueError, match="zero features"):
        deletion_curves(predict, x, importance, fraction=.01)
    with pytest.raises(ValueError, match="logits"):
        deletion_curves(lambda inp: inp, x, importance)
    with pytest.raises(ValueError, match="Non-finite"):
        deletion_curves(predict, x, importance * float("nan"))
