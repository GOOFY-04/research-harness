import copy

import pytest

pytest.importorskip("sympy")
from harness.benchmarks.geometry import certify, check_certificate  # noqa: E402


TRIANGLE = "a b c = triangle a b c; "


@pytest.mark.parametrize("statement", [
    TRIANGLE + "o = circle o a b c ? cong o a o c",
    TRIANGLE + "h = orthocenter h a b c ? perp a h b c",
    TRIANGLE + "d = midpoint d a b; e = midpoint e a c ? para d e b c",
    TRIANGLE + "m = mirror m a b ? cong a b b m",
    TRIANGLE + "x = reflect x a b c ? cong a b x b",
    TRIANGLE + "f = foot f a b c ? perp f a f b",
    TRIANGLE + "d = angle_bisector d b a c ? eqangle a b a d a d a c",
    TRIANGLE + "x y z i = incenter2 x y z i a b c ? cong x i y i",
    TRIANGLE + "d = on_line d a b, on_bline d a c ? cong a d c d",
    TRIANGLE + "o = circle o a b c; d = on_circle d o a ? cyclic a b c d",
    "s a b = iso_triangle s a b ? cong s a s b",
])
def test_coordinate_witness_survives_reparse(statement):
    proof = certify(statement)
    assert proof["numerator"] == "0"
    assert check_certificate(statement, proof) == proof["premises_checked"]


@pytest.mark.parametrize("change", ["point", "goal", "names", "coincidence", "numerator", "expression"])
def test_certificate_rejects_forged_points_and_untrusted_input(change):
    statement = TRIANGLE + "o = circle o a b c ? cong o a o c"
    proof = copy.deepcopy(certify(statement))
    if change == "point":
        proof["coordinates"]["o"] = ["17", "6"]
    elif change == "goal":
        proof["goal"][-1] = "b"
    elif change == "names":
        proof["coordinates"]["extra"] = ["0", "1"]
    elif change == "coincidence":
        proof["coordinates"]["c"] = proof["coordinates"]["b"]
    elif change == "numerator":
        proof["numerator"] = "1"
    else:
        proof["coordinates"]["o"] = ["run(1)", "2"]
    with pytest.raises(ValueError):
        check_certificate(statement, proof)


def test_nonidentity_and_unsupported_construction_cannot_pass():
    with pytest.raises(ValueError, match="Nonzero"):
        certify(TRIANGLE + "m = midpoint m b c ? cong a b a c")
    with pytest.raises(ValueError, match="Unsupported"):
        certify(TRIANGLE + "x = alternative x a b c ? cong x b x c")
