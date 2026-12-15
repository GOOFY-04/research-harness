import copy

import pytest

pytest.importorskip("sympy")
from harness.benchmarks.geometry import certify, check_certificate  # noqa: E402


TRIANGLE = "a b c = triangle a b c; "


@pytest.mark.parametrize(
    "statement",
    [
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
    ],
)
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


def test_equal_arm_bisector_from_constructed_center():
    proof = certify(
        TRIANGLE + "o = circle o a b c; x = angle_bisector x a o b, on_line x a b ? cong a x b x"
    )
    assert proof["premises_checked"] == 4
    with pytest.raises(ValueError, match="unequal arms"):
        certify(TRIANGLE + "o = midpoint o b c; x = angle_bisector x a o b ? cong a x b x")


def test_tangent_by_squared_radii_and_secant_rejection():
    prefix = (
        "a b = segment a b; c = on_circle c a b; d = parallelogram c a b d; "
        "p = midpoint p a c; q = midpoint q b d; "
    )
    proof = certify(prefix + "t = on_circle t a p, on_circle t b q ? coll a t b")
    assert proof["coordinates"]["t"] == ["1/2", "0"]
    with pytest.raises(ValueError, match="tangency"):
        certify(prefix + "t = on_circle t a p, on_circle t b a ? coll a t b")


def test_cyclic_implicit_endpoints_and_wrong_center():
    setup = TRIANGLE + "h = orthocenter h a b c; m = midpoint m a b; n = midpoint n a c; "
    setup += "".join(
        f"{x} = on_circle {x} {c} h, on_line {x} a {t}; " for x, c, t in zip("pqrs", "mmnn", "bbcc")
    ).rstrip("; ")
    statement = setup + " ? cyclic p q r s"
    proof = certify(statement)
    assert len(proof["diameters"]) == 2 and proof["premises_checked"] == 12
    proof["diameters"][1]["center"] = "m"
    with pytest.raises(ValueError, match="disagree"):
        check_certificate(statement, proof)
    with pytest.raises(ValueError, match="diameter"):
        certify(statement.replace(" n h,", " m h,"))
    with pytest.raises(ValueError, match="products"):
        certify(statement.replace(" n h,", " n b,"))


def test_bisected_arc_with_two_equilateral_vertices():
    setup = (
        "b c = segment b c; o = midpoint o b c; a = on_circle a o b; "
        "d = on_circle d o b, on_bline d a b; "
        "e = on_bline e o a, on_circle e o b; f = on_bline f o a, on_circle f o b ? cong o e e a"
    )
    proof = certify(setup)
    assert "sqrt3" in proof["coordinates"]["e"][0]
    proof["coordinates"]["e"] = ["2*(" + t + ")/2" for t in proof["coordinates"]["f"]]
    with pytest.raises(ValueError, match="Degenerate"):
        check_certificate(setup, proof)


def test_right_triangle_altitude_secants_and_forged_right_angle():
    setup = (
        "c a b = r_triangle c a b; d = foot d c a b; x = on_line x c d; "
        "k = on_line k a x, on_circle k b c; l = on_line l b x, on_circle l a c; "
        "m = on_line m a l, on_line m b k ? cong m k m l"
    )
    proof = certify(setup)
    assert check_certificate(setup, proof) == 9
    proof["coordinates"]["b"][0] = "1"
    with pytest.raises(ValueError, match="r_triangle"):
        check_certificate(setup, proof)
