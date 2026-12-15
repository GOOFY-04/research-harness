"""Exact rational coordinate certificates for elementary Euclidean constructions.

The certificate covers the stated parametric family wherever the construction
is defined. Alternative roots and limiting or degenerate configurations require
separate arguments. This does not infer coverage of all geometric branches.
"""

import ast
import operator
import re

from sympy import QQ
from sympy.polys.fields import field


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _mul(a, c):
    return (a[0] * c, a[1] * c)


def _rot(a):
    return (-a[1], a[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return _dot(_rot(a), b)


def _distance(a, b):
    d = _sub(a, b)
    return _dot(d, d)


def _mid(a, b):
    return tuple(c / 2 for c in _add(a, b))


def _bisector(a, b):
    return _mid(a, b), _rot(_sub(b, a))


def _foot(p, a, b):
    d = _sub(b, a)
    return _add(a, _mul(d, _dot(_sub(p, a), d) / _dot(d, d)))


def _reflect(p, a, b):
    return _sub(_mul(_foot(p, a, b), 2), p)


def _meet(first, r):
    a, d = first
    b, e = r
    return _add(a, _mul(d, _cross(_sub(b, a), e) / _cross(d, e)))


def _circle(a, b, c):
    return _meet(_bisector(a, b), _bisector(a, c))


def _orthocenter(a, b, c):
    return _sub(_add(_add(a, b), c), _mul(_circle(a, b, c), 2))


def _angle_line(a, b, c, d, e):
    v = _sub(b, a)
    x, y = _sub(c, d), _sub(e, d)
    return a, _sub(_mul(v, _dot(x, y)), _mul(_rot(v), _cross(x, y)))


def parse_statement(statement):
    """Parse named constructions without evaluating any input expression."""
    setup, goal = statement.strip().split("?")
    operations = []
    for clause in setup.split(";"):
        targets, definition = clause.split("=")
        names = targets.split()
        if not all(re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) for name in names):
            raise ValueError("Expected unannotated names")
        parts = []
        for phrase in definition.split(","):
            op, *args = phrase.split()
            if args[: len(names)] == names:
                args = args[len(names) :]
            parts.append((op, tuple(args)))
        operations.append((tuple(names), tuple(parts)))
    return operations, goal.split()


def _target(goal, points):
    op, *keys = goal
    coords = [points[name] for name in keys]
    if op == "cyclic":
        a, b, c, d = coords
        center = _circle(a, b, c)
        return _distance(center, d) - _distance(center, a)
    if op == "coll":
        a, b, c = coords
        if a == b:
            raise ValueError("Coincident base points")
        return _cross(_sub(a, b), _sub(a, c))
    vectors = [_sub(b, a) for a, b in zip(coords[::2], coords[1::2])]
    if any(not _dot(v, v) for v in vectors):
        raise ValueError("Zero-length goal vector")
    if op == "cong":
        a, b = vectors
        return _dot(a, a) - _dot(b, b)
    if op == "eqangle":
        a, b, c, d = vectors
        return _cross(a, b) * _dot(c, d) - _dot(a, b) * _cross(c, d)
    if op == "eqratio":
        a, b, c, d = vectors
        return _dot(a, a) * _dot(d, d) - _dot(b, b) * _dot(c, c)
    if op == "para":
        return _cross(*vectors)
    if op == "perp":
        return _dot(*vectors)
    raise ValueError("Unsupported goal")


def certify(statement):
    """Return exact coordinates only when the goal numerator vanishes identically."""
    ops, goal = parse_statement(statement)
    ground, u, v, w, z = field("u,v,w,z", QQ)
    if len(ops[0][1]) != 1 or len(ops[0][0]) not in (2, 3):
        raise ValueError("Invalid initial construction")
    zero, one = ground.zero, ground.one
    origin = (zero, zero)
    right = (one, zero)
    vertices = ops[0][0]
    construction = ops[0][1][0][0]
    all_ops = {op for _, parts in ops for op, args in parts}
    values = {}
    description = []
    free = iter([w, z])
    reserved = {}
    if construction == "triangle" and len(vertices) == 3:
        chord = next(
            (
                args
                for names, parts in ops
                if len(parts) == 2 and {c for c, _ in parts} == {"on_circle", "on_bline"}
                for k, args in parts
                if k == "on_bline" and set(args) <= set(vertices)
            ),
            None,
        )
        if all_ops.intersection({"incenter", "incenter2", "excenter2", "angle_bisector"}):
            first, second, last = vertices
            values[first], values[second] = origin, right
            values[last] = _mul((1 - u * u, 2 * u), v / ((u + v) * (1 - u * v)))
            description.append(
                "Normalize the first side to length one. Use u and v as the tangents of the two half angles, positive with uv < 1."
            )
        elif chord:
            a, b = chord
            (c,) = set(vertices) - set(chord)
            values[a], values[b] = (-one, zero), right
            h = (u * u - 1) / (2 * u)
            values[c] = _add(values[a], _mul((one, v), 2 * (1 + h * v) / (1 + v * v)))
            description.append(
                "Put the bisected chord at (-1,0) and (1,0). Its arc midpoint is (0,u), and v is the slope from the left endpoint to the third vertex."
            )
            for names, parts in ops:
                if {c for c, _ in parts} == {"on_circle", "on_bline"} and ("on_bline", chord) in parts:
                    reserved[names[0]] = (zero, u if not reserved else -1 / u)
        else:
            values.update(zip(vertices, (origin, right, (u, v))))
            description.append(
                "Fix the first side from (0,0) to (1,0) and the third vertex at (u,v), v nonzero."
            )
    elif construction == "iso_triangle" and len(vertices) == 3:
        values.update(zip(vertices, (origin, right, ((1 - u * u) / (1 + u * u), 2 * u / (1 + u * u)))))
        description.append("Use the rational unit circle through the two equal-radius vertices.")
    elif construction == "segment" and len(vertices) == 2:
        values.update(zip(vertices, (origin, right)))
        description.append("Fix the segment from (0,0) to (1,0).")
        free = iter([u, v, w, z])
        if (
            len(ops) > 3
            and ops[1][1] == (("on_tline", (vertices[0], *vertices)),)
            and ops[2][1] == (("on_tline", (vertices[1], *vertices[::-1])),)
            and set(ops[3][1]) == {("on_circle", (ops[i + 1][0][0], vertices[i])) for i in range(2)}
        ):
            reserved[ops[1][0][0]] = (zero, (u * u + v * v) / (2 * v))
            reserved[ops[2][0][0]] = (one, ((u - 1) ** 2 + v * v) / (2 * v))
            reserved[ops[3][0][0]] = (u, v)
            description.append(
                "Choose the common point (u,v) first. The two tangencies determine both centers by equality of squared radii."
            )
            free = iter([w, z])
    else:
        raise ValueError("Unsupported initial construction")

    def parameter():
        try:
            return next(free)
        except StopIteration as exc:
            raise ValueError("Too many independent parameters") from exc

    steps = []
    for names, parts in ops[1:]:
        if not names or any(name in values for name in names):
            raise ValueError("Repeated point name")
        label = names[0]
        lines = []
        circles = []
        direct = None
        if label in reserved:
            direct = [reserved[label]]
        else:
            for op, args in parts:
                inputs = args[:-1] if op == "parallelogram" and args[-1:] == names else args
                p = [values[k] for k in inputs]
                if op == "on_line":
                    a, b = p
                    lines.append((a, _sub(b, a)))
                elif op in ("on_pline", "on_tline"):
                    a, b, c = p
                    d = _sub(c, b)
                    lines.append((a, d if op == "on_pline" else _rot(d)))
                elif op == "on_aline":
                    lines.append(_angle_line(*p))
                elif op == "angle_bisector" and set(args) == set(vertices) and len(vertices) == 3:
                    center = _mul((one, u), v / (u + v))
                    lines.append((p[1], _sub(center, p[1])))
                elif op == "angle_mirror":
                    a, b, c = p
                    lines.append((b, _sub(_reflect(a, b, c), b)))
                elif op == "parallelogram" and args[-1] == label:
                    a, b, c = p
                    direct = [_sub(_add(a, c), b)]
                elif op == "on_bline":
                    lines.append(_bisector(*p))
                elif op == "on_circle":
                    circles.append(tuple(p))
                elif op == "on_dia":
                    circles.append((_mid(*p), p[0]))
                elif op in ("circle", "orthocenter", "foot", "midpoint", "reflect", "mirror"):
                    func = {
                        "circle": _circle,
                        "orthocenter": _orthocenter,
                        "foot": _foot,
                        "midpoint": _mid,
                        "reflect": _reflect,
                        "mirror": lambda a, b: _sub(_mul(b, 2), a),
                    }[op]
                    direct = [func(*p)]
                elif op in ("incenter", "incenter2", "excenter2") and args == vertices:
                    center = _mul((one, u), one / (1 - u * v) if op == "excenter2" else v / (u + v))
                    direct = (
                        [center]
                        if op == "incenter"
                        else [_foot(center, p[j - 2], p[j - 1]) for j in range(3)] + [center]
                    )
                else:
                    raise ValueError("Unsupported construction " + op)
        if direct is not None:
            if len(parts) > 1 and label not in reserved:
                raise ValueError("Additional constraints need a separate check")
            result = direct
        elif len(lines) == 2 and not circles:
            result = [_meet(*lines)]
        elif len(lines) == 1 and not circles:
            a, d = lines[0]
            result = [_add(a, _mul(d, parameter()))]
        elif not lines and len(circles) == 1:
            center, p = circles[0]
            q = parameter()
            r = _sub(p, center)
            result = [
                _add(center, _mul(_add(_mul(r, 1 - q * q), _mul(_rot(r), 2 * q)), one / (1 + q * q)))
            ]
        elif len(lines) + len(circles) == 2:
            center, p = circles[0]
            if lines:
                a, d = lines[0]
                known = next(
                    (
                        b
                        for b in [p, *values.values()]
                        if not _cross(_sub(b, a), d) and _distance(center, b) == _distance(center, p)
                    ),
                    None,
                )
                if known is None:
                    raise ValueError("No rational starting point on secant")
                result = [_sub(_mul(_foot(center, a, _add(a, d)), 2), known)]
            else:
                other, q = circles[1]
                known = next(
                    (
                        b
                        for b in [p, q, *values.values()]
                        if _distance(center, b) == _distance(center, p)
                        and _distance(other, b) == _distance(other, q)
                    ),
                    None,
                )
                if known is None:
                    raise ValueError("No rational starting point on both circles")
                result = [_reflect(known, center, other)]
        else:
            raise ValueError("Ambiguous intersection")
        if len(names) != len(result) or any(val in values.values() for val in result):
            raise ValueError("Degenerate or repeated output")
        values.update(zip(names, result))
        steps.append({"targets": list(names), "operations": [[op, list(args)] for op, args in parts]})
    residual = _target(goal, values)
    if residual:
        raise ValueError("Nonzero goal numerator")
    proof = dict(
        statement=statement,
        normalization=description,
        steps=steps,
        goal=goal,
        coordinates={k: [str(x) for x in p] for k, p in values.items()},
        numerator=str(residual.numer),
        scope="Generic rational family only, excluding undefined, coincident or alternative branches.",
    )
    proof["premises_checked"] = check_certificate(statement, proof)
    return proof


def _rational(text, ground):
    """Read a bounded rational polynomial expression, with no evaluation of code."""
    if not isinstance(text, str) or len(text) > 12000:
        raise ValueError("Invalid certificate expression")
    tree = ast.parse(text, mode="eval")
    symbols = dict(zip(("u", "v", "w", "z"), ground.gens))

    def visit(node):
        if isinstance(node, ast.Name) and node.id in symbols:
            return symbols[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 10**15:
            return ground.one * node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                if (
                    isinstance(node.left, ast.Name)
                    and isinstance(node.right, ast.Constant)
                    and type(node.right.value) is int
                    and 0 <= node.right.value <= 40
                ):
                    return visit(node.left) ** node.right.value
                raise ValueError("Invalid exponent")
            if type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
                a, b = visit(node.left), visit(node.right)
                return {
                    ast.Add: operator.add,
                    ast.Sub: operator.sub,
                    ast.Mult: operator.mul,
                    ast.Div: operator.truediv,
                }[type(node.op)](a, b)
        raise ValueError("Invalid certificate expression")

    return visit(tree.body)


def _check_premise(op, targets, p):
    """Check incidences and metric constraints, independently of the construction algorithm."""
    x = targets[0]
    if op == "segment":
        return len(targets) == 2 and not p
    if op in ("triangle", "iso_triangle"):
        a, b, c = targets
        return (
            not p
            and bool(_cross(_sub(b, a), _sub(c, a)))
            and (op == "triangle" or _distance(a, b) == _distance(a, c))
        )
    if op in ("incenter", "incenter2", "excenter2"):
        a, b, c = p
        i = targets[-1]
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            first, m, r = _sub(v, u), _sub(i, u), _sub(w, u)
            if _cross(first, m) * _dot(m, r) != _dot(first, m) * _cross(m, r):
                return False
        if op == "incenter":
            return len(targets) == 1
        return (
            len(targets) == 4
            and all(
                not _cross(_sub(f, j), _sub(k, j)) and not _dot(_sub(i, f), _sub(k, j))
                for f, (j, k) in zip(targets, ((b, c), (c, a), (a, b)))
            )
            and len({_distance(i, f) for f in targets[:3]}) == 1
        )
    if len(targets) != 1:
        return False
    if op == "on_aline":
        a, b, c, d, e = p
        first, m, r, s = _sub(x, a), _sub(b, a), _sub(c, d), _sub(e, d)
        return _cross(first, m) * _dot(r, s) == _dot(first, m) * _cross(r, s)
    if op in ("angle_bisector", "angle_mirror"):
        a, b, c = p
        m, n = (x, c) if op == "angle_bisector" else (c, x)
        left, axis, right = _sub(a, b), _sub(m, b), _sub(n, b)
        return _cross(left, axis) * _dot(axis, right) == _dot(left, axis) * _cross(axis, right)
    if op == "parallelogram":
        a, b, c = p
        return _add(a, c) == _add(b, x)
    if op in ("circle", "orthocenter", "foot", "reflect", "on_pline", "on_tline"):
        a, b, c = p
        bc = _sub(c, b)
        if op == "circle":
            return _distance(x, a) == _distance(x, b) == _distance(x, c)
        if op == "orthocenter":
            return not _dot(_sub(a, x), bc) and not _dot(_sub(b, x), _sub(a, c))
        if op == "foot":
            return not _dot(_sub(x, a), bc) and not _cross(_sub(x, b), bc)
        if op == "reflect":
            return _distance(x, b) == _distance(a, b) and _distance(x, c) == _distance(a, c)
        return not (_cross if op == "on_pline" else _dot)(_sub(x, a), bc)
    a, b = p
    if op == "on_line":
        return not _cross(_sub(x, a), _sub(b, a))
    if op == "on_bline":
        return _distance(x, a) == _distance(x, b)
    if op == "on_dia":
        return not _dot(_sub(x, a), _sub(x, b))
    if op == "on_circle":
        return _distance(x, a) == _distance(b, a)
    if op == "midpoint":
        return _mul(x, 2) == _add(a, b)
    if op == "mirror":
        return _mul(b, 2) == _add(x, a)
    return False


def check_certificate(statement, certificate):
    """Reparse every point, test every premise and derive the requested identity."""
    ops, goal = parse_statement(statement)
    source = certificate["coordinates"]
    if (
        certificate["statement"] != statement
        or certificate["goal"] != goal
        or certificate["numerator"] != "0"
    ):
        raise ValueError("Certificate and statement disagree")
    ground = field("u,v,w,z", QQ)[0]
    pts = {}
    checked = 0
    for names, parts in ops:
        if set(names).intersection(pts) or len(set(names)) != len(names):
            raise ValueError("Repeated point")
        coordinates = [tuple(_rational(c, ground) for c in source[k]) for k in names]
        if any(len(p) != 2 for p in coordinates) or len(set([*pts.values(), *coordinates])) != len(
            pts
        ) + len(names):
            raise ValueError("Degenerate coordinates")
        for op, args in parts:
            inputs = args[:-1] if op == "parallelogram" and args[-1:] == names else args
            if not _check_premise(op, coordinates, [pts[k] for k in inputs]):
                raise ValueError("Failed exact premise check for " + op)
            checked += 1
        pts.update(zip(names, coordinates))
    if set(pts) != set(source) or _target(goal, pts):
        raise ValueError("Invalid point list or nonzero conclusion")
    return checked
