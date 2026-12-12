"""Evaluate a model-written ranking expression with the fixed local codec and renderer."""
import argparse
import ast
import json
import operator
from pathlib import Path

import numpy as np

from evaluate import decode, encode, renders, scene


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}


def ranking(source, splats):
    if len(source) > 512:
        raise ValueError("Ranking expression is too long")
    expression = ast.parse(source.strip(), mode="eval")
    if sum(1 for _ in ast.walk(expression)) > 64:
        raise ValueError("Ranking expression exceeds 64 syntax nodes")
    distances = np.linalg.norm(splats[:, None, :3] - splats[None, :, :3], axis=2)
    np.fill_diagonal(distances, np.inf)
    features = {"opacity": splats[:, 4], "scale": 0.02 + 0.09 * splats[:, 3],
                "contrast": np.linalg.norm(splats[:, 5:] - 0.12, axis=1),
                "spacing": distances.min(axis=1)}

    def value(node):
        if isinstance(node, ast.Name) and node.id in features:
            return features[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](value(node.left), value(node.right))
        raise ValueError("Use only the documented features and arithmetic operators")

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        weights = np.broadcast_to(value(expression.body), (len(splats),))
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite ranking")
    return weights


def measure(case, source):
    original = scene(case)
    weights = ranking(source, original)
    count = len(original) * 65 // 100
    keep = np.sort(np.argsort(-weights, kind="stable")[:count])
    packet = encode(original[keep], {"keep_percent": 100, "position_bits": 8,
                                    "attribute_bits": 8, "priority": "opacity"})
    mse = np.mean((renders(original) - renders(decode(packet))) ** 2)
    return {"psnr_db": float(-10 * np.log10(max(mse, 1e-12))), "encoded_bytes": len(packet)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args()
    source = json.loads(args.candidate.read_text(encoding="utf-8"))["files"]["rank.expr"]
    print("HARNESS_METRICS=" + json.dumps({case: measure(case, source) for case in args.cases}))
