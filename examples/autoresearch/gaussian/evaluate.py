"""Local CPU rate-distortion task. Synthetic geometry, isotropic splats and DC colour."""
import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np


def scene(case):
    match = re.fullmatch(r"(cluster|sheet|wide)([0-9]+)", case)
    if match is None:
        raise ValueError(f"Unknown scene {case}")
    kind, seed = match.groups()
    rng = np.random.default_rng(int(seed))
    n = 192
    xyz = rng.uniform(0.12, 0.88, (n, 3))
    if kind == "cluster":
        centers = rng.uniform(0.28, 0.72, (4, 3))
        xyz = np.clip(centers[rng.integers(4, size=n)] + rng.normal(0, 0.09, (n, 3)), 0, 1)
    elif kind == "sheet":
        xyz[:, 2] = np.clip(0.5 + 0.3 * np.sin(8 * xyz[:, 0]) + rng.normal(0, 0.025, n), 0, 1)
    scale = rng.beta(2, 4, (n, 1))
    opacity = rng.uniform(0.25, 0.98, (n, 1))
    rgb = np.clip(0.7 * xyz + 0.3 * rng.random((n, 3)), 0, 1)
    return np.column_stack((xyz, scale, opacity, rgb))


def encode(splats, p):
    n = max(1, len(splats) * p["keep_percent"] // 100)
    weight = splats[:, 4].copy()
    if p["priority"] in ("footprint", "contrast"):
        weight *= (0.02 + 0.09 * splats[:, 3]) ** 2
    if p["priority"] == "contrast":
        weight *= np.linalg.norm(splats[:, 5:] - 0.12, axis=1)
    keep = np.sort(np.argsort(-weight, kind="stable")[:n])
    xyz_bits, attribute_bits = p["position_bits"], p["attribute_bits"]
    parts = [struct.pack(">HBB", n, xyz_bits, attribute_bits)]
    for values, bits in ((splats[keep, :3], xyz_bits), (splats[keep, 3:], attribute_bits)):
        q = np.rint(values * (2 ** bits - 1)).astype(np.uint16).ravel()
        shifts = np.arange(bits - 1, -1, -1)
        parts.append(np.packbits((q[:, None] >> shifts) & 1).tobytes())
    return b"".join(parts)


def decode(packet):
    n, xyz_bits, attribute_bits = struct.unpack(">HBB", packet[:4])
    offset, blocks = 4, []
    for columns, bits in ((3, xyz_bits), (5, attribute_bits)):
        count = n * columns * bits
        length = (count + 7) // 8
        packed = np.frombuffer(packet[offset:offset + length], dtype=np.uint8)
        digits = np.unpackbits(packed, count=count).reshape(-1, bits)
        q = digits @ (2 ** np.arange(bits - 1, -1, -1))
        blocks.append(q.reshape(n, columns) / (2 ** bits - 1))
        offset += length
    if offset != len(packet):
        raise ValueError("Unexpected packet length")
    return np.column_stack(blocks)


def renders(splats):
    grid = np.linspace(-0.65, 0.65, 36)
    xyz = splats[:, :3] - 0.5
    images = []
    for angle in (0.1, 1.05, 2.15):
        c, s = np.cos(angle), np.sin(angle)
        x = c * xyz[:, 0] + s * xyz[:, 2]
        z = -s * xyz[:, 0] + c * xyz[:, 2]
        dist2 = ((x[:, None, None] - grid[None, None, :]) ** 2
                 + (xyz[:, 1, None, None] - grid[None, :, None]) ** 2)
        sigma = 0.02 + 0.09 * splats[:, 3]
        alpha = np.exp(-dist2 / (2 * sigma[:, None, None] ** 2)) * splats[:, 4, None, None]
        image = np.full((len(grid), len(grid), 3), 0.12)
        for idx in np.argsort(z, kind="stable"):
            a = alpha[idx, :, :, None]
            image = image * (1 - a) + a * splats[idx, 5:]
        images.append(image)
    return np.stack(images)


def measure(case, params):
    original = scene(case)
    packet = encode(original, params)
    mse = np.mean((renders(original) - renders(decode(packet))) ** 2)
    return {"psnr_db": float(-10 * np.log10(max(mse, 1e-12))), "encoded_bytes": len(packet)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args()
    params = json.loads(args.candidate.read_text(encoding="utf-8"))["parameters"]
    print("HARNESS_METRICS=" + json.dumps({case: measure(case, params) for case in args.cases}))
