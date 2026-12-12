"""Byte-exact local block-compression task on the published enwik8 corpus."""
import argparse
import bz2
import hashlib
import json
import lzma
import os
import re
import zlib
from pathlib import Path


BLOCK = 128 * 1024
CORPUS_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
CODECS = {"zlib": zlib, "bz2": bz2, "lzma": lzma}
LAYOUTS = ("plain", "even_odd", "delta")


def encode(data, p):
    layout, codec, level = p["layout"], p["codec"], p["level"]
    if layout == "even_odd":
        data = data[::2] + data[1::2]
    elif layout == "delta":
        data = data[:1] + bytes((a - b) % 256 for a, b in zip(data[1:], data))
    if codec == "lzma":
        payload = lzma.compress(data, preset=level)
    else:
        payload = CODECS[codec].compress(data, level)
    return bytes([list(CODECS).index(codec), LAYOUTS.index(layout)]) + payload


def decode(packet):
    codec = list(CODECS)[packet[0]]
    layout = LAYOUTS[packet[1]]
    data = CODECS[codec].decompress(packet[2:])
    if layout == "even_odd":
        pivot = (len(data) + 1) // 2
        joined = bytearray(len(data))
        joined[::2], joined[1::2] = data[:pivot], data[pivot:]
        return bytes(joined)
    if layout == "delta":
        decoded = bytearray(data)
        for i in range(1, len(data)):
            decoded[i] = (decoded[i] + decoded[i - 1]) % 256
        return bytes(decoded)
    return data


def measure(path, case, params):
    match = re.fullmatch(r"block(\d+)", case)
    if not match:
        raise ValueError(f"Invalid block ID {case}")
    with path.open("rb") as stream:
        stream.seek(int(match[1]) * BLOCK)
        block = stream.read(BLOCK)
    if len(block) != BLOCK:
        raise ValueError(f"Incomplete input for {case}")
    packet = encode(block, params)
    return {"bits_per_byte": 8 * len(packet) / len(block),
            "exact_roundtrip": int(decode(packet) == block)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args()
    path = Path(os.environ["ENWIK8_PATH"])
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != CORPUS_SHA256:
        raise ValueError("ENWIK8_PATH must point to the original 100,000,000-byte enwik8")
    params = json.loads(args.candidate.read_text(encoding="utf-8"))["parameters"]
    print("HARNESS_METRICS=" + json.dumps({case: measure(path, case, params) for case in args.cases}))
