"""File exchange for a supervising conversation that can read and write this workspace."""
import base64
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID, uuid4

from .io import atomic_json, file_lock, retry_permission_error

MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024
MAX_ATTACHMENTS = 8
IMAGE_FORMATS = {
    "data:image/png;base64": ("png", b"\x89PNG\r\n\x1a\n"),
    "data:image/jpeg;base64": ("jpg", b"\xff\xd8\xff"),
}


def _decode_image(value):
    if not isinstance(value, str):
        return None
    header, _, encoded = value.partition(",")
    if header not in IMAGE_FORMATS or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        return None
    suffix, signature = IMAGE_FORMATS[header]
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        return None
    if len(data) > MAX_IMAGE_BYTES or not data.startswith(signature):
        return None
    return suffix, data


def _attach_images(messages, directory, cleanup):
    if not any("inline_images" in item for item in messages):
        return messages

    # Prefer recent messages while keeping the original order in the relay.
    prepared = [dict(item) for item in messages]
    saved = {}
    size = 0
    for item in reversed(prepared):
        pictures = item.pop("inline_images", ())
        attached = []
        for image in pictures:
            decoded = _decode_image(image)
            if decoded is None:
                continue
            suffix, data = decoded
            digest = hashlib.sha256(data).hexdigest()
            if digest not in saved:
                if len(saved) >= MAX_ATTACHMENTS or size + len(data) > MAX_ATTACHMENT_BYTES:
                    continue
                if not saved:
                    directory.mkdir(mode=0o700)
                    cleanup.callback(retry_permission_error, directory.rmdir)
                file = directory / f"{digest}.{suffix}"
                cleanup.callback(retry_permission_error, file.unlink, missing_ok=True)
                file.write_bytes(data)
                saved[digest] = {
                    "path": f"{directory.name}/{file.name}", "sha256": digest, "bytes": len(data),
                }
                size += len(data)
            attached.append(saved[digest])
        if attached:
            item["images"] = attached
        if len(attached) < len(pictures):
            item["omitted_images"] = len(pictures) - len(attached)
    return prepared


def read_message(path: Path) -> str:
    """Read one published message even if a file indexer briefly locks it."""
    return retry_permission_error(path.read_text, encoding="utf-8")


def exchange_dir():
    path = os.environ.get("HARNESS_CONVERSATION_DIR")
    if not path or not Path(path).is_absolute():
        raise ValueError("Set HARNESS_CONVERSATION_DIR to an absolute private directory")
    return Path(path).resolve()


def reply(request: Path, text: str):
    """Bind a final model response to exactly one live request."""
    request = request.resolve()
    if request.parent != exchange_dir() or not request.name.endswith(".request.json"):
        raise ValueError("Invalid conversation request path")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty model response")
    with file_lock(request.parent / ".lock", timeout=5):
        data = json.loads(read_message(request))
        if request.name != f"{data['id']}.request.json" or data["expires_at"] <= time.time():
            raise ValueError("Mismatched or expired request")
        response = request.with_suffix(".reply")
        if response.exists():
            raise ValueError("Request already answered")
        atomic_json(response, {"id": data["id"], "text": text})


def ask(model, options, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Conversation timeout must be positive and finite")
    folder = exchange_dir()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    request_id = uuid4().hex
    request = folder / f"{request_id}.request.json"
    response = request.with_suffix(".reply")
    deadline = time.monotonic() + timeout
    with ExitStack() as cleanup:
        messages = _attach_images(options["messages"], folder / f"{request_id}.images", cleanup)
        atomic_json(request, {
            "id": request_id, "expires_at": time.time() + max(0, deadline - time.monotonic()),
            "model": options.get("model", model), "messages": messages,
            "system": options.get("system"), "max_tokens": options.get("max_tokens"),
        })
        try:
            while time.monotonic() < deadline:
                if response.is_file():
                    data = json.loads(read_message(response))
                    text = data.get("text")
                    if data.get("id") != request_id or not isinstance(text, str) or not text.strip():
                        raise ValueError("Invalid conversation response")
                    return text
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
            raise TimeoutError(f"Conversation request expired: {request_id}")
        finally:
            with file_lock(folder / ".lock", timeout=5):
                try:
                    retry_permission_error(request.unlink, missing_ok=True)
                finally:
                    retry_permission_error(response.unlink, missing_ok=True)


def main():
    """Small local operator interface. Model text arrives on stdin, never in argv."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("pending", help="Show pending request IDs without message content")
    for action in ("read", "reply"):
        sub.add_parser(action).add_argument("request_id", type=UUID)
    args = parser.parse_args()
    folder = exchange_dir()
    if args.action == "pending":
        for path in sorted(folder.glob("*.request.json")):
            if not path.is_symlink() and not path.with_suffix(".reply").exists():
                print(path.name.split(".")[0])
        return
    request = folder / f"{args.request_id.hex}.request.json"
    if request.is_symlink():
        raise ValueError("Invalid conversation request path")
    if args.action == "read":
        print(read_message(request))
    else:
        reply(request, sys.stdin.read())


if __name__ == "__main__":
    main()
