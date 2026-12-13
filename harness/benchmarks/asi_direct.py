"""Relay ASI-Bench direct_llm prompts to the local supervising conversation."""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import uuid4

from harness.core.conversation import ask, exchange_dir

MODEL = "current-conversation"
MAX_BYTES = 2 * 1024 * 1024


def _mapped_uid(mapping, uid):
    ranges = [tuple(map(int, line.split())) for line in mapping.splitlines()]
    if uid <= 0 or (0, uid, 1) not in ranges:
        raise ValueError("Expected a rootless Docker namespace owned by this user")
    for start, outer, size in ranges:
        if start <= uid < start + size:
            mapped = outer + uid - start
            if mapped > 0 and mapped != uid:
                return mapped
    raise ValueError("No subordinate mapping for the ASI container user")


@contextmanager
def rootless_tmp(pidfile):
    """Isolate the writable scratch space of a local Linux rootless daemon."""
    if pidfile is None:
        yield {}
        return
    host = os.environ.get("DOCKER_HOST", "")
    if not sys.platform.startswith("linux") or not host.startswith("unix:///") or os.getenv("DOCKER_CONTEXT"):
        raise ValueError("Expected local Linux DOCKER_HOST without a context override")
    pid = int(pidfile.read_text(encoding="ascii").strip())
    proc = Path("/proc") / str(pid)
    argv = (proc / "cmdline").read_bytes().decode().split("\0")
    if (Path(argv[0]).name != "dockerd" or "--rootless" not in argv or f"--host={host}" not in argv
            or f"--pidfile={pidfile.resolve()}" not in argv or not Path(host[7:]).is_socket()):
        raise ValueError("PID file does not match the local rootless Docker endpoint")
    uid = os.getuid()
    mapped = _mapped_uid((proc / "uid_map").read_text(encoding="ascii"), uid)
    # The upstream CLI sets --user to the host UID. In a rootless
    # namespace that UID maps to a subordinate user on bind mounts.
    # Restrict default ACLs to a private, disposable scratch tree.
    with tempfile.TemporaryDirectory(prefix=".asi-scratch-", dir=Path.home()) as root:
        subprocess.run(["setfacl", "-m", f"d:u:{mapped}:rwx,d:u:{uid}:rwx,d:g::---,d:o::---", root],
                       check=True)
        yield {"TMPDIR": root}


def _messages(body):
    if (not isinstance(body, dict) or body.get("model") != MODEL
            or body.get("stream") or body.get("n", 1) != 1 or body.get("tools")):
        raise ValueError("Expected a single text completion for current-conversation")
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected a system prompt and a user message")
    clean = []
    for message, role in zip(messages, ("system", "user")):
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Invalid text message")
        clean.append({"role": role, "content": message["content"]})
    return clean


@contextmanager
def relay(seconds, count=1):
    """Listen on a temporary loopback port for a bounded number of text-only calls."""
    token = secrets.token_hex(32)
    completed = threading.Event()
    accepted = 0

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def log_message(self, *args):
            pass  # Never log input, headers or response data.

        def do_POST(self):
            nonlocal accepted
            # Closing a socket with a pending POST body can reset the connection
            # on Windows before the client receives a 401 or 409. Consume only
            # bounded, unambiguous bodies. Parse JSON only after authentication.
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
                return self.send_error(413)
            if not re.fullmatch(r"[0-9]{1,10}", lengths[0].strip()):
                return self.send_error(400)
            length = int(lengths[0])
            if not 0 < length <= MAX_BYTES:
                return self.send_error(413)
            try:
                raw = self.rfile.read(length)
            except TimeoutError:
                return self.send_error(408)
            if len(raw) != length:
                return self.send_error(400)
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            auth = self.headers.get("Authorization", "").encode("utf-8")
            if not secrets.compare_digest(auth, ("Bearer " + token).encode()):
                return self.send_error(401)
            if accepted >= count:
                return self.send_error(409)
            try:
                messages = _messages(json.loads(raw))
            except (ValueError, RecursionError):
                return self.send_error(400)
            # HTTPServer serializes requests. Do not retry a failed conversation.
            accepted += 1
            try:
                answer = ask(MODEL, {"messages": messages}, seconds)
            except TimeoutError:
                return self.send_error(504)
            except (ValueError, RuntimeError, OSError):
                return self.send_error(500)
            # No provider-issued usage data is available from the dialogue.
            payload = json.dumps({
                "id": "local-" + uuid4().hex, "model": MODEL, "created": int(time.time()),
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": answer}}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            if accepted == count:
                completed.set()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.1,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", token, completed
        finally:
            server.shutdown()
            thread.join()


def verify_run(output, task, level):
    """Check the upstream result, independently of the CLI process exit code."""
    directory = output / task
    paths = list(directory.glob(f"{task}__*__{level}.json"))
    if len(paths) != 1 or directory.is_symlink() or paths[0].is_symlink():
        raise ValueError("Expected exactly one result from the ASI runner")
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    instance = result.get("instance_id")
    if (result.get("task_id") != task or result.get("prompt_level") != level
            or not isinstance(instance, str) or not instance.startswith(task + "__")
            or paths[0].name != f"{instance}__{level}.json"):
        raise ValueError("Mismatched ASI result")
    provenance = result.get("provenance") or {}
    sandbox = provenance.get("sandbox") or {}
    network = provenance.get("network") or {}
    agent = provenance.get("agent") or {}
    run = result.get("agent_output") or {}
    calls = (run.get("model_call_observability") or {}).get("summary") or {}
    if (result.get("status") != "completed" or run.get("status") != "completed"
            or agent.get("agent_name") != "direct_llm" or agent.get("config", {}).get("model") != MODEL
            or calls.get("calls_attempted") != 1 or calls.get("calls_with_nonempty_content") != 1):
        raise ValueError("Missing a successful single-turn conversation run")
    identity = sandbox.get("image_identity")
    if (sandbox.get("requested_mode") != "os" or sandbox.get("effective_mode") != "os"
            or sandbox.get("verification_status") != "docker_container"
            or sandbox.get("enforcement_status") != "fail_closed"
            or not isinstance(identity, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity)
            or network.get("effective") != "model-only" or network.get("enforced") is not True
            or network.get("allowed_routes") != []):
        raise ValueError("Expected a verified Docker run without external tool access")
    adapter = result.get("agent_name")
    modes = {}
    for option, name in (("collect_declared_figures", "FigureAdapter"),
                         ("collect_declared_artifacts", "ArtifactAdapter")):
        enabled = agent["config"].get(option, False)
        if type(enabled) is not bool or enabled != (adapter == name):
            raise ValueError("Mismatched ASI artifact collection metadata")
        if enabled:
            modes[option] = True
    return {"instance_id": instance, "prompt_level": level, "model": MODEL,
            **modes,
            "sandbox": "os", "image_identity": identity, "official": False,
            "provider_usage": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("instances-dir", "tasks-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", required=True, action="append", help="One domain.task (repeatable)")
    parser.add_argument("--prompt-level", choices=("b1", "b2", "b3", "b4"), required=True)
    parser.add_argument("--timeout", type=int, default=600)
    collection = parser.add_mutually_exclusive_group()
    collection.add_argument("--collect-figures", action="store_true",
                            help="Include task-declared figures in local results")
    collection.add_argument("--collect-artifacts", action="store_true",
                            help="Include task-declared figures, Markdown and text in local results")
    parser.add_argument("--rootless-pidfile", type=Path,
                        help="Local Linux rootless dockerd PID file for private scratch ACLs")
    args = parser.parse_args()
    if (not all(re.fullmatch(r"[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+", t) for t in args.task)
            or len(set(args.task)) != len(args.task) or args.timeout < 1):
        parser.error("Use distinct domain.task identifiers and a positive timeout")
    if not args.instances_dir.is_dir() or not args.tasks_dir.is_dir():
        parser.error("Missing instance or task directory")
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a fresh output directory")
    queue = exchange_dir()
    for folder in (output, args.instances_dir.resolve(), args.tasks_dir.resolve()):
        if queue.is_relative_to(folder) or folder.is_relative_to(queue):
            parser.error("Keep the conversation directory separate from benchmark files")
    with rootless_tmp(args.rootless_pidfile) as scratch, relay(args.timeout, len(args.task)) as service:
        url, token, received = service
        config = {"model": MODEL, "api_protocol": "openai", "api_base": url,
                  "network_policy": "model-only"}
        module = "ai4sci_bench.cli"
        if args.collect_artifacts:
            module = "harness.benchmarks.asi_artifacts"
            config["collect_declared_artifacts"] = True
        elif args.collect_figures:
            module = "harness.benchmarks.asi_figures"
            config["collect_declared_figures"] = True
        # Use a throwaway local credential only in the child environment.
        env = dict(os.environ, **scratch, OPENAI_API_KEY=token, OPENAI_API_BASE=url, OPENAI_BASE_URL=url,
                   NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", LITELLM_LOCAL_MODEL_COST_MAP="True")
        run = subprocess.run([
            sys.executable, "-m", module, "run",
            "--agent", "direct_llm", "--agent-config", json.dumps(config),
            "--tasks-dir", str(args.tasks_dir.resolve()), "--instances-dir", str(args.instances_dir.resolve()),
            "--tasks", ",".join(args.task), "--prompt-levels", args.prompt_level, "--instances-per-task", "1",
            "--output-dir", str(output), "--sandbox", "os", "--tool-mode", "restricted",
            "--parallel", "1", "--retries", "1", "--timeout", str(args.timeout), "--fail-on-agent-error",
        ], env=env)
        if run.returncode:
            return run.returncode
        if not received.is_set():
            raise RuntimeError("Runner finished without all expected local responses")
    for task in args.task:
        verified = verify_run(output, task, args.prompt_level)
        if (args.collect_figures != verified.get("collect_declared_figures", False)
                or args.collect_artifacts != verified.get("collect_declared_artifacts", False)):
            raise ValueError("Runner did not use the requested artifact collection mode")
        print(json.dumps(verified))
    return 0


if __name__ == "__main__":
    sys.exit(main())
