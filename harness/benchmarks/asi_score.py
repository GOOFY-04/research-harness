"""Score a public ASI-Bench run locally in Linux without network access."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import site
import subprocess
import sys
from tempfile import TemporaryDirectory

from harness.benchmarks.feedback import _load
from harness.core.io import atomic_json


REPORT = "local_score_seed31415.json"


def cached_environment(source, package_root):
    """Bind a trusted upstream task runtime by key without sharing its parent cache."""
    source = source.resolve(strict=True)
    if not re.fullmatch(r"[0-9a-f]{16}", source.name):
        raise ValueError("Expected an upstream task environment cache key")
    metadata = source / "task_env.json"
    if (not metadata.is_file() or metadata.is_symlink() or not (source / "bin/python").is_file()
            or not (source / "pyvenv.cfg").is_file()):
        raise ValueError("Incomplete task environment")
    spec = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("cache_key") != source.name:
        raise ValueError("Task environment key mismatch")
    target = package_root / ".ai4sci-bench" / "task-envs" / source.name
    if not target.is_dir() or target.resolve() != target:
        raise ValueError(f"Create the mount point under the upstream checkout first: {target}")
    return ["--ro-bind", str(source), str(target)]


def sandbox_command(results, instances, tasks, scratch, parallel, task_env=None):
    """Mount only the upstream code, runtime, benchmark inputs and report directory."""
    bwrap = shutil.which("bwrap")
    if sys.platform != "linux" or not bwrap:
        raise ValueError("Local ASI scoring requires Linux or WSL with bubblewrap")
    spec = importlib.util.find_spec("ai4sci_bench")
    if spec is None or not spec.origin:
        raise ValueError("Install the upstream ASI CLI in this Python environment")
    package_root = Path(spec.origin).resolve().parent.parent
    interpreter = Path(sys.executable).resolve()
    site_dirs = [Path(p).resolve() for p in site.getsitepackages() if Path(p).is_dir()]
    code_paths = list(dict.fromkeys([package_root, *site_dirs]))
    system = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime")
              if Path(p).exists()]
    mounts = list(dict.fromkeys([*system, Path(sys.base_prefix).resolve(), *code_paths]))

    command = [
        bwrap, "--unshare-net", "--unshare-pid", "--unshare-ipc", "--die-with-parent",
        "--new-session", "--clearenv", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
    ]
    for path in mounts:
        command.extend(("--ro-bind", str(path), str(path)))
    if task_env is not None:
        command.extend(cached_environment(task_env, package_root))
    for path, name in ((results, "/run-results"), (instances, "/instances"), (tasks, "/tasks")):
        command.extend(("--ro-bind", str(path.resolve(strict=True)), name))
    command.extend(("--bind", str(scratch), "/score-output", "--chdir", "/tmp"))
    for key, value in {
        "PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8",
        "PYTHONPATH": os.pathsep.join(map(str, code_paths)), "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }.items():
        command.extend(("--setenv", key, value))
    command.extend(("--", str(interpreter), "-m", "ai4sci_bench.cli", "score",
                    "--repo", "seed31415", "--results-dir", "/run-results",
                    "--instances-dir", "/instances", "--tasks-dir", "/tasks",
                    "--parallel", str(parallel), "--output", "/score-output/" + REPORT))
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--instances-dir", required=True, type=Path)
    parser.add_argument("--tasks-dir", required=True, type=Path)
    parser.add_argument("--task-env", type=Path,
                        help="Trusted, prebuilt TaskEnvironmentManager directory for runtime=task")
    parser.add_argument("--output", type=Path, help=f"Report path (default: results-dir/{REPORT})")
    parser.add_argument("--parallel", type=int, default=1)
    args = parser.parse_args()
    if args.parallel < 1 or not all(p.is_dir() for p in (args.results_dir, args.instances_dir, args.tasks_dir)):
        parser.error("Provide existing results, public instances and tasks directories and positive parallelism")
    destination = args.output or (args.results_dir / REPORT)
    with TemporaryDirectory(prefix="harness-asi-") as scratch:
        try:
            command = sandbox_command(args.results_dir, args.instances_dir, args.tasks_dir,
                                      Path(scratch), args.parallel, args.task_env)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        # Keep the official scorer's diagnostics even if an evaluator error
        # produces a nonzero exit code. The original run tree stays read-only.
        run = subprocess.run(command)
        report = Path(scratch) / REPORT
        if report.is_file() and not report.is_symlink():
            _load(report)
            atomic_json(destination, json.loads(report.read_text(encoding="utf-8")))
            print(f"Saved public score report to {destination}")
        elif run.returncode == 0:
            raise RuntimeError("The upstream scorer did not produce a public report")
        return run.returncode


if __name__ == "__main__":
    sys.exit(main())
