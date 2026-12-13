"""Prepare ASI-Bench task images from a local wheelhouse."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from packaging.requirements import Requirement

TASK = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+")
INSTALL = "RUN uv pip install "


def wheel_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def offline_dockerfile(dockerfile):
    """Use an argument array so version specifiers reach uv unchanged."""
    lines = dockerfile.splitlines()
    matches = [index for index, line in enumerate(lines) if line.startswith(INSTALL)]
    if len(matches) != 1:
        raise ValueError("Expected the ASI-Bench Python package overlay")
    index, = matches
    specs = shlex.split(lines[index][len(INSTALL):])
    if not specs or any(Requirement(spec).url for spec in specs):
        raise ValueError("The offline overlay requires package names resolved from local wheels")
    install = [
        "uv", "pip", "install", "--offline", "--no-index", "--find-links", "/opt/task-wheels",
        "--link-mode", "copy", *specs,
    ]
    lines[index:index + 1] = ["COPY wheels/ /opt/task-wheels/", "RUN " + json.dumps(install)]
    return "\n".join(lines) + "\n"


def prepare(tasks_dir, wheelhouse, task_ids):
    """Build missing images and verify the installed package versions."""
    from ai4sci_bench.core.task import TaskLoader
    from ai4sci_bench.runner.task_image import TaskImageBuilder

    wheels = sorted(wheelhouse.glob("*.whl"))
    if not wheels or any(wheel.is_symlink() or not wheel.is_file() for wheel in wheels):
        raise ValueError("Expected regular wheel files in the local wheelhouse")
    if len(task_ids) != len(set(task_ids)) or any(not TASK.fullmatch(task) for task in task_ids):
        raise ValueError("Expected distinct domain.task identifiers")

    digests = {wheel.name: wheel_digest(wheel) for wheel in wheels}
    built = set()

    class WheelhouseBuilder(TaskImageBuilder):
        def ensure_base_image(self):
            tag = self._base_image_tag()
            if not self._image_exists(tag):
                raise ValueError(f"Load the ASI-Bench base image before preparing offline overlays: {tag}")
            return tag

        def _build_image_from_file(self, tag, dockerfile_path, context_dir):
            raise ValueError(f"Load the custom base image before preparing its task overlay: {tag}")

        def _build_image(self, tag, dockerfile):
            rendered = offline_dockerfile(dockerfile)
            with TemporaryDirectory(prefix="asi-wheelhouse-") as folder:
                context = Path(folder)
                local_wheels = context / "wheels"
                local_wheels.mkdir()
                for wheel in wheels:
                    snapshot = local_wheels / wheel.name
                    shutil.copyfile(wheel, snapshot)
                    if wheel_digest(snapshot) != digests[wheel.name]:
                        raise ValueError(f"Wheel changed while staging the image: {wheel.name}")
                (context / "Dockerfile").write_text(rendered, encoding="utf8")
                subprocess.run(
                    ["docker", "build", "--network=none", "-t", tag, str(context)],
                    check=True, stdout=sys.stderr, timeout=600,
                )
            built.add(tag)

    builder = WheelhouseBuilder(tasks_dir.parent)
    builder.ensure_docker_available()
    images = {}
    for task in task_ids:
        domain, name = task.split(".")
        folder = tasks_dir / domain
        meta = TaskLoader(folder).load_task_metadata(folder / name / "task_meta.yaml")
        tag = builder.ensure_image(meta)
        requirements = [Requirement(spec) for spec in meta.get("_runtime_packages", [])]
        versions = json.loads(subprocess.check_output(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "/opt/venv/bin/python", tag,
             "-c", "import importlib.metadata as m,json,sys; print(json.dumps({p:m.version(p) for p in sys.argv[1:]}))",
             *(requirement.name for requirement in requirements)],
            text=True, timeout=45,
        ))
        for requirement in requirements:
            if not requirement.specifier.contains(versions[requirement.name]):
                raise ValueError(f"{tag} does not satisfy {requirement}")
        images[task] = {
            "image": tag, "identity": builder.get_image_identity(tag), "versions": versions,
            "built_offline": tag in built,
        }
    return {"images": images, "wheels": digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", required=True, type=Path)
    parser.add_argument("--wheelhouse", required=True, type=Path)
    parser.add_argument("--task", required=True, action="append")
    args = parser.parse_args()
    print(json.dumps(prepare(args.tasks_dir.resolve(), args.wheelhouse.resolve(), args.task), indent=2))


if __name__ == "__main__":
    main()
