import json

import pytest

from harness.benchmarks.asi_offline import offline_dockerfile


def test_wheelhouse_overlay_passes_requirement_specifiers_as_arguments():
    source = "FROM base\nUSER root\nRUN uv pip install numpy>=1.26 'scipy>=1.11.0'\nUSER agent\n"
    lines = offline_dockerfile(source).splitlines()
    assert lines[:3] == ["FROM base", "USER root", "COPY wheels/ /opt/task-wheels/"]
    assert json.loads(lines[3].removeprefix("RUN ")) == [
        "uv", "pip", "install", "--offline", "--no-index", "--find-links", "/opt/task-wheels",
        "--link-mode", "copy", "numpy>=1.26", "scipy>=1.11.0",
    ]
    assert lines[4:] == ["USER agent"]


def test_wheelhouse_overlay_requires_packages_from_the_local_directory():
    with pytest.raises(ValueError, match="local wheels"):
        offline_dockerfile('FROM base\nRUN uv pip install "numpy @ https://example.org/numpy.whl"\n')
