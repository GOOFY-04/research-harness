"""Collect extra task-declared artifacts in local ASI single-turn runs."""
from pathlib import Path


FIGURES = frozenset({"figure"})


def include_declared_outputs(workspace, declared, collected, kinds):
    """Append existing regular outputs of the requested metadata types."""
    names = list(collected)
    root = Path(workspace).resolve(strict=True)
    for entry in declared:
        kind = entry.get("type")
        if not isinstance(kind, str) or not kind or kind in ("code", "data"):
            continue
        if kinds is not None and kind not in kinds:
            continue
        name = entry["name"]
        rel = Path(name)
        label = "figure" if kind == "figure" else "artifact"
        if (not rel.parts or rel.anchor or ".." in rel.parts
                or "\\" in name or ":" in name or rel.as_posix() != name):
            raise ValueError(f"Unsafe {label} path")
        current = root
        for component in rel.parts:
            current = current / component
            if current.is_symlink():
                raise ValueError(f"Linked {label} output")
        if current.is_file() and name not in names:
            if current.resolve() != current or current.stat().st_nlink != 1:
                raise ValueError(f"Linked {label} output")
            names.append(name)
    return names


def run_adapter(collect_artifacts):
    """Use the selected adapter for this upstream invocation only."""
    from ai4sci_bench.adapters import direct_llm
    from ai4sci_bench.cli import main as upstream

    class FigureAdapter(direct_llm.DirectLLMAdapter):
        option = "collect_declared_figures"
        kinds = FIGURES

        def __init__(self, **kwargs):
            if kwargs.pop(self.option, None) is not True:
                raise ValueError("Expected an explicitly labeled local run")
            super().__init__(**kwargs)

        def _collect_data_files(self, task_instance):
            declared = task_instance.metadata.get("output", {}).get("files", [])
            collected = super()._collect_data_files(task_instance)
            return include_declared_outputs(task_instance.workspace_dir, declared, collected, self.kinds)

    class ArtifactAdapter(FigureAdapter):
        option = "collect_declared_artifacts"
        kinds = None

    original = direct_llm.DirectLLMAdapter
    try:
        direct_llm.DirectLLMAdapter = ArtifactAdapter if collect_artifacts else FigureAdapter
        upstream()
    finally:
        direct_llm.DirectLLMAdapter = original


if __name__ == "__main__":
    run_adapter(collect_artifacts=True)
