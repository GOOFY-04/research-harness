"""Run the upstream ASI CLI with a local figure-aware single-turn adapter.

Only use for local runs. The original adapter collects data files but omits
declared figures. Keep the scorer, task metadata and execution path unchanged.
"""
from pathlib import Path


def include_figures(workspace, declared, collected):
    """Append only existing regular figures declared by the task."""
    names = list(collected)
    root = Path(workspace).resolve(strict=True)
    for entry in declared:
        if entry.get("type") != "figure":
            continue
        name = entry["name"]
        rel = Path(name)
        if (not rel.parts or rel.anchor or ".." in rel.parts
                or "\\" in name or ":" in name or rel.as_posix() != name):
            raise ValueError("Unsafe figure path")
        current = root
        for component in rel.parts:
            current = current / component
            if current.is_symlink():
                raise ValueError("Linked figure output")
        if current.is_file() and name not in names:
            if current.resolve() != current or current.stat().st_nlink != 1:
                raise ValueError("Linked figure output")
            names.append(name)
    return names


def main():
    from ai4sci_bench.adapters import direct_llm
    from ai4sci_bench.cli import main as upstream

    class FigureAdapter(direct_llm.DirectLLMAdapter):
        def __init__(self, *, collect_declared_figures, **kwargs):
            if collect_declared_figures is not True:
                raise ValueError("Expected an explicitly labeled local run")
            super().__init__(**kwargs)

        def _collect_data_files(self, task_instance):
            declared = task_instance.metadata.get("output", {}).get("files", [])
            return include_figures(task_instance.workspace_dir, declared,
                                   super()._collect_data_files(task_instance))

    # The CLI imports this class by name in its direct_llm factory. Scope the
    # replacement to this child process. The scoring CLI runs separately.
    original = direct_llm.DirectLLMAdapter
    try:
        direct_llm.DirectLLMAdapter = FigureAdapter
        upstream()
    finally:
        direct_llm.DirectLLMAdapter = original


if __name__ == "__main__":
    main()
