"""Run the upstream ASI CLI with a local figure-aware single-turn adapter."""
from harness.benchmarks.asi_artifacts import FIGURES, include_declared_outputs, run_adapter


def include_figures(workspace, declared, collected):
    """Append only existing regular figures declared by the task."""
    return include_declared_outputs(workspace, declared, collected, FIGURES)


def main():
    run_adapter(collect_artifacts=False)


if __name__ == "__main__":
    main()
