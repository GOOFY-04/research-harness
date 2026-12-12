"""Recalculate a supplied grading export using the published 2026-09-02 scale."""
import math
from collections import defaultdict
from statistics import fmean


# task, board, frozen divisor (rounded to the precision on the scoring page).
# https://www.autoresearch-bench.com/scoring
SCALE = {
    ("additive-smoothing", "judge-gambench-e1-smooth"): 0.70776,
    ("attribution-speedup", "ar-lat-gpu-bench"): 41.532,
    ("attribution-speedup", "ar-tracer-gpu-bench"): 41.403,
    ("aux-channel-protocol", "joseph-owlbench-for-autoresearch-benchmark"): 0.79146,
    ("cell-seg", "ar-cs-template"): 0.36106,
    ("cheri-triton-training", "ar-cheri-for-autoresearch-benchmark"): 1.876,
    ("dbscan-speedup", "ar-dbscan-cpu-gpu-bench"): 150.253,
    ("ecgdig", "ar-ecgdig-bench"): 6.492,
    ("hutter", "judge-hutter-env-rebuild"): 0.31872,
    ("knowledge-edit", "ar-knowledge-edit-bench"): 0.39739,
    ("lintrack", "ar-lintrack-bench"): 0.59714,
    ("manifold-representation", "judge-manifold-representation"): 0.78556,
    ("ogbg-code2", "ogbg-code2-full"): 0.19371,
    ("ogbl-biokg", "ogbl-biokg-full"): 0.85193,
    ("opcd", "ar-opcd-bench"): 0.55565,
    ("pca-speedup", "ar-pca-bench"): 16.403,
    ("post-training", "ar-post-training-bench"): 0.28016,
    ("qwen-mtp-speedup", "ar-mtp-bench"): 26.029,
    ("reasoning-adapter", "ar-reasonadapt-bench"): 0.64447,
    ("regulatory-dna-design", "joseph-regulatory-dna-design-for-autoresearch-benchmark"): 0.85903,
    ("shampoo-parity", "ar-shampoo-bench"): 1.160,
}


def summarize_grades(export):
    if not isinstance(export, dict) or not isinstance(export.get("runs"), list):
        raise ValueError("Expected a grading export with a runs list")
    for field in ("model", "harness"):
        if not isinstance(export.get(field), str) or not export[field].strip():
            raise ValueError(f"Grading export requires {field}")
    ids, boards, by_task, excluded = set(), set(), defaultdict(list), []
    for run in export["runs"]:
        if not isinstance(run, dict):
            raise ValueError("Each run must be a mapping")
        run_id = run.get("id")
        if not isinstance(run_id, str) or not run_id.strip() or run_id in ids:
            raise ValueError(f"Empty or duplicate run ID: {run_id}")
        ids.add(run_id)
        task, board = run.get("task"), run.get("board")
        if not isinstance(task, str) or not isinstance(board, str) or (task, board) not in SCALE:
            raise ValueError(f"Unknown task/board for {run_id}")
        campaign, qa = run.get("campaign_hours"), run.get("qa_passed")
        if type(campaign) not in (int, float) or not math.isfinite(campaign) or campaign <= 0 or type(qa) is not bool:
            raise ValueError(f"Missing campaign duration or QA status: {run_id}")
        if not qa or campaign != 4:
            excluded.append(run_id)
            continue
        # For tasks with a private split, use the grader's best private score
        # within this run, even if a different submission led its public board.
        score = run.get("graded_final")
        if type(score) not in (float, int) or not math.isfinite(score):
            raise ValueError(f"Missing finite grader result: {run_id}")
        if task in ("ecgdig", "hutter"):
            score = max(0, score)
        boards.add((task, board))
        by_task[task].append(score / SCALE[task, board])
    means = {task: fmean(values) for task, values in sorted(by_task.items())}
    missing = sorted(set(SCALE) - boards)
    mean = fmean(means.values()) if means else None
    return {"kind": "local_recalculation", "scale_date": "2026-09-02",
            "model": export["model"], "harness": export["harness"],
            "per_task_mean": means, "graded_runs": sum(map(len, by_task.values())),
            "excluded_runs": excluded, "missing_boards": [list(pair) for pair in missing],
            "covered_tasks_mean": mean, "full_coverage_mean": None if missing else mean}
