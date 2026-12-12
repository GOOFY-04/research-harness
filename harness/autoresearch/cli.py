import json
from pathlib import Path

from harness.core.llm import LLMClient
from .audit import verify_run
from .runner import evaluate_holdout, search
from .scoring import summarize_grades
from .task import Task


def add_parser(commands):
    modes = commands.add_parser("autoresearch", help="Budgeted experimental search").add_subparsers(
        dest="operation", required=True)
    run = modes.add_parser("run")
    holdout = modes.add_parser("holdout")
    verify = modes.add_parser("verify", help="Replay local measurements from saved logs")
    for parser in (run, holdout, verify):
        parser.add_argument("--task", required=True, type=Path)
        parser.add_argument("--out", required=True, type=Path)
    run.add_argument("--strategy", choices=["adaptive", "iterative", "evolution", "random"], default="adaptive")
    run.add_argument("--proposer", choices=["discrete", "model"],
                     help="Defaults to model for editable source files and discrete for parameters")
    run.add_argument("--trials", type=int, help="Candidate attempts, including the baseline")
    run.add_argument("--seconds", type=float, default=14400)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--warm-start", type=Path, help="A candidate JSON to remeasure after the baseline")
    modes.add_parser("score", help="Recalculate a supplied grading export").add_argument("export", type=Path)


def execute(args, config):
    if args.operation == "score":
        result = summarize_grades(json.loads(args.export.read_text(encoding="utf-8")))
        print(json.dumps(result, indent=2))
        return 0
    task = Task.load(args.task)
    if args.operation == "verify":
        try:
            result = verify_run(task, args.out)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Malformed local evaluation evidence") from exc
        print(json.dumps(result))
        return 0
    if args.operation == "holdout":
        report = evaluate_holdout(task, args.out)
        for label, key in report["candidates"].items():
            evaluation = report["measurements"][key]
            print(f"{label}: {evaluation['score']} | {evaluation['errors'] + evaluation['violations']}")
        selected = report["measurements"][report["candidates"]["selected"]]
        return int(any(r["errors"] for r in report["measurements"].values()) or bool(selected["violations"]))
    client = None
    proposer = args.proposer or ("model" if task.baseline["files"] else "discrete")
    if proposer == "model":
        provider = config.get("llm", config.get("anthropic", {}))
        client = LLMClient(api_key=provider.get("api_key"), api_key_env=provider.get("api_key_env"),
                           protocol=provider.get("protocol", "anthropic"), base_url=provider.get("base_url"),
                           model=provider.get("default_model"), max_tokens=provider.get("max_tokens", 8192),
                           stream_responses=provider.get("stream", False), timeout=provider.get("timeout", 120))
    warm_start = json.loads(args.warm_start.read_text(encoding="utf-8")) if args.warm_start else None
    state = search(task, args.out, strategy=args.strategy, seed=args.seed, trials=args.trials,
                   seconds=args.seconds, client=client, warm_start=warm_start)
    accepted = [t for t in state["trials"] if t["accepted"]]
    print(f"{state['stop_reason']} | {len(state['trials'])} attempts | {len(accepted)} accepted")
    if accepted:
        gate = "validation" if task.cases["validation"] else "development"
        print(f"selected {state['incumbent']} | {gate} {accepted[-1][gate]['score']}")
    print(args.out.resolve() / "search.json")
    return int(not accepted)
