"""Resumable propose / measure / promote loop and post-selection evaluation."""
import json
import math
import time
from pathlib import Path

from harness.core.io import atomic_json, file_lock
from .search import (InvalidProposal, discrete_proposal, elites, model_proposal,
                     parents, select_strategy, shortlist, trial_rng)
from .task import fingerprint


def candidate_file(out, key):
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid candidate digest")
    return out / "candidates" / (key + ".json")


def read_candidate(out, key):
    body = json.loads(candidate_file(out, key).read_text(encoding="utf-8"))
    if fingerprint(body) != key:
        raise ValueError(f"Candidate digest mismatch: {key}")
    return body


def check_promotion(task, candidate, reference, anchor):
    split = "validation" if task.cases["validation"] else "development"
    if candidate["errors"] or candidate["violations"]:
        return f"{split} failed"
    if reference is None:
        return "accepted"
    if task.utility(candidate["score"]) < task.utility(reference["score"]):
        return f"{split} mean regressed"
    for case, value in candidate["scores"].items():
        floor = max(task.utility(reference["scores"][case]), task.utility(anchor["scores"][case]))
        if task.utility(value) < floor - task.tolerance:
            return f"{split} case regressed: {case}"
    return "accepted"


def search(task, out, *, strategy="adaptive", seed=0, trials=None, seconds=14400, client=None,
           warm_start=None):
    if strategy not in ("iterative", "evolution", "adaptive", "random"):
        raise ValueError("Unknown search strategy")
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            or (trials is not None and (type(trials) is not int or trials < 1))):
        raise ValueError("Search budgets must be positive")
    if client is None and not task.space:
        raise ValueError("A source-only task requires --proposer model")
    if warm_start is not None:
        task.validate(warm_start)
    out = Path(out).resolve()
    settings = {"strategy": strategy, "seed": seed, "trials": trials, "seconds": seconds,
                "proposer": "model" if client is not None else "discrete",
                "model": client.model if client is not None else None,
                "warm_start": fingerprint(warm_start) if warm_start is not None else None}
    path = out / "search.json"
    with file_lock(out / ".search.lock"):
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
            if (state.get("schema") != 1 or state.get("task_hash") != task.identity
                    or state.get("settings") != settings):
                raise ValueError("Task or search settings changed; choose a new output directory")
            if state["sealed"]:
                return state
        else:
            started = time.time()
            state = {"schema": 1, "task": task.name, "task_hash": task.identity, "settings": settings,
                     "selection_split": "validation" if task.cases["validation"] else "development",
                     "started_unix": started, "deadline_unix": started + seconds,
                     "baseline": fingerprint(task.baseline), "incumbent": None, "sealed": False,
                     "trials": []}
            atomic_json(path, state)
        deadline = time.monotonic() + (state["deadline_unix"] - time.time())
        try:
            stop = drive(task, out, state, deadline, client, warm_start)
        except (TimeoutError, RuntimeError):
            if time.monotonic() < deadline:
                raise
            stop = "time budget reached"
        if state["trials"] and state["trials"][-1]["decision"] is None:
            state["trials"][-1]["decision"] = stop
        state.update(sealed=True, stop_reason=stop, finished_unix=time.time())
        atomic_json(path, state)
        return state


def propose(task, out, trial, completed, seen, state, deadline, client, warm_start):
    settings = state["settings"]
    if trial["number"] == 0:
        trial["proposal_source"] = "baseline"
        return task.baseline, "Measure the supplied baseline."
    if trial["number"] == 1 and warm_start is not None and settings["warm_start"] not in seen:
        trial.update(strategy="transfer", proposal_source="transfer")
        return warm_start, "Test a prior candidate under this task's contract."

    rng = trial_rng(settings["seed"], trial["number"])
    strategy = trial["strategy"]
    leader = state["incumbent"] or state["baseline"]
    trial["parents"] = parents(elites(task, completed), leader, strategy, rng)
    seeds = [read_candidate(out, key) for key in trial["parents"]]
    if client is None:
        trial["proposal_source"] = "discrete"
        return discrete_proposal(task, strategy, seeds, seen, rng), f"Test {strategy} parameter changes."

    recent, memory, options = completed[-8:], {}, None
    if task.baseline["files"]:
        for previous in recent:
            key = previous.get("candidate")
            if key and key not in memory:
                files = read_candidate(out, key)["files"]
                memory[key] = {name: source[:800] for name, source in files.items()
                               if source != seeds[0]["files"][name]}
    else:
        options = shortlist(task, strategy, seeds, seen, rng)
        if not options:
            return None, ""
        trial["shortlist"] = [c["parameters"] for c in options]
    client.deadline = deadline
    trial["proposal_source"] = "model"
    try:
        return model_proposal(task, client, strategy, seeds, recent, deadline - time.monotonic(),
                              options, memory)
    except InvalidProposal as exc:
        if not options:
            raise
        trial.update(proposal_source="discrete_fallback", model_error=str(exc))
        return options[0], "Evaluate the first unseen scheduled candidate."


def drive(task, out, state, deadline, client, warm_start):
    path = out / "search.json"
    settings = state["settings"]
    records = state["trials"]
    while time.monotonic() < deadline:
        pending = bool(records and records[-1]["decision"] is None)
        completed = records[:-1] if pending else records
        incumbent = next((t for t in reversed(completed) if t["accepted"]), None)
        known = {t["candidate"] for t in completed if t.get("candidate")}
        if pending:
            trial = records[-1]
        else:
            if settings["trials"] is not None and len(records) >= settings["trials"]:
                return "trial budget reached"
            strategy = select_strategy(settings["strategy"], completed)
            trial = {"number": len(records), "strategy": strategy if records else "baseline",
                     "parents": [], "hypothesis": "", "accepted": False, "decision": None}
            records.append(trial)
            completed = records[:-1]
            atomic_json(path, state)
        if "candidate" not in trial:
            try:
                child, hypothesis = propose(task, out, trial, completed, known, state,
                                            deadline, client, warm_start)
            except InvalidProposal as exc:
                trial["decision"] = str(exc)
                atomic_json(path, state)
                continue
            if child is None:
                records.pop()
                return "search space exhausted"
            key = fingerprint(child)
            trial.update(candidate=key, hypothesis=hypothesis, parameters=child["parameters"])
            if key in known:
                trial["decision"] = "duplicate candidate"
            else:
                atomic_json(candidate_file(out, key), child)
            atomic_json(path, state)
        if trial["decision"] is not None:
            continue
        candidate = candidate_file(out, trial["candidate"])
        read_candidate(out, trial["candidate"])
        gate = "validation" if task.cases["validation"] else "development"
        for split in (("development", "validation") if gate == "validation" else ("development",)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "time budget reached"
            if split not in trial:
                trial[split] = task.measure(candidate, split, remaining, out)
                read_candidate(out, trial["candidate"])
                atomic_json(path, state)
            measurement = trial[split]
            if time.monotonic() >= deadline:
                return "time budget reached"
            if split == "development":
                if measurement["errors"] or measurement["violations"]:
                    trial["decision"] = "development failed"
                    break
                if incumbent and task.utility(measurement["score"]) <= task.utility(incumbent[split]["score"]):
                    trial["decision"] = "no development gain"
                    break
            if split == gate:
                first = next((t[gate] for t in completed if t["accepted"]), None)
                reference = incumbent[gate] if incumbent else None
                trial["decision"] = check_promotion(task, measurement, reference, first)
                if trial["decision"] == "accepted":
                    trial["accepted"] = True
                    state["incumbent"] = trial["candidate"]
        atomic_json(path, state)
    return "time budget reached"


def evaluate_holdout(task, out):
    if not task.cases["holdout"]:
        raise ValueError("No local holdout declared; final grading is external to this run")
    out = Path(out).resolve()
    with file_lock(out / ".search.lock"):
        state = json.loads((out / "search.json").read_text(encoding="utf-8"))
        if state.get("task_hash") != task.identity or not state.get("sealed"):
            raise ValueError("Holdout requires a sealed run with the same task contract")
        if not state["incumbent"]:
            raise ValueError("No candidate passed the development and validation gates")
        path = out / "holdout.json"
        keys = {"baseline": state["baseline"], "selected": state["incumbent"]}
        report = {"kind": "local_holdout", "task_hash": task.identity, "candidates": keys,
                  "measurements": {}}
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("task_hash") != task.identity or report.get("candidates") != keys:
                raise ValueError("Holdout report belongs to different candidates")
        for key in keys.values():
            read_candidate(out, key)
            if key not in report["measurements"]:
                result = task.measure(candidate_file(out, key), "holdout", task.timeout, out)
                report["measurements"][key] = result
                atomic_json(path, report)
        return report
