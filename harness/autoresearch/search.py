"""Choose a parent and propose a candidate using public observations."""
import json
import math
import random
import re

from harness.core.io import strip_outer_fence
from harness.core.llm import IncompleteModelResponse
from .task import fingerprint


class InvalidProposal(ValueError):
    """The provider replied, but its proposed edit cannot enter the search."""


def replacement_source(answer, parent):
    """Accept raw source or a single complete Markdown code block with surrounding prose."""
    lines = answer.splitlines()
    blocks = []
    fence, start = None, 0
    for index, line in enumerate(lines):
        if fence:
            if line.strip() == fence:
                blocks.append("\n".join(lines[start:index]))
                fence = None
        else:
            match = re.fullmatch(r"\s*(`{3,}|~{3,})[\w.+-]*\s*", line)
            if match:
                fence, start = match[1], index + 1
    if fence or len(blocks) > 1:
        raise InvalidProposal("Return one complete replacement source block")
    source = blocks[0] if blocks else answer
    if not source.strip():
        raise InvalidProposal("Model returned an empty source file")
    return source.rstrip("\r\n") + ("\n" if parent.endswith("\n") else "")


def select_strategy(requested, completed):
    if requested != "adaptive":
        return requested
    recent = completed[-2:]
    if len(recent) < 2 or any(t["accepted"] for t in recent):
        return "iterative"
    # Give a stalled population a fresh starting point after two wide probes.
    if all(t["strategy"] == "evolution" for t in recent):
        return "random"
    return "evolution"


def elites(task, trials):
    usable = [t for t in trials if t.get("development", {}).get("score") is not None]
    return sorted(usable, key=lambda t: (len(t["development"]["violations"]),
                  -task.utility(t["development"]["score"]), t["number"]))[:6]


def parents(archive, incumbent, strategy, rng):
    if strategy in ("iterative", "random") or not archive:
        return [incumbent]
    first = rng.choices(archive, weights=range(len(archive), 0, -1))[0]["candidate"]
    others = [t["candidate"] for t in archive if t["candidate"] != first]
    return [first, rng.choice(others)] if others else [first]


def discrete_proposal(task, strategy, seeds, seen, rng):
    base = seeds[0]["parameters"]
    axes = [key for key, choices in task.space.items() if len(choices) > 1]

    def candidate(params):
        return {"parameters": params, "files": seeds[0]["files"]}

    if strategy == "iterative":
        neighbors = [(key, value) for key in axes for value in task.space[key]
                     if fingerprint(value) != fingerprint(base[key])]
        rng.shuffle(neighbors)
        for key, value in neighbors:
            child = candidate({**base, key: value})
            if fingerprint(child) not in seen:
                return child
    if strategy == "evolution" and axes:
        for _ in range(24):
            params = {k: rng.choice(seeds)["parameters"][k] for k in base}
            for axis in rng.sample(axes, rng.randint(1, min(3, len(axes)))):
                params[axis] = rng.choice(task.space[axis])
            child = candidate(params)
            if fingerprint(child) not in seen:
                return child
    # A permutation visits unseen configurations even near exhaustion, without
    # constructing the Cartesian product. A single trajectory can restart here.
    size = math.prod(len(choices) for choices in task.space.values())
    offset = rng.randrange(size)
    stride = rng.randrange(1, size + 1)
    while math.gcd(stride, size) != 1:
        stride = stride % size + 1
    for i in range(min(size, len(seen) + 1)):
        index = (offset + i * stride) % size
        params = {}
        for key, choices in task.space.items():
            index, digit = divmod(index, len(choices))
            params[key] = choices[digit]
        child = candidate(params)
        if fingerprint(child) not in seen:
            return child
    return None


def shortlist(task, strategy, seeds, seen, rng):
    blocked = set(seen)
    options = []
    for policy in (strategy, strategy, "random", strategy, "random", strategy):
        child = discrete_proposal(task, policy, seeds, blocked, rng)
        if child is None:
            break
        options.append(child)
        blocked.add(fingerprint(child))
    return options


def model_proposal(task, client, strategy, seeds, recent, remaining, options=None, source_memory=None):
    instructions = {
        "iterative": "Refine one mechanism in the leading candidate.",
        "evolution": "Combine useful mechanisms from the parents and test a distinct mutation.",
        "random": "Test an independent hypothesis outside the current search trajectory.",
    }
    history = []
    for trial in recent:
        dev = trial.get("development", {})
        feedback = trial["decision"]
        if feedback.startswith("validation"):
            feedback = "failed independent validation"
        history.append({"hypothesis": trial["hypothesis"], "parameters": trial.get("parameters"),
                        "development": dev.get("metrics"), "failed_constraints": dev.get("violations"),
                        "feedback": feedback, "execution_errors": dev.get("errors")})
        excerpt = (source_memory or {}).get(trial.get("candidate"))
        if excerpt:
            history[-1]["source_excerpt"] = excerpt
    request = {"task": task.description, "objective": [task.direction, task.metric],
               "constraints_per_case": task.constraints, "choices": task.space,
               "policy": instructions[strategy], "seconds_left": round(remaining, 2),
               "parents": seeds, "public_history": history}
    system = ("Propose one measurable research change. Return one JSON object with hypothesis "
              "(a short testable prediction), parameters (changed choices only) and files "
              "(full text of changed declared files only). Omitted fields in parameters and "
              "files are inherited from the first parent. Use the execution feedback and respect "
              "the task constraints. Only the evaluator can assign a score.")
    single_source = not task.space and len(task.baseline["files"]) == 1
    if options is not None:
        request["candidates"] = [{"id": i, "parameters": child["parameters"]}
                                 for i, child in enumerate(options, 1)]
        system = ('Choose one of the unseen candidates for the next experiment. Respond with '
                  'exactly one JSON object, e.g. {"choice": 1, "hypothesis": "A short prediction"}. '
                  'choice must be an integer ID from candidates. Use the measured public history.')
    if single_source:
        name = next(iter(task.baseline["files"]))
        source_text = "\n\n".join(p["files"][name] for p in seeds)
        system = ("You are editing one source file. Return the complete new source as a single code block. "
                  "Use the current language and interface. Omit the explanation. The evaluator tests the code.")
        prompt = (f"{task.description.strip()}\nObjective: {task.direction} {task.metric}. "
                  f"Constraints: {task.constraints}.\n{instructions[strategy]}\n"
                  f"Previous public measurements: {json.dumps(history, ensure_ascii=False)}\n\n"
                  f"Parent source:\n{source_text}\n\nWrite the revised source.")
    else:
        prompt = json.dumps(request, ensure_ascii=False)
    try:
        answer = client.create(model=client.model, max_tokens=client.max_tokens, system=system,
                               messages=[{"role": "user", "content": prompt}])
    except IncompleteModelResponse as exc:
        if exc.reason not in ("length", "max_tokens"):
            raise
        raise InvalidProposal("Response exceeded the output budget; return a shorter complete proposal") from exc
    if single_source:
        source = replacement_source(answer, seeds[0]["files"][name])
        return {"parameters": {}, "files": {name: source}}, f"Test a model-written replacement for {name}."
    try:
        decoded = json.loads(strip_outer_fence(answer, ("json",)))
    except ValueError as exc:
        raise InvalidProposal("Model proposal is not valid JSON") from exc
    if not isinstance(decoded, dict) or not isinstance(decoded.get("hypothesis"), str):
        raise InvalidProposal("Model proposal needs a hypothesis")
    hypothesis = decoded["hypothesis"].strip()
    if not hypothesis:
        raise InvalidProposal("Empty proposal hypothesis")
    if options is not None:
        index = decoded.get("choice")
        if type(index) is not int or not 1 <= index <= len(options):
            raise InvalidProposal("Model did not choose a shortlisted candidate")
        return options[index - 1], hypothesis
    child = {}
    for field in ("parameters", "files"):
        update = decoded.get(field, {})
        if not isinstance(update, dict):
            raise InvalidProposal(f"Invalid proposal field: {field}")
        child[field] = {**seeds[0][field], **update}
    try:
        task.validate(child)
    except ValueError as exc:
        raise InvalidProposal(str(exc)) from exc
    return child, hypothesis


def trial_rng(seed, number):
    return random.Random(f"{seed}/{number}")
