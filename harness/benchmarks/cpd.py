"""Compute ResearchGym time-series CPD for one fixed ranking and both substitutions.

PyTorch is optional. As with the upstream cumulative_difference function, the
predictor takes a batch of time series and returns unnormalized class logits.
"""
import hashlib
import math

SUBSTITUTIONS = ("Average", "Zeros")


def _probabilities(predict, inputs, classes=None):
    logits = predict(inputs)
    if (logits.ndim != 2 or len(logits) != len(inputs) or logits.size(1) < 2
            or classes is not None and logits.size(1) != classes):
        raise ValueError("Expected one vector of class logits per example")
    return logits.float().softmax(-1)


def deletion_curves(predict, inputs, importance, *, fraction=0.1, batch_size=64, step_batch=8):
    """Return mean absolute probability increments, averaged over classes and examples.

    Both substitutions share a single CPU top-k ranking per sample. Mask positions
    1..k simultaneously for each k in a chunk. Retain the last probability across
    chunks so the first increment in the next chunk is measured against k, not 0.
    The predictor must be in evaluation mode and independent across examples.
    """
    import torch

    if (inputs.ndim != 3 or not inputs.numel() or inputs.shape != importance.shape
            or not inputs.is_floating_point() or not importance.is_floating_point()):
        raise ValueError("Expected matching nonempty float [example, time, feature] tensors")
    if (not math.isfinite(fraction) or not 0 < fraction < 1 or
            any(type(x) is not int or x < 1 for x in (batch_size, step_batch))):
        raise ValueError("Invalid fraction or batch size")
    steps = int(fraction * inputs[0].numel())
    if steps == 0:
        raise ValueError("The masking fraction selects zero features")
    if not torch.isfinite(inputs).all() or not torch.isfinite(importance).all():
        raise ValueError("Non-finite input or importance")
    totals = {k: torch.zeros(steps, device=inputs.device, dtype=torch.float64) for k in SUBSTITUTIONS}
    ranking = hashlib.sha256()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start:start + batch_size]
            values = importance[start:start + batch_size].flatten(1).cpu()
            order = values.topk(steps, sorted=True).indices.contiguous()
            ranking.update(order.numpy().astype("<i8", copy=False).tobytes())
            flat = batch.flatten(1)
            rank = torch.full_like(flat, steps, dtype=torch.long)
            rank.scatter_(1, order.to(batch.device), torch.arange(steps, device=batch.device).expand(len(batch), -1))
            original = _probabilities(predict, batch)
            avg = batch.mean(1, keepdim=True).expand_as(batch).reshape_as(flat)
            for key, substitute in (("Average", avg), ("Zeros", 0.0)):
                last = original
                for i in range(0, steps, step_batch):
                    end = min(i + step_batch, steps)
                    indices = torch.arange(i, end, device=batch.device)
                    mask = rank.unsqueeze(0) <= indices[:, None, None]
                    masked = torch.where(mask, substitute, flat).reshape(-1, *batch.shape[1:])
                    prob = _probabilities(predict, masked, original.size(1)).view(end - i, len(batch), -1)
                    diffs = torch.diff(torch.cat((last.unsqueeze(0), prob)), dim=0)
                    totals[key][i:end] += diffs.abs().mean(-1).sum(-1, dtype=torch.float64)
                    last = prob[-1]
    curves = {k: (v / len(inputs)).tolist() for k, v in totals.items()}
    if not all(math.isfinite(x) for v in curves.values() for x in v):
        raise ValueError("Non-finite predictions")
    return {"ranking_sha256": ranking.hexdigest(), "curves": curves}
