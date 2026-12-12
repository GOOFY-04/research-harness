"""Rank time-series features by signed changes in the top-two class margin."""


def _ranking(predict, inputs, count, shortlist, checks):
    import torch

    n = len(inputs)
    flat = inputs.flatten(1)
    average = inputs.mean(1, keepdim=True).expand_as(inputs).reshape_as(flat)
    replacements = torch.cat((average, torch.zeros_like(flat)))
    # Two progressively masked versions share one ranking for each example.
    current = flat.repeat(2, 1)
    order = torch.zeros_like(flat, dtype=torch.long)
    i = 0
    while i < count:
        # Re-evaluate after each early deletion. Later steps amortize the
        # gradient across progressively larger groups of lower-ranked features.
        group = 1 if i < checks else 2 if i < 32 else 6 if i < 60 else 24 if i < 210 else 96
        group = min(group, count - i)
        with torch.enable_grad():
            variable = current.detach().requires_grad_(True)
            logits = predict(variable.view(2 * n, *inputs.shape[1:]))
            if logits.ndim != 2 or len(logits) != 2 * n or logits.size(1) < 2:
                raise ValueError("Expected class logits for every input")
            winner = logits.topk(2, dim=1)
            gap = winner.values[:, 0] - winner.values[:, 1]
            gradient, = torch.autograd.grad(gap.sum(), variable)
        signed = (gradient * (current - replacements)).view(2, n, -1)
        influence = (signed.relu() + .65 * (-signed).relu()).mean(0)
        if not torch.isfinite(influence).all():
            raise ValueError("Non-finite gradient attribution")
        size = min(shortlist, flat.size(1) - i) if i < checks else group
        ids = influence.masked_fill(order > 0, -1.).topk(size, sorted=True).indices
        if i < checks:
            # Keep the winning and runner-up class identities fixed for the
            # local test, even when the perturbation changes their ordering.
            chosen = ids.repeat(2, 1)
            trial = current.unsqueeze(1).expand(-1, size, -1).scatter(
                2, chosen.unsqueeze(-1), replacements.gather(1, chosen).unsqueeze(-1))
            tested = predict(trial.view(-1, *inputs.shape[1:])).view(2 * n, size, -1)
            classes = winner.indices[:, None].expand(-1, size, -1)
            pair = tested.gather(2, classes)
            change = gap[:, None] - (pair[:, :, 0] - pair[:, :, 1])
            local = (change.relu() + .6 * (-change).relu()).view(2, n, -1).mean(0)
            if not torch.isfinite(local).all():
                raise ValueError("Non-finite intervention effects")
            ids = ids.gather(1, local.argmax(1, keepdim=True))
        ranks = torch.arange(count - i, count - i - group, -1, device=inputs.device)
        order.scatter_(1, ids, ranks.expand(n, -1))
        take = ids.repeat(2, 1)
        current.scatter_(1, take, replacements.gather(1, take))
        i += group
    return order.view_as(inputs).float()


def rank_interventions(predict, inputs, *, fraction=.1, batch_size=32, shortlist=4, checks=16):
    """Return one label-free importance ranking for average and zero substitution.

    Supply a differentiable predictor with independent examples and deterministic
    logits in evaluation mode. The output has the input shape. Larger ranks mean
    greater importance. Unselected coordinates have rank zero. Use the same
    fraction for subsequent deletion tests. Set checks=0 for a gradient-only run.
    """
    import torch

    if (inputs.ndim != 3 or not inputs.numel() or not inputs.is_floating_point()
            or not torch.isfinite(inputs).all()):
        raise ValueError("Expected finite floating [example, time, feature] data")
    if (not 0 < fraction < 1 or type(batch_size) is not int or batch_size < 1
            or type(shortlist) is not int or shortlist < 1 or type(checks) is not int or checks < 0):
        raise ValueError("Invalid ranking parameters")
    count = int(fraction * inputs[0].numel())
    if not count:
        raise ValueError("The masking fraction selects zero features")
    if torch.is_inference_mode_enabled():
        raise ValueError("Gradient ranking requires autograd outside inference_mode")
    with torch.no_grad():
        return torch.cat([_ranking(predict, x, count, shortlist, checks)
                          for x in inputs.detach().split(batch_size)])
