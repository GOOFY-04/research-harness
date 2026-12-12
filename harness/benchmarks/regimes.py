"""Explain binary GRU sequences with training associations and local interventions.

This is an offline explainer. It uses future observations in each series and
classification targets from the training fold. No test labels or feature masks
are inputs. PyTorch, NumPy and scikit-learn are optional dependencies.
"""


def _normalize(values):
    return values / values.sum(axis=-1, keepdims=True).clip(min=1.e-100)


def _posterior(probs, mixture, transition, counts=None):
    """Forward-backward smoothing, restarting at each sequence boundary.

    When requested, accumulate expected transition counts for the M-step.
    The per-observation mixture posterior already contains the component
    prior. Divide that out before applying the temporal transition model.
    """
    import numpy as np

    likelihood = probs / mixture
    filtered = np.empty_like(probs)
    filtered[:, 0] = probs[:, 0]
    for t in range(1, probs.shape[1]):
        filtered[:, t] = _normalize((filtered[:, t - 1] @ transition) * likelihood[:, t])
    backward = np.ones_like(filtered[:, 0])
    for t in range(probs.shape[1] - 2, -1, -1):
        right = backward * likelihood[:, t + 1]
        if counts is not None:
            joint = filtered[:, t, :, None] * transition[None] * right[:, None, :]
            counts += _normalize(joint.reshape(len(joint), -1)).sum(0).reshape(transition.shape)
        backward = _normalize(right @ transition.T)
        filtered[:, t] = _normalize(filtered[:, t] * backward)
    return filtered


def _support(train, labels, inputs):
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits

    n, steps, features = train.shape
    data = train.detach().cpu().numpy().reshape(-1, features).astype(float)
    mean = data.mean(axis=0)
    scale = data.std(axis=0).clip(min=1.e-6)
    data = (data - mean) / scale
    query = inputs.detach().cpu().numpy().reshape(-1, features).astype(float)
    query = (query - mean) / scale
    targets = labels.detach().cpu().numpy().reshape(-1)
    # A single regime is also a valid model. Avoid fitting redundant mixture
    # components to a constant signal or a small alphabet of observations.
    limit = min(3, len(np.unique(data, axis=0)))
    with threadpool_limits(limits=1):
        models = [GaussianMixture(k, n_init=2, random_state=42).fit(data)
                  for k in range(1, limit + 1)]
        model = min(models, key=lambda m: m.bic(data))
        k = model.n_components
        raw = model.predict_proba(data).reshape(n, steps, k)
        hard = np.eye(k)[raw.argmax(-1)]
        counts = hard[:, :-1].reshape(-1, k).T @ hard[:, 1:].reshape(-1, k) + 1.
        transition = _normalize(counts)
        for _ in range(4):
            counts = np.ones_like(transition)
            _posterior(raw, model.weights_, transition, counts)
            transition = _normalize(counts)

        weights = _posterior(raw, model.weights_, transition).reshape(-1, k)
        signals = []
        for w in weights.T:
            reg = LogisticRegression(C=.1, max_iter=200).fit(data, targets, sample_weight=w)
            strength = np.abs(reg.coef_[0])
            # Encourage sparse support without hard assignment of a feature.
            smooth = (strength / (strength.max() + 1.e-7) + .01) ** 8
            signals.append(smooth / smooth.sum())
        prob = model.predict_proba(query).reshape(len(inputs), inputs.size(1), k)
        prior = _posterior(prob, model.weights_, transition)
        return torch.as_tensor(prior @ np.stack(signals), device=inputs.device, dtype=inputs.dtype)


def _positive_probability(head, states):
    logits = head(states.flatten(0, 1))
    if logits.shape != (states.size(0) * states.size(1), 2):
        raise ValueError("Expected two class logits per timestep")
    return logits.softmax(-1)[:, 1].reshape(states.shape[:2])


def _effects(encoder, head, inputs, horizon, batch_size):
    """Absolute changes of class probability summed over the affected window."""
    import torch
    from torch.nn import functional as F

    n, steps, features = inputs.shape
    width = min(horizon, steps)
    encoded = encoder(inputs)[0]
    # Each intervention starts from the unmodified state *before* its position.
    previous = F.pad(encoded[:, :-1], (0, 0, 1, 0)).reshape(n * steps, -1)
    average = inputs.mean(1, keepdim=True).expand_as(inputs).reshape(-1, features)
    reference = _positive_probability(head, encoded)
    windows = F.pad(inputs, (0, 0, 0, width - 1)).unfold(1, width, 1).transpose(2, 3)
    windows = windows.reshape(n * steps, width, features)
    ref = F.pad(reference, (0, width - 1)).unfold(1, width, 1).reshape(n * steps, width)
    position = torch.arange(steps, device=inputs.device)[:, None]
    offset = torch.arange(width, device=inputs.device)
    valid = (position + offset < steps).repeat(n, 1)
    outputs = []
    for feature in range(features):
        parts = []
        for start in range(0, n * steps, batch_size):
            chunk = slice(start, start + batch_size)
            init = previous[chunk].unsqueeze(0).contiguous()
            changes = []
            for replacement in (average[chunk, feature], 0.):
                trial = windows[chunk].clone()
                trial[:, 0, feature] = replacement
                prob = _positive_probability(head, encoder(trial, init)[0])
                changes.append(((prob - ref[chunk]).abs() * valid[chunk]).sum(1))
            parts.append(torch.stack(changes, -1))
        outputs.append(torch.cat(parts))
    return torch.stack(outputs, 1).reshape(n, steps, features, 2)


def _validate_inputs(encoder, head, inputs, train_inputs, train_labels, horizon, batch_size):
    import torch

    if (not isinstance(encoder, torch.nn.GRU) or encoder.num_layers != 1
            or encoder.bidirectional or not encoder.batch_first):
        raise ValueError("Expected a single-layer, unidirectional, batch-first GRU")
    if any(module.training for module in (*encoder.modules(), *head.modules())):
        raise ValueError("Call eval() on the GRU and its classification head")
    if type(horizon) is not int or type(batch_size) is not int or min(horizon, batch_size) < 1:
        raise ValueError("Expected a positive horizon and batch size")
    for tensor in (inputs, train_inputs):
        if (tensor.ndim != 3 or not tensor.numel() or tensor.size(2) != encoder.input_size
                or tensor.dtype not in (torch.float32, torch.float64) or not torch.isfinite(tensor).all()):
            raise ValueError("Expected finite float32/64 series matching the GRU inputs")
    if (train_labels.shape != train_inputs.shape[:2]
            or not ((train_labels == 0) | (train_labels == 1)).all()
            or not (train_labels == 0).any() or not (train_labels == 1).any()):
        raise ValueError("Expected both binary training classes and one label per timestep")


def regime_importance(encoder, head, inputs, train_inputs, train_labels, *,
                      horizon=8, batch_size=4096):
    """Combine a temporal mixture model and GRU sensitivity in one importance map.

    Inputs are floating tensors [example, time, feature]. The training targets
    must be binary [example, time]. Use only the training part of the fold.
    The evaluation-mode GRU must start with zeros. Its pointwise head produces
    two logits from the top hidden state. Larger scores mean stronger evidence.
    The map is retrospective and includes statistical associations, so it
    should not be interpreted as causal effects or a streaming forecast.
    """
    import torch

    _validate_inputs(encoder, head, inputs, train_inputs, train_labels, horizon, batch_size)
    with torch.no_grad():
        prior = _support(train_inputs, train_labels, inputs)
        effects = _effects(encoder, head, inputs, horizon, batch_size)
        normalized = effects / effects.amax((1, 2), keepdim=True).clamp_min(1.e-7)
        scores = .88 * prior + .12 * normalized.mean(-1)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite feature importance")
        return scores


def _adaptive_order(encoder, head, x, prior, effects, count, horizon, shortlist):
    """Update shortlisted interventions after every removal along both paths."""
    import torch

    n, steps, features = x.shape
    horizon = min(steps, horizon)
    scale = effects.amax((1, 2)).clamp_min(1.e-7)
    relative = (effects / scale[:, None, None, :]).mean(-1)
    confidence = prior.flatten(1).square()
    marginal = relative.flatten(1) * confidence
    ranks = torch.zeros_like(marginal)
    replacements = torch.cat((x.mean(1, keepdim=True).expand_as(x), torch.zeros_like(x))).flatten(1)
    # Both paths use one shared order but keep separate recurrent states.
    current = x.repeat(2, 1, 1)
    rows = torch.arange(n * 2, device=x.device)[:, None, None]
    offset = torch.arange(horizon, device=x.device)
    for step in range(count):
        ids = marginal.topk(min(shortlist, steps * features - step)).indices
        if step == 0:
            picked = ids[:, :1]
        else:
            repeated = ids.repeat(2, 1)
            times = repeated // features
            pos = times[:, :, None] + offset
            valid = pos < steps
            pos = pos.clamp_max(steps - 1)
            encoded = encoder(current)[0]
            predicted = _positive_probability(head, encoded)
            # Replay only affected windows, using the last unmodified hidden
            # state from each current sequence as the starting point.
            before = torch.nn.functional.pad(encoded[:, :-1], (0, 0, 1, 0))
            init = before[rows[:, :, 0], times].flatten(0, 1).unsqueeze(0).contiguous()
            trials = current[rows, pos]
            values = replacements.gather(1, repeated)
            trials[:, :, 0].scatter_(-1, (repeated % features).unsqueeze(-1), values.unsqueeze(-1))
            changed = encoder(trials.flatten(0, 1), init)[0]
            prob = _positive_probability(head, changed).reshape_as(pos)
            shift = ((prob - predicted[rows, pos]).abs() * valid).sum(-1).reshape(2, n, -1)
            gain = (shift / scale.T.unsqueeze(-1)).mean(0) * confidence.gather(1, ids)
            picked = ids.gather(1, gain.argmax(1, keepdim=True))
            marginal.scatter_(1, ids, gain)
        ranks.scatter_(1, picked, 1. - step / (count + 1))
        repeated = picked.repeat(2, 1)
        current.view(2 * n, -1).scatter_(1, repeated, replacements.gather(1, repeated))
        marginal.scatter_(1, picked, -1.)

    # Reserve a separate range for the selected prefix so the full map
    # preserves its order. These are ordinal scores, not probabilities.
    result = torch.where(ranks > 0, .95 + .05 * ranks, .95 * prior.flatten(1)).reshape_as(x)
    return torch.where(effects.amax((1, 2, 3))[:, None, None] > 0, result, prior)


def adaptive_regime_importance(encoder, head, inputs, train_inputs, train_labels, *,
                               fraction=.1, horizon=8, shortlist=20, batch_size=4096,
                               sequence_batch=200):
    """Rank a prefix by sequentially re-evaluating probable interventions.

    The GRU, two-class head and training data follow regime_importance.
    Each step keeps the strongest candidates by training support squared
    times relative effect. After a deletion their effects can change, so the
    next selection tests them again on the modified sequences. The requested
    fraction controls the length of the ordered prefix. The rest retain
    their training support ordering. The map is retrospective.
    """
    import torch

    _validate_inputs(encoder, head, inputs, train_inputs, train_labels, horizon, batch_size)
    if (type(fraction) not in (float, int) or not 0 < fraction < 1
            or type(shortlist) is not int or shortlist < 1
            or type(sequence_batch) is not int or sequence_batch < 1):
        raise ValueError("Invalid fraction, shortlist or sequence batch size")
    count = int(fraction * inputs[0].numel())
    if not count:
        raise ValueError("The requested fraction selects zero features")
    with torch.no_grad():
        prior = _support(train_inputs, train_labels, inputs)
        pieces = []
        for x, support in zip(inputs.split(sequence_batch), prior.split(sequence_batch)):
            effects = _effects(encoder, head, x, horizon, batch_size)
            if not torch.isfinite(effects).all() or not torch.isfinite(support).all():
                raise ValueError("Non-finite model effect or feature support")
            pieces.append(_adaptive_order(encoder, head, x, support, effects, count, horizon, shortlist))
        return torch.cat(pieces)
