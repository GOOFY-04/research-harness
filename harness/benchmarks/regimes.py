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
    with torch.no_grad():
        prior = _support(train_inputs, train_labels, inputs)
        effects = _effects(encoder, head, inputs, horizon, batch_size)
        normalized = effects / effects.amax((1, 2), keepdim=True).clamp_min(1.e-7)
        scores = .88 * prior + .12 * normalized.mean(-1)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite feature importance")
        return scores
