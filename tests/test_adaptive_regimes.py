import pytest

from harness.benchmarks.regimes import _adaptive_order, _effects, adaptive_regime_importance


def _model(torch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        encoder = torch.nn.GRU(2, 4, batch_first=True).double().eval()
        head = torch.nn.Linear(4, 2).double().eval()
    return encoder, head


def test_shortlist_matches_exhaustive_intervention_on_both_modified_sequences():
    th = pytest.importorskip("torch")
    encoder, head = _model(th)
    x = th.tensor([[[.7, .2], [-2., .1], [1.7, -.5], [-.2, .4]]], dtype=th.float64)
    prior = th.tensor([[[.4, .6], [.8, .2], [.7, .3], [.2, .8]]], dtype=th.float64)
    horizon = 2
    count = 5

    def predict(batch):
        return head(encoder(batch)[0]).softmax(-1)[:, :, 1]

    with th.no_grad():
        effects = _effects(encoder, head, x, horizon, 9)
        values = _adaptive_order(encoder, head, x, prior, effects, count, horizon, 20)
        # Independent reference: re-run complete sequences for every possible
        # remaining intervention. The temporal mean stays fixed across steps.
        current = x.repeat(2, 1, 1)
        replacements = th.cat([x.mean(1, keepdim=True).expand_as(x), th.zeros_like(x)])
        scale = effects.amax((0, 1, 2))
        order = []
        for _ in range(count):
            ref = predict(current)
            gains = {}
            for j in range(x[0].numel()):
                if j in order:
                    continue
                t, f = divmod(j, 2)
                trial = current.clone()
                trial[:, t, f] = replacements[:, t, f]
                delta = (predict(trial) - ref).abs()[:, t:t + horizon].sum(1)
                gains[j] = float((delta / scale).mean() * prior[0, t, f] ** 2)
            selected = max(gains, key=gains.get)
            order.append(selected)
            t, f = divmod(selected, 2)
            current[:, t, f] = replacements[:, t, f]
        assert values.flatten().topk(count).indices.tolist() == order
        assert values.max() <= 1 and values.min() >= 0


def test_adaptive_outputs_are_independent_of_sequence_batch_size():
    th = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    encoder, head = _model(th)
    generator = th.Generator().manual_seed(31)
    train = th.randn(16, 5, 2, generator=generator, dtype=th.float64)
    labels = (train[..., 0] > 0).long()
    x = th.randn(3, 4, 2, generator=generator, dtype=th.float64, requires_grad=True)
    original = x.detach().clone()
    inputs = encoder, head, x, train, labels
    a = adaptive_regime_importance(*inputs, fraction=.5, horizon=3, shortlist=3)
    b = adaptive_regime_importance(*inputs, fraction=.5, horizon=3, shortlist=3,
                                   batch_size=5, sequence_batch=1)
    th.testing.assert_close(a, b)
    assert th.equal(x, original) and x.grad is None and not a.requires_grad
    assert a.shape == x.shape and th.isfinite(a).all()


def test_zero_effects_preserve_training_support():
    th = pytest.importorskip("torch")
    encoder, head = _model(th)
    x = th.zeros(2, 3, 2, dtype=th.float64)
    prior = th.tensor([.3, .7], dtype=x.dtype).expand_as(x)
    with th.no_grad():
        effects = th.zeros(2, 3, 2, 2, dtype=x.dtype)
        values = _adaptive_order(encoder, head, x, prior, effects, 4, 2, 8)
    assert th.equal(prior, values)


def test_invalid_adaptive_configuration():
    th = pytest.importorskip("torch")
    encoder, head = _model(th)
    x = th.ones(2, 3, 2, dtype=th.float64)
    labels = th.tensor([[0, 1, 1], [1, 1, 0]])
    for config in ({"shortlist": 0}, {"sequence_batch": -1}, {"fraction": 1.5}, {"fraction": .01}):
        with pytest.raises(ValueError):
            adaptive_regime_importance(encoder, head, x, x, labels, **config)
