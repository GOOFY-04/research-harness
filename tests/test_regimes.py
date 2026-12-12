from itertools import product

import pytest

from harness.benchmarks.regimes import _effects, _posterior, regime_importance


def test_state_smoothing_matches_enumerating_all_paths():
    np = pytest.importorskip("numpy")
    initial = np.array([.3, .7])
    transition = np.array([[.95, .05], [.13, .87]])
    observations = np.array([[[.2, .8], [.9, .1], [.6, .4]],
                             [[.6, .4], [.1, .9], [.2, .8]]])
    counts = np.zeros_like(transition)
    actual = _posterior(observations, initial, transition, counts)
    expected = np.zeros_like(observations)
    pairs = np.zeros_like(transition)
    for i, signal in enumerate(observations):
        paths = {}
        for path in product(range(2), repeat=3):
            weight = signal[0, path[0]]
            for j, (a, b) in enumerate(zip(path, path[1:]), start=1):
                weight *= transition[a, b] * signal[j, b] / initial[b]
            paths[path] = weight
        for path, weight in paths.items():
            mass = weight / sum(paths.values())
            for t, state in enumerate(path):
                expected[i, t, state] += mass
            for a, b in zip(path, path[1:]):
                pairs[a, b] += mass
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(counts, pairs)


def _model(torch):
    return (torch.nn.GRU(2, 3, batch_first=True).double().eval(),
            torch.nn.Linear(3, 2).double().eval())


def test_cached_effects_match_full_sequence_including_endpoints():
    th = pytest.importorskip("torch")
    encoder, head = _model(th)
    x = th.arange(16, dtype=th.float64).reshape(2, 4, 2) / 7 - 1
    original = x.clone()

    def probability(data):
        return head(encoder(data)[0]).softmax(-1)[..., 1]

    with th.no_grad():
        ref = probability(x)
        actual = _effects(encoder, head, x, horizon=2, batch_size=3)
        for time, feature in product(range(4), range(2)):
            for k, fill in enumerate((x[:, :, feature].mean(1), 0.)):
                trial = x.clone()
                trial[:, time, feature] = fill
                expected = (probability(trial) - ref).abs()[:, time:time + 2].sum(1)
                th.testing.assert_close(actual[:, time, feature, k], expected)
        th.testing.assert_close(_effects(encoder, head, x, 99, 32), _effects(encoder, head, x, 4, 2))
    assert th.equal(original, x)


def test_explanations_do_not_mix_query_sequences_or_backpropagate():
    th = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    encoder, head = _model(th)
    data = th.randn(12, 6, 2, dtype=th.float64, generator=th.Generator().manual_seed(8))
    labels = (data[..., 0] > 0).long()
    x = data[10:].clone().requires_grad_()
    y = regime_importance(encoder, head, x, data[:10], labels[:10])
    single = regime_importance(encoder, head, x[:1], data[:10], labels[:10], batch_size=2)
    th.testing.assert_close(y[:1], single)
    assert y.shape == x.shape and (y >= 0).all() and (y <= 1).all()
    assert y[..., 0].mean() > y[..., 1].mean()
    assert not y.requires_grad and x.grad is None
    assert all(p.grad is None for p in encoder.parameters())


def test_constant_signals_and_single_timestep_are_finite():
    th = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    encoder, head = _model(th)
    x = th.zeros(4, 1, 2, dtype=th.float64)
    result = regime_importance(encoder, head, x[:1], x, th.tensor([[0], [1], [0], [1]]))
    th.testing.assert_close(result, th.full_like(result, .44), atol=1.e-8, rtol=0.)


def test_reject_invalid_explanation_contracts():
    th = pytest.importorskip("torch")
    encoder, head = _model(th)
    x = th.zeros(2, 3, 2, dtype=th.float64)
    labels = th.ones(2, 3)
    with pytest.raises(ValueError, match="binary"):
        regime_importance(encoder, head, x, x, labels)
    with pytest.raises(ValueError, match="positive"):
        regime_importance(encoder, head, x, x, labels, horizon=0)
    with pytest.raises(ValueError, match="finite"):
        regime_importance(encoder, head, x + float("nan"), x, labels)
    with pytest.raises(ValueError, match="eval"):
        regime_importance(encoder, head.train(), x, x, labels)
    with pytest.raises(ValueError, match="unidirectional"):
        regime_importance(th.nn.GRU(2, 2, bidirectional=True), head.eval(), x, x, labels)
