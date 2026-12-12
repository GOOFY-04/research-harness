import pytest

from harness.benchmarks.cpd import deletion_curves
from harness.benchmarks.interventions import rank_interventions


def test_signed_order_and_gradients_are_independent_of_batching():
    th = pytest.importorskip("torch")
    x = th.tensor([[[4., 3., -6., 2.], [-4., -3., 6., -2.]]]).repeat(3, 1, 1)
    x.requires_grad_()
    weights = th.nn.Parameter(th.ones(4))

    def predictor(batch):
        z = batch[:, 0, :] @ weights + .5
        return th.stack((z, -z), dim=1)

    result = rank_interventions(predictor, x, fraction=.5, batch_size=2)
    assert th.equal(result, rank_interventions(predictor, x, fraction=.5, batch_size=1))
    # +4 supports the winning class more than the discounted -6. Removing
    # +4 changes the winner. The next feature should support the new winner.
    assert result[0, 0, 0] == 4 and result[0, 0, 2] == 3
    assert (result.flatten(1).sort().values == th.tensor([0, 0, 0, 0, 1, 2, 3, 4])).all()
    assert x.grad is None and weights.grad is None and not result.requires_grad
    curves = deletion_curves(predictor, x, result, fraction=.5)
    assert len(curves["curves"]["Average"]) == 4
    assert curves["curves"]["Average"] == pytest.approx(curves["curves"]["Zeros"])


def test_finite_replacement_corrects_saturated_gradient():
    th = pytest.importorskip("torch")
    x = th.tensor([[[5., .5], [-5., -.5]]])

    def predictor(batch):
        z = batch[:, 0, 0].tanh() + batch[:, 0, 1]
        return th.stack((z, -z), dim=1)

    assert rank_interventions(predictor, x, fraction=.25, checks=0)[0, 0, 1] == 1
    assert rank_interventions(predictor, x, fraction=.25)[0, 0, 0] == 1


def test_grouped_tail_never_reuses_a_coordinate():
    th = pytest.importorskip("torch")
    model = th.nn.Sequential(th.nn.Flatten(), th.nn.Linear(96, 3))
    x = th.randn(3, 12, 8)
    out = rank_interventions(model, x, fraction=.875, batch_size=2, shortlist=120, checks=2)
    assert th.equal(out.flatten(1).topk(84).values, th.arange(84, 0, -1).expand(3, -1))
    with pytest.raises(ValueError):
        rank_interventions(model, x, shortlist=0)
    with pytest.raises(ValueError):
        rank_interventions(model, x, fraction=.0001)
    with th.inference_mode(), pytest.raises(ValueError, match="autograd"):
        rank_interventions(model, x)
    with pytest.raises(ValueError, match="class logits"):
        rank_interventions(lambda batch: batch, x)
