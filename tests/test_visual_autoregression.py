import pytest

torch = pytest.importorskip("torch")

from harness.benchmarks.visual_autoregression import VisualAutoregressor


def test_observed_patches_never_make_output_tokens_visible_early():
    torch.manual_seed(7)
    book = torch.randn(9, 4)
    model = VisualAutoregressor(8, book, length=16, width=16, heads=4, depth=1,
                                 visual_grid=(2, 2)).eval()
    observed = torch.randn(1, 4, 4)
    prompt = torch.tensor([[1, 8, 9, 10, 11, 2, 3, 4]])
    changed = prompt.clone()
    changed[0, -2:] = torch.tensor([5, 6])
    with torch.inference_mode():
        first = model(prompt, observed)
        second = model(changed, observed)
    torch.testing.assert_close(first[:, :6], second[:, :6])
    assert not torch.equal(first[:, 6:], second[:, 6:])
    image = model.decode(torch.tensor([[0, 2, 1]]), 4, (8, 17))
    assert image.shape == (1, 4)
    assert torch.all((8 <= image) & (image < 17))
