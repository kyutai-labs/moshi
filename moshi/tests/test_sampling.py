import pytest
import torch

from moshi.utils import sampling


@pytest.mark.parametrize("shape", [(0, 5), (2, 0, 5), (0, 3, 5)])
@pytest.mark.parametrize("options", [{}, {"top_k": 2}, {"top_p": 0.8}])
def test_sampling_empty_batch(shape, options):
    tokens = sampling.sample_token(torch.empty(shape), use_sampling=True, **options)
    assert tokens.shape == shape[:-1]
    assert tokens.dtype == torch.long


@pytest.mark.parametrize("replacement", [False, True])
def test_multinomial_preserves_sample_count(replacement):
    result = sampling.multinomial(torch.empty(3, 0, 5), 2, replacement=replacement)
    assert result.shape == (3, 0, 2)
    assert sampling.multinomial(torch.ones(5), 2, replacement=replacement).shape == (2,)


@pytest.mark.parametrize(
    "p, expected",
    [(0.0, 1), (0.5, 1), (0.6, 2), (0.875, 2), (0.9, 3), (1.0, 3)],
)
def test_top_p_keeps_smallest_prefix(monkeypatch, p, expected):
    # Inspect the distribution directly so this test never depends on a lucky draw.
    def draw(weights, num_samples):
        assert num_samples == 1
        assert (weights > 0).sum(-1).tolist() == [expected, expected]
        torch.testing.assert_close(weights.sum(-1), torch.ones(2))
        return weights.argmax(-1, keepdim=True)

    monkeypatch.setattr(sampling, "multinomial", draw)
    probs = torch.tensor([[0.125, 0.5, 0.375], [0.5, 0.375, 0.125]])
    assert sampling.sample_top_p(probs, p).tolist() == [[1], [0]]


def test_top_p_one_preserves_low_precision_tail(monkeypatch):
    def draw(weights, num_samples):
        assert weights[0, -1] > 0
        return weights.argmax(-1, keepdim=True)

    monkeypatch.setattr(sampling, "multinomial", draw)
    sampling.sample_top_p(torch.tensor([[1.0, 0.0001]], dtype=torch.float16), 1.0)


def test_top_p_single_candidate():
    tokens = sampling.sample_top_p(torch.ones(2, 3, 1), 0.5)
    assert torch.equal(tokens, torch.zeros(2, 3, 1, dtype=torch.long))
