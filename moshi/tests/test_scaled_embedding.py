import pytest
import torch

from moshi.models.lm_utils import ScaledEmbedding


def test_custom_zero_idx_embeds_zero():
    torch.manual_seed(0)
    embed = ScaledEmbedding(8, 4, zero_idx=-2)
    tokens = torch.tensor([[0, -2, 1]])
    out = embed(tokens)
    assert out.shape == (1, 3, 4)
    assert torch.equal(out[0, 1], torch.zeros(4))
    assert not torch.equal(out[0, 0], out[0, 2])


def test_demux_still_requires_default_zero_idx():
    with pytest.raises(AssertionError):
        ScaledEmbedding(8, 4, zero_idx=-2, demux_second_stream=True)
