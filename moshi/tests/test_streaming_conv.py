# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torch.nn import functional as F

from moshi.modules.conv import StreamingConv1d


@pytest.mark.parametrize("kernel,stride,dilation", [(5, 1, 1), (8, 2, 1), (3, 1, 3)])
@torch.no_grad()
def test_replicate_padding_short_chunks(kernel, stride, dilation):
    """Replicated left padding needs only the first sample, not a full history."""
    layer = StreamingConv1d(2, 3, kernel, stride, dilation=dilation,
                            causal=True, pad_mode="replicate")
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(2, 2, 16, generator=generator)
    padding = (kernel - 1) * dilation + 1 - stride

    # Independent reference: replicate pad, then apply the underlying convolution.
    expected = layer.conv(F.pad(x, (padding, 0), mode="replicate"))
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(layer(x[..., :stride]), expected[..., :1])

    with layer.streaming(batch_size=2):
        outputs = [layer(chunk) for chunk in x.split(stride, dim=-1)]
    torch.testing.assert_close(torch.cat(outputs, dim=-1), expected)


@torch.no_grad()
def test_replicate_padding_short_chunk_reset_and_mask():
    """Reset batch rows replicate their own first active sample, not stale history."""
    layer = StreamingConv1d(1, 1, 5, causal=True, pad_mode="replicate", bias=False)
    layer.conv.conv.weight.fill_(1)
    initial = torch.tensor([[[1., 2., 3., 4.]], [[5., 6., 7., 8.]]])
    resumed = torch.tensor([[[9.]], [[10.]]])

    with layer.streaming(batch_size=2):
        layer(initial)
        layer.reset_streaming(torch.tensor([True, False]))
        layer.set_exec_mask(torch.tensor([False, True]))
        layer(torch.tensor([[[99.]], [[11.]]]))
        layer.set_exec_mask(torch.tensor([True, True]))
        actual = layer(resumed)

    # Row 0 is a new stream, row 1 has retained the prior four actual samples.
    expected = layer.conv(torch.tensor([[[9., 9., 9., 9., 9.]], [[6., 7., 8., 11., 10.]]]))
    torch.testing.assert_close(actual, expected)
