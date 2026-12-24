# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from moshi.quantization.vq import ResidualVectorQuantizer, SplitResidualVectorQuantizer


@pytest.mark.parametrize("kind,output_dim", [
    ("identity", 4), ("projected", 6), ("forced", 4), ("split", 6),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quantizer_decode_empty_codes(kind, output_dim, dtype):
    kwargs = dict(dimension=4, output_dimension=output_dim, n_q=3, bins=8)
    if kind == "split":
        quantizer = SplitResidualVectorQuantizer(**kwargs)
    else:
        quantizer = ResidualVectorQuantizer(force_projection=kind == "forced", **kwargs)
    quantizer = quantizer.to(dtype=dtype).eval()

    with torch.no_grad():
        nonempty = torch.zeros(2, 3, 2, dtype=torch.long)
        expected = quantizer.decode(nonempty)
        assert expected.shape == (2, output_dim, 2)
        codes = quantizer.encode(torch.empty(2, 4, 0, dtype=dtype))
        assert codes.shape == (2, 3, 0)
        assert codes.dtype == torch.int64
        decoded = quantizer.decode(codes)
        assert decoded.shape == (2, output_dim, 0)
        assert decoded.dtype == dtype
        assert decoded.device == codes.device

        # Empty decoding should not change subsequent ordinary decoding.
        torch.testing.assert_close(quantizer.decode(nonempty), expected)


def test_projected_empty_decode_autocast():
    quantizer = ResidualVectorQuantizer(
        dimension=4, output_dimension=6, n_q=2, bins=8,
    ).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        regular = quantizer.decode(torch.zeros(2, 2, 1, dtype=torch.long))
        empty = quantizer.decode(torch.zeros(2, 2, 0, dtype=torch.long))
    assert empty.shape == (2, 6, 0)
    assert empty.dtype == regular.dtype
