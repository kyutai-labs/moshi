# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from moshi.conditioners.base import ConditionFuser, TensorCondition
from moshi.conditioners.tensors import TensorConditioner


@pytest.mark.parametrize("learn_padding", [False, True])
def test_empty_condition_padding(learn_padding):
    conditioner = TensorConditioner(
        dim=3, output_dim=4, device="cpu", pad_empty=True, learn_padding=learn_padding)
    if conditioner.learnt_padding is not None:
        with torch.no_grad():
            conditioner.learnt_padding.fill_(0.5)

    inputs = TensorCondition.from_tensor(torch.empty(2, 0, 3))
    result = conditioner(conditioner.prepare(inputs))

    assert result.condition.shape == (2, 1, 4)
    assert result.mask.shape == (2, 1)
    assert result.mask.dtype == torch.bool
    assert not result.mask.any()
    expected = torch.full((2, 1, 4), 0.5 if learn_padding else 0.0)
    torch.testing.assert_close(result.condition, expected)

    fuser = ConditionFuser({"sum": ["voice"], "cross": [], "prepend": []})
    torch.testing.assert_close(fuser.get_sum({"voice": result}), expected)


@pytest.mark.parametrize("learn_padding", [False, True])
def test_empty_condition_without_padding(learn_padding):
    conditioner = TensorConditioner(
        dim=3, output_dim=4, device="cpu", pad_empty=False, learn_padding=learn_padding)
    inputs = TensorCondition.from_tensor(torch.empty(2, 0, 3))
    result = conditioner(conditioner.prepare(inputs))
    assert result.condition.shape == (2, 0, 4)
    assert result.mask.shape == (2, 0)
    assert result.mask.dtype == torch.bool


@pytest.mark.parametrize("learn_padding", [False, True])
def test_nonempty_condition_padding(learn_padding):
    conditioner = TensorConditioner(
        dim=3, output_dim=4, device="cpu", pad_empty=True, learn_padding=learn_padding)
    if conditioner.learnt_padding is not None:
        with torch.no_grad():
            conditioner.learnt_padding.fill_(0.5)

    tensor = torch.ones(2, 2, 3)
    mask = torch.tensor([[True, False], [False, True]])
    result = conditioner(conditioner.prepare(TensorCondition(tensor, mask)))
    assert torch.equal(result.mask, mask)
    torch.testing.assert_close(result.condition[mask], conditioner.output_proj(tensor)[mask])
    expected = torch.full((2, 4), 0.5 if learn_padding else 0.0)
    torch.testing.assert_close(result.condition[~mask], expected)
