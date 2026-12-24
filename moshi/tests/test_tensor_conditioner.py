# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from moshi.conditioners.base import ConditionAttributes, ConditionProvider, TensorCondition
from moshi.conditioners.tensors import TensorConditioner


@pytest.mark.parametrize("force_linear,learn_padding", [
    (False, False), (True, False), (False, True), (True, True),
])
def test_tensor_conditioner_prepare(force_linear, learn_padding):
    conditioner = TensorConditioner(
        dim=3, output_dim=3, device="cpu",
        force_linear=force_linear, learn_padding=learn_padding,
    )
    provider = ConditionProvider({"voice": conditioner})
    tensor = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    mask = torch.tensor([[True, False]])
    inputs = [ConditionAttributes(tensor={"voice": TensorCondition(tensor, mask)})]
    result = provider.prepare_and_provide(inputs)["voice"]

    assert torch.equal(result.mask, mask)
    expected = conditioner.output_proj(tensor)[mask]
    torch.testing.assert_close(result.condition[mask], expected)
    if learn_padding:
        expected_padding = conditioner.learnt_padding.reshape(1, 3)
    else:
        expected_padding = torch.zeros(1, 3)
    torch.testing.assert_close(result.condition[~mask], expected_padding)


def test_parameterless_tensor_conditioner_device_move():
    conditioner = TensorConditioner(
        dim=3, output_dim=3, device="cpu", force_linear=False, learn_padding=False,
    )
    assert not list(conditioner.parameters())
    assert not conditioner.state_dict()
    conditioner.load_state_dict({}, strict=True)

    inputs = TensorCondition.from_tensor(torch.ones(1, 2, 3))
    # The meta device exercises module moves without requiring GPU hardware.
    conditioner.to("meta")
    prepared = conditioner.prepare(inputs)
    assert prepared.tensor.device.type == "meta"
    assert prepared.mask.device.type == "meta"

    conditioner.to_empty(device="cpu")
    prepared = conditioner.prepare(inputs)
    torch.testing.assert_close(prepared.tensor, inputs.tensor)
    assert torch.equal(prepared.mask, inputs.mask)
    assert not conditioner.state_dict()
