import torch

from moshi.conditioners.base import ConditionAttributes, TensorCondition


def test_tensor_attributes_returns_tensor_keys():
    attrs = ConditionAttributes(
        text={"genre": "rock"},
        tensor={"speaker": TensorCondition.from_tensor(torch.zeros(1, 2, 3))},
    )
    assert list(attrs.text_attributes) == ["genre"]
    assert list(attrs.tensor_attributes) == ["speaker"]
