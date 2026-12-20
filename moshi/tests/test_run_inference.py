from unittest.mock import Mock

import pytest
import torch

from moshi.run_inference import InferenceState


@pytest.fixture
def state():
    state = InferenceState.__new__(InferenceState)
    state.batch_size = 2
    state.frame_size = 1920
    state.model_type = "moshi"
    state.printer = Mock()
    state.text_tokenizer = Mock()
    state.mimi = Mock()
    state.mimi.decode.return_value = torch.zeros(state.batch_size, 1, state.frame_size)
    state.lm_gen = Mock()
    state.lm_gen.lm_model.device = "cpu"
    state.lm_gen.lm_model.delays = [0, 1]
    state.lm_gen.lm_model.dep_q = 1
    tokens = torch.zeros(state.batch_size, 2, 1, dtype=torch.long)
    state.lm_gen.step.side_effect = [None, tokens, tokens]
    return state


def test_empty_inference_input(state):
    with pytest.raises(ValueError, match="non-empty audio"):
        state.run(torch.empty(state.batch_size, 1, 0))


@pytest.mark.parametrize("length", [1, 1920, 1921])
def test_inference_keeps_partial_frame(state, length):
    audio = torch.arange(1, 1 + state.batch_size * length, dtype=torch.float32).reshape(state.batch_size, 1, length)
    state.run(audio)
    frames = [call.args[0] for call in state.mimi.encode.call_args_list]
    assert len(frames) == (length + state.frame_size - 1) // state.frame_size
    assert all(frame.shape[-1] == state.frame_size for frame in frames)
    encoded = torch.cat(frames, dim=-1)
    torch.testing.assert_close(encoded[..., :length], audio)
    assert torch.count_nonzero(encoded[..., length:]) == 0
