import pytest
import torch

from moshi.modules.rope import RotaryEmbedding
from moshi.modules.transformer import StreamingMultiheadAttention
from moshi.utils.compile import CUDAGraphed, no_compile


@pytest.mark.parametrize('chunks', [(1,) * 12, (2,) * 6, (3,) * 4, (2, 1, 6, 3)])
@pytest.mark.parametrize('context', [1, 4])
@torch.no_grad()
def test_chunked_causal_attention_matches_offline(chunks, context):
    torch.manual_seed(42)
    attention = StreamingMultiheadAttention(8, 2, causal=True, context=context)
    x = torch.randn(2, sum(chunks), 8)
    expected = attention(x, x, x)
    with attention.streaming(2):
        actual = torch.cat([attention(chunk, chunk, chunk) for chunk in x.split(chunks, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_chunked_attention_with_paused_and_reset_batch():
    torch.manual_seed(42)
    attention = StreamingMultiheadAttention(8, 2, causal=True, context=4)
    prefix = torch.randn(2, 6, 8)
    paused = torch.randn(2, 2, 8)
    suffix = torch.randn(2, 2, 8)
    final = torch.randn(2, 3, 8)
    first = torch.cat([prefix[:1], suffix[:1], final[:1]], dim=1)
    second = torch.cat([prefix[1:], paused[1:], suffix[1:]], dim=1)
    expected_first = attention(first, first, first)
    expected_second = attention(second, second, second)
    expected_reset = attention(final[1:], final[1:], final[1:])
    with attention.streaming(2):
        for chunk in prefix.split(2, dim=1):
            attention(chunk, chunk, chunk)
        attention.set_exec_mask(torch.tensor([False, True]))
        attention(paused, paused, paused)
        attention.set_exec_mask(torch.tensor([True, True]))
        actual_suffix = attention(suffix, suffix, suffix)
        attention.reset_streaming(torch.tensor([False, True]))
        actual_final = attention(final, final, final)
    torch.testing.assert_close(actual_suffix[:1], expected_first[:, 6:8], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual_suffix[1:], expected_second[:, -2:], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual_final[:1], expected_first[:, -3:], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual_final[1:], expected_reset, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_mimi_context_two_step_attention_with_rope_and_grouped_kv():
    torch.manual_seed(42)
    attention = StreamingMultiheadAttention(
        8, 2, causal=True, context=250, rope=RotaryEmbedding(interleave=True), kv_repeat=2,
    )
    x = torch.randn(1, 260, 8)
    with no_compile():
        expected = attention(x, x, x)
        with attention.streaming(1):
            actual = torch.cat([attention(chunk, chunk, chunk) for chunk in x.split(2, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_chunked_attention_with_per_step_weights():
    torch.manual_seed(42)
    attention = StreamingMultiheadAttention(8, 2, causal=True, context=3, weights_per_step=6)
    x = torch.randn(2, 6, 8)
    expected = attention(x, x, x)
    with attention.streaming(2):
        actual = torch.cat([attention(chunk, chunk, chunk) for chunk in x.split(2, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for graph replay')
@torch.no_grad()
def test_chunked_attention_cuda_graph():
    torch.manual_seed(42)
    attention = StreamingMultiheadAttention(8, 2, causal=True, context=4, device='cuda')
    x = torch.randn(2, 12, 8, device='cuda')
    expected = attention(x, x, x)
    with attention.streaming(2):
        graphed = CUDAGraphed(attention)
        actual = torch.cat([graphed(chunk, chunk, chunk).clone() for chunk in x.split(2, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
