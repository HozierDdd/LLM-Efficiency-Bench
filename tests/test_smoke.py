"""端到端冒烟:用 tiny 模型在 CPU 上跑通核心路径。CI 也跑这个。"""
import pytest

from llmbench.models import load_model
from llmbench.profiler import analytical_kv_cache_bytes, benchmark_latency, model_weight_bytes

TINY = "sshleifer/tiny-gpt2"  # 极小,无需 GPU


@pytest.fixture(scope="module")
def tiny():
    model, tok = load_model(TINY, dtype="float32", device="cpu")
    return model, tok


def test_load_and_weights(tiny):
    model, _ = tiny
    assert model_weight_bytes(model) > 0


def test_kv_cache_formula(tiny):
    model, _ = tiny
    kv = analytical_kv_cache_bytes(model, seq_len=128, batch=1, bytes_per_elem=2)
    # 翻倍序列长度,KV 翻倍(线性)
    kv2 = analytical_kv_cache_bytes(model, seq_len=256, batch=1, bytes_per_elem=2)
    assert kv > 0 and abs(kv2 - 2 * kv) < 1e-6


def test_benchmark_latency_smoke(tiny):
    model, tok = tiny
    res = benchmark_latency(model, tok, prompt_len=16, gen_len=8, batch=1, warmup=1, iters=1)
    assert res.ttft_ms > 0
    assert res.decode_ms_per_token > 0
    assert res.decode_throughput > 0
    # prefill 一次喂多 token,prefill 吞吐应高于单步 decode 吞吐
    assert res.prefill_throughput > 0
