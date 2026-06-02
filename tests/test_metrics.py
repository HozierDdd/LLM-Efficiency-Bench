"""纯函数单测,不需要下载模型。"""
from llmbench.metrics import LatencyResult
from llmbench.utils import resolve_dtype, resolve_device
import torch


def test_resolve_dtype():
    assert resolve_dtype("float16") is torch.float16
    assert resolve_dtype("bf16") is torch.bfloat16
    assert resolve_dtype("fp32") is torch.float32


def test_resolve_device_returns_valid():
    dev = resolve_device("auto")
    assert dev in ("cuda", "mps", "cpu")
    assert resolve_device("cpu") == "cpu"


def test_latency_result_roundtrip(tmp_path):
    res = LatencyResult(
        model="dummy", device="cpu", dtype="float32", quant="none",
        prompt_len=8, gen_len=4, batch=1,
        ttft_ms=1.0, prefill_throughput=10.0,
        decode_ms_per_token=2.0, decode_throughput=5.0, e2e_ms=9.0,
    )
    d = res.as_dict()
    assert d["model"] == "dummy" and d["gen_len"] == 4
    path = res.save(str(tmp_path))
    assert path.endswith(".json")
