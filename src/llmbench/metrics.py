"""结果数据类与内存追踪上下文管理器。"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .utils import peak_memory_gb, reset_peak_memory, sync


@dataclass
class LatencyResult:
    """一次延迟/吞吐/显存基准的结果。"""

    model: str
    device: str
    dtype: str
    quant: str
    prompt_len: int
    gen_len: int
    batch: int

    ttft_ms: float  # time-to-first-token == prefill 延迟
    prefill_throughput: float  # tokens/s,= prompt_len*batch / prefill_time
    decode_ms_per_token: float  # 每个 decode token 的延迟(中位数)
    decode_throughput: float  # tokens/s,= batch / decode_ms_per_token
    e2e_ms: float  # 端到端(prefill + 全部 decode)

    weight_gb: float = 0.0
    kv_cache_gb_analytical: float = 0.0
    peak_mem_gb: float = 0.0

    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    def save(self, out_dir: str) -> str:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        safe = self.model.replace("/", "__")
        path = Path(out_dir) / f"latency_{safe}_{ts}.json"
        path.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False))
        return str(path)


@dataclass
class PPLResult:
    model: str
    device: str
    dtype: str
    quant: str
    dataset: str
    n_samples: int
    perplexity: float
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    def save(self, out_dir: str) -> str:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        safe = self.model.replace("/", "__")
        path = Path(out_dir) / f"ppl_{safe}_{ts}.json"
        path.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False))
        return str(path)


class MemoryTracker:
    """with MemoryTracker(device) as m: ...; m.peak_gb 给出峰值。"""

    def __init__(self, device: str):
        self.device = device
        self.peak_gb = 0.0

    def __enter__(self) -> "MemoryTracker":
        reset_peak_memory(self.device)
        return self

    def __exit__(self, *exc) -> None:
        sync(self.device)
        self.peak_gb = peak_memory_gb(self.device)


class Timer:
    """带设备同步的计时器:with Timer(device) as t: ...; t.elapsed (秒)。"""

    def __init__(self, device: str):
        self.device = device
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        sync(self.device)
        self.elapsed = time.perf_counter() - self._t0
