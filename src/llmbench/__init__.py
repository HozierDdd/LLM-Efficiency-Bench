"""llm-efficiency-bench: a reproducible harness for LLM efficiency benchmarking."""

__version__ = "0.1.0"

from .metrics import LatencyResult, PPLResult
from .models import load_model
from .profiler import analytical_kv_cache_bytes, benchmark_latency, model_weight_bytes
from .quality import compute_perplexity

__all__ = [
    "LatencyResult",
    "PPLResult",
    "load_model",
    "benchmark_latency",
    "analytical_kv_cache_bytes",
    "model_weight_bytes",
    "compute_perplexity",
]
