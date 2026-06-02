"""设备选择、随机种子、日志、单位换算等通用工具。"""
from __future__ import annotations

import logging
import os
import random
import subprocess

import numpy as np
import torch

GIB = 1024**3


def get_logger(name: str = "llmbench") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> str:
    """auto → cuda > mps > cpu。"""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"unknown dtype: {dtype}")
    return mapping[dtype]


def sync(device: str) -> None:
    """计时前后做设备同步,避免测到异步假数字。"""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def peak_memory_gb(device: str) -> float:
    """返回峰值显存/内存(GiB)。CUDA 用 max_memory_allocated;否则回退到进程 RSS。"""
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / GIB
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / GIB
    except Exception:
        return float("nan")


def git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def env_metadata(device: str) -> dict:
    """采集可复现性元数据,随结果一起落盘。"""
    meta = {
        "git_commit": git_commit(),
        "device": device,
        "torch": torch.__version__,
    }
    try:
        import transformers

        meta["transformers"] = transformers.__version__
    except Exception:
        pass
    if device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(0)
    return meta
