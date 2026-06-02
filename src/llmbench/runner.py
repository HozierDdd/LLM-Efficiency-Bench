"""编排:加载配置 → 加载模型 → 跑基准 → 落盘(带元数据)。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from .metrics import LatencyResult, PPLResult
from .models import load_model
from .profiler import benchmark_latency
from .quality import compute_perplexity
from .utils import env_metadata, get_logger, resolve_device, set_seed

logger = get_logger()

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: Optional[str] = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    if p.exists():
        return yaml.safe_load(p.read_text()) or {}
    logger.warning("配置文件不存在(%s),使用空配置。", p)
    return {}


def run_latency(cfg: dict) -> LatencyResult:
    set_seed(cfg.get("seed", 1234))
    device = resolve_device(cfg.get("device", "auto"))
    model, tok = load_model(
        cfg["model"], dtype=cfg.get("dtype", "float16"), device=device, quant=cfg.get("quant", "none")
    )
    res = benchmark_latency(
        model,
        tok,
        prompt_len=cfg.get("prompt_len", 128),
        gen_len=cfg.get("gen_len", 64),
        batch=cfg.get("batch", 1),
        warmup=cfg.get("warmup", 2),
        iters=cfg.get("iters", 3),
        quant=cfg.get("quant", "none"),
    )
    res.metadata = env_metadata(device)
    path = res.save(cfg.get("out_dir", "results"))
    logger.info("结果已保存: %s", path)
    return res


def run_ppl(cfg: dict) -> PPLResult:
    set_seed(cfg.get("seed", 1234))
    device = resolve_device(cfg.get("device", "auto"))
    model, tok = load_model(
        cfg["model"], dtype=cfg.get("dtype", "float16"), device=device, quant=cfg.get("quant", "none")
    )
    res = compute_perplexity(
        model,
        tok,
        dataset=cfg.get("dataset", "wikitext2"),
        max_samples=cfg.get("max_samples", 50),
        stride=cfg.get("stride", 512),
        quant=cfg.get("quant", "none"),
    )
    res.metadata = env_metadata(device)
    path = res.save(cfg.get("out_dir", "results"))
    logger.info("结果已保存: %s", path)
    return res
