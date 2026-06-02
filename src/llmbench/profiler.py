"""核心:延迟/吞吐/显存基准。关键在于把 prefill 与 decode 严格分开测。

设计要点
--------
- 用手写解码循环而非 model.generate,这样能把首 token(prefill / TTFT)
  与逐 token(decode)拆开——这正是理解"prefill 计算受限、decode 访存受限"的钥匙。
- 计时前 warmup + 设备同步;decode 取每步中位数,抗抖动。
- KV cache 大小用解析公式算(不依赖具体实现),便于和实测显存对照。
"""
from __future__ import annotations

import statistics
from typing import Optional

import torch

from .metrics import LatencyResult, MemoryTracker, Timer
from .models import model_device
from .utils import get_logger

logger = get_logger()


def model_weight_bytes(model) -> float:
    """模型权重占用字节数(按参数 dtype 求和)。"""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total


def _get_cfg(model):
    cfg = model.config
    n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)
    n_heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None)
    hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
    # GQA/MQA:KV 头数可能少于注意力头数
    n_kv_heads = getattr(cfg, "num_key_value_heads", None) or n_heads
    head_dim = hidden // n_heads if (hidden and n_heads) else None
    return n_layers, n_heads, n_kv_heads, head_dim


def analytical_kv_cache_bytes(
    model, seq_len: int, batch: int = 1, bytes_per_elem: int = 2
) -> float:
    """KV cache 解析大小(字节)。

    公式: 2(K&V) × layers × batch × seq_len × n_kv_heads × head_dim × bytes_per_elem
    用 n_kv_heads 而非 n_heads —— 这正是 GQA/MQA 省显存的地方。
    """
    n_layers, _, n_kv_heads, head_dim = _get_cfg(model)
    if None in (n_layers, n_kv_heads, head_dim):
        return float("nan")
    return 2 * n_layers * batch * seq_len * n_kv_heads * head_dim * bytes_per_elem


def _make_inputs(tokenizer, prompt_len: int, batch: int, device: str):
    """构造固定长度的随机 prompt(基准用,不关心语义)。"""
    vocab = tokenizer.vocab_size or 50257
    ids = torch.randint(low=0, high=max(2, vocab - 1), size=(batch, prompt_len), device=device)
    return ids


@torch.no_grad()
def benchmark_latency(
    model,
    tokenizer,
    prompt_len: int = 128,
    gen_len: int = 64,
    batch: int = 1,
    warmup: int = 2,
    iters: int = 3,
    quant: str = "none",
) -> LatencyResult:
    """跑一次延迟基准,返回 LatencyResult。

    prefill 与 decode 分别计时:
      - prefill: 把整个 prompt 喂入,产生第一个 token + 初始 KV cache(== TTFT)
      - decode:  逐 token 前向(带 past_key_values),取每步中位数
    """
    device = model_device(model)
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    elem_bytes = next(model.parameters()).element_size()

    def _one_pass(measure: bool):
        input_ids = _make_inputs(tokenizer, prompt_len, batch, device)

        # ---- prefill ----
        with Timer(device) as t_pre:
            out = model(input_ids=input_ids, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # ---- decode ----
        step_times = []
        for _ in range(gen_len):
            with Timer(device) as t_step:
                out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if measure:
                step_times.append(t_step.elapsed)
        return t_pre.elapsed, step_times

    # warmup(不计时)
    for _ in range(max(0, warmup)):
        _one_pass(measure=False)

    # 计时:重复 iters 轮,prefill 取中位数,decode 汇总所有步
    prefill_times = []
    all_step_times = []
    with MemoryTracker(device) as mem:
        for _ in range(max(1, iters)):
            pre, steps = _one_pass(measure=True)
            prefill_times.append(pre)
            all_step_times.extend(steps)

    prefill_s = statistics.median(prefill_times)
    decode_s_per_tok = statistics.median(all_step_times) if all_step_times else float("nan")
    e2e_s = prefill_s + decode_s_per_tok * gen_len

    weight_gb = model_weight_bytes(model) / (1024**3)
    kv_gb = analytical_kv_cache_bytes(model, prompt_len + gen_len, batch, elem_bytes) / (1024**3)

    res = LatencyResult(
        model=getattr(model.config, "_name_or_path", "unknown"),
        device=device,
        dtype=dtype,
        quant=quant,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch=batch,
        ttft_ms=prefill_s * 1000,
        prefill_throughput=(prompt_len * batch) / prefill_s if prefill_s > 0 else float("nan"),
        decode_ms_per_token=decode_s_per_tok * 1000,
        decode_throughput=batch / decode_s_per_tok if decode_s_per_tok > 0 else float("nan"),
        e2e_ms=e2e_s * 1000,
        weight_gb=round(weight_gb, 4),
        kv_cache_gb_analytical=round(kv_gb, 4),
        peak_mem_gb=round(mem.peak_gb, 4),
    )
    logger.info(
        "TTFT=%.1fms | decode=%.2fms/tok (%.1f tok/s) | peak=%.2fGB | KV(analytic)=%.3fGB",
        res.ttft_ms,
        res.decode_ms_per_token,
        res.decode_throughput,
        res.peak_mem_gb,
        res.kv_cache_gb_analytical,
    )
    return res
