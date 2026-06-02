"""实验 01:量化权衡曲线 —— bit ↔ PPL ↔ 显存 ↔ 速度。

对应阅读路线"量化轴"。在同一模型上跑多种精度,画出权衡。
注意:bnb-4bit / bnb-8bit 需要 CUDA + bitsandbytes。CPU/Mac 上只能跑 fp32/fp16 档。

用法:
    python experiments/01_quant_tradeoff.py --model gpt2                 # 跑可用精度
    python experiments/01_quant_tradeoff.py --model meta-llama/Llama-2-7b-hf \
        --configs float16,bnb-8bit,bnb-4bit
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llmbench.models import load_model
from llmbench.profiler import benchmark_latency
from llmbench.quality import compute_perplexity
from llmbench.utils import get_logger, resolve_device

logger = get_logger()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--configs",
        default="float16",
        help="逗号分隔: float16,float32,bnb-8bit,bnb-4bit(后两者需 GPU)",
    )
    p.add_argument("--prompt-len", type=int, default=256)
    p.add_argument("--gen-len", type=int, default=64)
    p.add_argument("--max-samples", type=int, default=40)
    p.add_argument("--out-dir", default="results")
    return p.parse_args()


def _parse_config(name: str):
    """把一个配置名解析成 (dtype, quant)。"""
    if name in ("bnb-4bit", "bnb-8bit"):
        return "float16", name
    return name, "none"


def main():
    args = parse_args()
    device = resolve_device(args.device)
    rows = []

    for cfg_name in args.configs.split(","):
        cfg_name = cfg_name.strip()
        dtype, quant = _parse_config(cfg_name)
        try:
            model, tok = load_model(args.model, dtype=dtype, device=device, quant=quant)
        except Exception as e:
            logger.warning("跳过 %s: %s", cfg_name, e)
            continue

        lat = benchmark_latency(
            model, tok, prompt_len=args.prompt_len, gen_len=args.gen_len, quant=quant
        )
        try:
            ppl = compute_perplexity(model, tok, max_samples=args.max_samples, quant=quant)
            ppl_val = ppl.perplexity
        except Exception as e:
            logger.warning("PPL 计算失败(%s): %s", cfg_name, e)
            ppl_val = float("nan")

        rows.append(
            {
                "config": cfg_name,
                "perplexity": ppl_val,
                "weight_gb": lat.weight_gb,
                "peak_mem_gb": lat.peak_mem_gb,
                "decode_ms_per_token": lat.decode_ms_per_token,
                "decode_throughput": lat.decode_throughput,
            }
        )
        del model
        try:
            import torch

            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    if not rows:
        logger.error("没有成功的配置。")
        return

    df = pd.DataFrame(rows)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.out_dir) / "quant_tradeoff.csv"
    df.to_csv(csv_path, index=False)
    print("\n", df.to_string(index=False), "\n")
    logger.info("汇总已保存: %s", csv_path)
    logger.info("解读:看 4bit/8bit 相对 fp16 的『显存↓速度↑ vs PPL↑』权衡是否值得。")


if __name__ == "__main__":
    main()
