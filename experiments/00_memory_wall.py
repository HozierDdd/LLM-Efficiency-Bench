"""旗舰实验:亲手测出"内存墙"。

目标(对应阅读路线阶段 0)
    1) prefill 计算受限 vs decode 访存受限——画出两者随 batch 的不同标度。
    2) KV cache 随序列长度/批量线性增长,如何吃满显存。

产出:results/ 下两张图 + 一个汇总 CSV。

用法:
    python experiments/00_memory_wall.py --model gpt2 --device auto
    python experiments/00_memory_wall.py --model gpt2 --seq-lens 128,256,512,1024
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llmbench.models import load_model
from llmbench.profiler import analytical_kv_cache_bytes, benchmark_latency
from llmbench.utils import get_logger, resolve_device

logger = get_logger()
GIB = 1024**3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--seq-lens", default="128,256,512,1024", help="逗号分隔的序列长度")
    p.add_argument("--batches", default="1,2,4,8", help="逗号分隔的 batch 大小")
    p.add_argument("--gen-len", type=int, default=32)
    p.add_argument("--out-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    if device == "cpu":
        logger.warning("CPU 上趋势仍可见,但显存数字以 RSS 近似;有 GPU 时结论最清晰。")

    model, tok = load_model(args.model, dtype=args.dtype, device=device)
    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    batches = [int(x) for x in args.batches.split(",")]
    elem_bytes = next(model.parameters()).element_size()

    rows = []

    # 实验 A:固定 batch=1,扫序列长度 —— 看 prefill/decode/KV 随长度变化
    for sl in seq_lens:
        res = benchmark_latency(model, tok, prompt_len=sl, gen_len=args.gen_len, batch=1)
        rows.append({"exp": "seqlen", "seq_len": sl, "batch": 1, **res.as_dict()})

    # 实验 B:固定序列长度,扫 batch —— decode 吞吐应随 batch 上升(访存被摊薄)
    fixed_sl = seq_lens[len(seq_lens) // 2]
    for b in batches:
        try:
            res = benchmark_latency(model, tok, prompt_len=fixed_sl, gen_len=args.gen_len, batch=b)
            rows.append({"exp": "batch", "seq_len": fixed_sl, "batch": b, **res.as_dict()})
        except RuntimeError as e:  # OOM 等
            logger.warning("batch=%d 失败(可能 OOM): %s", b, e)
            break

    df = pd.DataFrame(rows)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.out_dir) / "memory_wall.csv"
    df.to_csv(csv_path, index=False)
    logger.info("汇总已保存: %s", csv_path)

    _plot(df, args, fixed_sl)
    _print_takeaways(df, fixed_sl)


def _plot(df: pd.DataFrame, args, fixed_sl: int):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        logger.warning("matplotlib 不可用,跳过画图: %s", e)
        return

    out = Path(args.out_dir)

    # 图1:prefill vs decode 随序列长度
    d = df[df.exp == "seqlen"].sort_values("seq_len")
    if not d.empty:
        fig, ax1 = plt.subplots(figsize=(7, 4.5))
        ax1.plot(d.seq_len, d.ttft_ms, "o-", label="prefill / TTFT (ms)", color="tab:blue")
        ax1.plot(
            d.seq_len,
            d.decode_ms_per_token,
            "s-",
            label="decode (ms/token)",
            color="tab:red",
        )
        ax1.set_xlabel("sequence length")
        ax1.set_ylabel("latency (ms)")
        ax1.set_title(f"Prefill vs Decode — {args.model}")
        ax2 = ax1.twinx()
        ax2.plot(d.seq_len, d.kv_cache_gb_analytical, "^--", label="KV cache (GB)", color="tab:green")
        ax2.set_ylabel("KV cache (GB)")
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig1_prefill_vs_decode.png", dpi=130)
        logger.info("已保存 %s", out / "fig1_prefill_vs_decode.png")

    # 图2:decode 吞吐随 batch(访存受限 → batch 越大越划算)
    d = df[df.exp == "batch"].sort_values("batch")
    if not d.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(d.batch, d.decode_throughput, "o-", color="tab:purple")
        ax.set_xlabel("batch size")
        ax.set_ylabel("decode throughput (tokens/s)")
        ax.set_title(f"Decode throughput vs batch (seq_len={fixed_sl}) — {args.model}")
        fig.tight_layout()
        fig.savefig(out / "fig2_decode_throughput_vs_batch.png", dpi=130)
        logger.info("已保存 %s", out / "fig2_decode_throughput_vs_batch.png")


def _print_takeaways(df: pd.DataFrame, fixed_sl: int):
    print("\n================ 结论速读 ================")
    d = df[df.exp == "batch"].sort_values("batch")
    if len(d) >= 2:
        lo, hi = d.iloc[0], d.iloc[-1]
        scale = hi.decode_throughput / lo.decode_throughput if lo.decode_throughput else float("nan")
        print(
            f"- decode 吞吐: batch {int(lo.batch)}→{int(hi.batch)} 提升 {scale:.2f}× "
            f"(访存受限:加大 batch 摊薄权重搬运成本)"
        )
    d2 = df[df.exp == "seqlen"].sort_values("seq_len")
    if len(d2) >= 2:
        print(
            f"- KV cache: seq {int(d2.iloc[0].seq_len)}→{int(d2.iloc[-1].seq_len)} 时 "
            f"{d2.iloc[0].kv_cache_gb_analytical:.3f}→{d2.iloc[-1].kv_cache_gb_analytical:.3f} GB(线性增长)"
        )
    print("- 把这两条写进 notebooks/lab_notebook.md:这就是'内存墙'的体感。")
    print("==========================================\n")


if __name__ == "__main__":
    main()
