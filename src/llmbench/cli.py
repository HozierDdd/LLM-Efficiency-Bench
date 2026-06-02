"""命令行入口: `llmbench run ...` / `llmbench ppl ...`。

CLI 参数覆盖 configs/default.yaml。
"""
from __future__ import annotations

import argparse
import json

from .runner import load_config, run_latency, run_ppl


def _merge(cfg: dict, args: argparse.Namespace, keys: list[str]) -> dict:
    """把命令行里显式提供(非 None)的字段覆盖进 cfg。"""
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmbench", description="LLM efficiency benchmark harness")
    p.add_argument("--config", default=None, help="YAML 配置路径(默认 configs/default.yaml)")
    sub = p.add_subparsers(dest="command", required=True)

    common = [
        ("--model", str, "HF 模型名或本地路径"),
        ("--device", str, "auto|cuda|mps|cpu"),
        ("--dtype", str, "float16|bfloat16|float32"),
        ("--quant", str, "none|bnb-4bit|bnb-8bit"),
        ("--out-dir", str, "结果输出目录"),
    ]

    r = sub.add_parser("run", help="延迟/吞吐/显存基准")
    for flag, typ, helptext in common:
        r.add_argument(flag, type=typ, default=None, help=helptext)
    r.add_argument("--prompt-len", type=int, default=None)
    r.add_argument("--gen-len", type=int, default=None)
    r.add_argument("--batch", type=int, default=None)
    r.add_argument("--warmup", type=int, default=None)
    r.add_argument("--iters", type=int, default=None)

    q = sub.add_parser("ppl", help="perplexity 评测")
    for flag, typ, helptext in common:
        q.add_argument(flag, type=typ, default=None, help=helptext)
    q.add_argument("--dataset", type=str, default=None)
    q.add_argument("--max-samples", type=int, default=None)
    q.add_argument("--stride", type=int, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    # argparse 把 --prompt-len 存为 prompt_len,统一处理
    keys = [
        "model", "device", "dtype", "quant", "out_dir",
        "prompt_len", "gen_len", "batch", "warmup", "iters",
        "dataset", "max_samples", "stride",
    ]
    cfg = _merge(cfg, args, keys)

    if "model" not in cfg or cfg["model"] is None:
        raise SystemExit("必须通过 --model 或配置文件指定模型。")

    if args.command == "run":
        res = run_latency(cfg)
    elif args.command == "ppl":
        res = run_ppl(cfg)
    else:  # pragma: no cover
        raise SystemExit(f"未知命令: {args.command}")

    print(json.dumps(res.as_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
