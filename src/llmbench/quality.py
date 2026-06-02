"""质量评测:滑动窗口 perplexity(标准做法,可与论文数字对照)。"""
from __future__ import annotations

import math
from typing import Optional

import torch

from .metrics import PPLResult
from .models import model_device
from .utils import get_logger

logger = get_logger()


def _load_text(dataset: str, max_samples: int) -> str:
    """加载评测文本。默认 wikitext-2 test。失败时回退到内置文本,保证可离线冒烟。"""
    try:
        from datasets import load_dataset

        if dataset in ("wikitext2", "wikitext-2"):
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
            texts = [t for t in ds["text"] if t.strip()][:max_samples]
            return "\n\n".join(texts)
        ds = load_dataset(dataset, split="test")
        texts = [t for t in ds["text"] if t.strip()][:max_samples]
        return "\n\n".join(texts)
    except Exception as e:  # pragma: no cover
        logger.warning("数据集加载失败(%s),回退到内置文本。", e)
        return (
            "The quick brown fox jumps over the lazy dog. " * 50
        )


@torch.no_grad()
def compute_perplexity(
    model,
    tokenizer,
    dataset: str = "wikitext2",
    max_samples: int = 50,
    stride: int = 512,
    max_length: Optional[int] = None,
    quant: str = "none",
) -> PPLResult:
    """滑动窗口 perplexity。

    用 stride 滑窗 + 标签 mask,避免重复计入上下文,得到无偏的 NLL。
    """
    device = model_device(model)
    text = _load_text(dataset, max_samples)
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    seq_len = input_ids.size(1)

    if max_length is None:
        max_length = getattr(model.config, "max_position_embeddings", 1024) or 1024
        max_length = min(max_length, 1024)

    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        ids = input_ids[:, begin:end]
        target = ids.clone()
        target[:, :-trg_len] = -100  # 只对新增部分算 loss

        out = model(ids, labels=target)
        # HF 返回的是平均 loss;乘以有效 token 数还原求和
        valid = trg_len
        nll_sum += out.loss.item() * valid
        n_tokens += valid
        prev_end = end
        if end == seq_len:
            break

    ppl = math.exp(nll_sum / max(1, n_tokens))
    res = PPLResult(
        model=getattr(model.config, "_name_or_path", "unknown"),
        device=device,
        dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
        quant=quant,
        dataset=dataset,
        n_samples=max_samples,
        perplexity=round(ppl, 4),
    )
    logger.info("perplexity=%.3f on %s (%d tokens)", ppl, dataset, n_tokens)
    return res
