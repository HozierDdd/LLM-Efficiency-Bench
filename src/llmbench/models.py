"""模型与分词器加载。支持 FP16/bf16/fp32 与 bitsandbytes 4bit/8bit 量化。"""
from __future__ import annotations

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import get_logger, resolve_device, resolve_dtype

logger = get_logger()


def load_model(
    model_name: str,
    dtype: str = "float16",
    device: str = "auto",
    quant: str = "none",
):
    """加载因果语言模型与分词器。

    quant:
        none      普通精度(由 dtype 决定)
        bnb-4bit  bitsandbytes NF4 4bit(需 GPU + bitsandbytes)
        bnb-8bit  bitsandbytes 8bit(LLM.int8())
    返回 (model, tokenizer)。模型置于 eval 模式。
    """
    device = resolve_device(device)
    torch_dtype = resolve_dtype(dtype)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {"torch_dtype": torch_dtype}

    if quant in ("bnb-4bit", "bnb-8bit"):
        if device != "cuda":
            raise RuntimeError("bitsandbytes 量化需要 CUDA 设备。")
        try:
            from transformers import BitsAndBytesConfig
        except Exception as e:  # pragma: no cover
            raise RuntimeError("缺少 bitsandbytes,请 `pip install -e '.[quant]'`") from e

        if quant == "bnb-4bit":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kwargs["device_map"] = {"": 0}  # bnb 自行放置
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        model = model.to(device)

    model.eval()
    logger.info("loaded %s | device=%s dtype=%s quant=%s", model_name, device, dtype, quant)
    return model, tokenizer


def model_device(model) -> str:
    return str(next(model.parameters()).device).split(":")[0]
