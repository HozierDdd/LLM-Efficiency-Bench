# llm-efficiency-bench

一个**可复现的 LLM 效率 benchmark harness**——统一测量 **延迟 / 吞吐 / 峰值显存 / 质量(PPL)**,并把"为什么 prefill 计算受限、decode 访存受限"亲手测出来。

> 这是《LLM 效率优化动手实践》路线里的**主干仓库(实验台)**:所有后续实验(量化、KV 优化、投机解码、端侧部署……)都往这里加,永远带 baseline 对比。
> 设计目标:**跨硬件可跑(CUDA / Apple MPS / CPU)**、版本可锁、一键复现、自带测试与 CI。

---

## 1. 核心理念

1. **每个实验收敛到一个数字 + 一条对比曲线。** 测不出 tokens/s 和 GB,就等于没学会。
2. **prefill 与 decode 分开测。** harness 用手写解码循环,把首 token(prefill / TTFT)与逐 token(decode)严格分离——这是理解整个推理优化领域的钥匙。
3. **永远有 baseline。** 任何优化先跑朴素版,再跑优化版,出对比。

---

## 2. 快速开始

```bash
# 1) 安装(建议用虚拟环境)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # 或: pip install -r requirements.txt

# 2) 冒烟测试(CPU 上用 tiny 模型,几秒钟)
make smoke

# 3) 跑一次延迟/显存基准
llmbench run --model sshleifer/tiny-gpt2 --prompt-len 64 --gen-len 32

# 4) 旗舰实验:亲手测"内存墙"(prefill vs decode + KV 增长)
python experiments/00_memory_wall.py --model gpt2 --device auto
```

> 没有 GPU 也能跑:默认自动选择 `cuda → mps → cpu`,小模型在 CPU/Mac 上即可体会全部机制。7B 级别请在单张消费级 GPU 上配合量化使用。

---

## 3. 目录结构

```
llm-efficiency-bench/
├── README.md
├── pyproject.toml            # 包定义 + 依赖 + 入口点 llmbench
├── requirements.txt          # 锁定依赖(pip 直装)
├── Makefile                  # make smoke / test / lint / format / memwall
├── .gitignore
├── .github/workflows/ci.yml  # CPU 上的冒烟 CI
├── configs/
│   └── default.yaml          # 默认实验配置
├── src/llmbench/
│   ├── __init__.py
│   ├── utils.py              # 设备/随机种子/日志/单位换算
│   ├── metrics.py            # 结果数据类 + MemoryTracker
│   ├── models.py             # 模型加载(FP16/bf16/4bit 量化)
│   ├── profiler.py           # 延迟/吞吐/显存:prefill vs decode 分离
│   ├── quality.py            # perplexity 评测
│   ├── runner.py             # 编排:配置 → 跑 → 存结果
│   └── cli.py                # 命令行入口
├── experiments/
│   ├── 00_memory_wall.py     # 旗舰:测内存墙(阶段0项目)
│   ├── 01_quant_tradeoff.py  # bit ↔ PPL ↔ 显存 ↔ 速度 权衡
│   └── README.md
├── notebooks/
│   └── lab_notebook.md       # 实验室日志模板(假设→结果→意外)
├── results/                  # 输出 JSON/CSV/图(git 忽略)
├── scripts/
│   └── setup_env.sh
└── tests/
    ├── test_metrics.py
    └── test_smoke.py
```

---

## 4. 用法示例

### 命令行
```bash
# 单次基准,结果写入 results/*.json
llmbench run --model gpt2 --prompt-len 128 --gen-len 64 --batch 1 --dtype float16

# 用 4bit 量化(需 GPU + bitsandbytes)
llmbench run --model meta-llama/Llama-2-7b-hf --quant bnb-4bit --prompt-len 512 --gen-len 128

# 算 perplexity
llmbench ppl --model gpt2 --dataset wikitext2 --max-samples 50
```

### Python API
```python
from llmbench.models import load_model
from llmbench.profiler import benchmark_latency, analytical_kv_cache_bytes

model, tok = load_model("gpt2", dtype="float16", device="auto")
res = benchmark_latency(model, tok, prompt_len=128, gen_len=64, batch=1)
print(res.as_dict())   # ttft_ms, decode_ms_per_token, decode_throughput, peak_mem_gb ...
```

---

## 5. 路线图(往这个 harness 上长)

| 阶段 | 加什么 | 对应论文轴 |
|---|---|---|
| ✅ 现在 | 延迟/吞吐/显存/PPL + 内存墙实验 | 阶段 0 解码器 |
| 量化 | AWQ/GPTQ/bnb 接入,出权衡曲线 | 量化轴 |
| KV | StreamingLLM / H2O / KV 量化 钩子 | KV 轴 |
| 解码 | 投机解码 acceptance rate 测量 | 解码轴 |
| 服务 | vLLM / SGLang 吞吐对比适配器 | 系统轴 |

---

## 6. 工程约定(SE 强项的体现)

- 结果统一为 `dataclass` → JSON/CSV,带 git commit、设备、依赖版本等**元数据**,保证可复现。
- `make test` 跑 pytest;CI 在 CPU 上用 tiny 模型冒烟,保证 PR 不破坏 harness。
- 一切随机性走 `set_seed()`;计时前 warmup + 设备同步,避免测到假数字。

## License
MIT(见 `LICENSE`,可自行替换)。