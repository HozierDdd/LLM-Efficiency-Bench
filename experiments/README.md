# experiments/

每个脚本对应阅读路线里的一条轴,产出"一个数字 + 一条对比曲线",结果写入 `../results/`。

| 脚本 | 对应轴 | 产出 | 需要 GPU? |
|---|---|---|---|
| `00_memory_wall.py` | 阶段0 解码器 | prefill vs decode 图、KV 增长图、CSV | 否(GPU 结论更清晰) |
| `01_quant_tradeoff.py` | 量化轴 | bit↔PPL↔显存↔速度 表 | 4/8bit 档需要 |

## 往后加的实验(占位,自己长)
- `02_kv_eviction.py` — StreamingLLM / H2O 钩子:长上下文显存与质量
- `03_speculative.py` — 投机解码 acceptance rate 与端到端加速
- `04_attention_kernels.py` — naive vs SDPA vs FlashAttention 对比
- `05_serving_vllm.py` — vLLM/SGLang 吞吐对比适配器

## 约定
- 脚本只负责"跑 + 存",分析写进 `../notebooks/lab_notebook.md`。
- 永远带 baseline;先 fp16 朴素版,再优化版。
