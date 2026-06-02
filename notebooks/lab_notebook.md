# 实验室日志(Lab Notebook)

> 每个实验记三行:**假设 → 结果 → 意外**。意外之处 = 你真正学到的东西,也是未来写 motivation/related work 的素材。
> 保持时间倒序,最新在最上面。

---

## 模板(复制这一段)

### [YYYY-MM-DD] 实验标题
- **对应论文/轴**:
- **假设**:我预期会观察到……
- **设置**:模型 / 设备 / 关键参数 / commit
- **结果**:关键数字(延迟、吞吐、显存、PPL)+ 图链接
- **意外**:和预期不符的地方 / 踩的坑
- **结论 & 下一步**:

---

## 示例(跑完 00_memory_wall 后填)

### [2026-06-02] 测出内存墙:prefill vs decode
- **对应论文/轴**:阶段0(Roofline / 内存墙);FlashAttention、PagedAttention 的动机
- **假设**:decode 是访存受限,因此加大 batch 时 decode 吞吐应近似线性上升;而单条 decode 的 ms/token 几乎不随序列长度变化(直到 KV 太大)。
- **设置**:`gpt2` / <device> / prompt∈{128,256,512,1024}, batch∈{1,2,4,8} / commit <hash>
- **结果**:
  - decode 吞吐 batch 1→8:____×
  - KV cache seq 128→1024:____ → ____ GB
  - 图:`results/fig1_prefill_vs_decode.png`、`results/fig2_decode_throughput_vs_batch.png`
- **意外**:(例如)小模型在 CPU 上 prefill 也没那么"计算受限",因为算力本就低 → 体会到"受限类型取决于硬件 roofline"。
- **结论 & 下一步**:确认 batch 是 decode 阶段的免费午餐(到显存上限为止)→ 下一步做量化,看能把上限推多远。
