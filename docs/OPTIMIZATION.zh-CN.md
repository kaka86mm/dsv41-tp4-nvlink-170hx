# 优化账本、显存预算、物理天花板与排坑详解（`v0.1.0 – v0.4.0`）

[English](OPTIMIZATION.md) · 简体中文

本文档完整记录在 4× CMP 170HX 80GB（Dual-NV12 TP=4）上调优 `DeepSeek-V4.1-Flash`（`canoziia/vllm-sm80`）的精确显存账本、0-spill SM80 算子设计、270 W 物理屋顶归因以及所有**负向实验与硬件排坑**。

---

## 1. 精确显存账本（单卡可用 `79.30 GiB`，`v0.3.0`）

80 GB CMP 170HX（标称 `81,920 MiB`）扣除 ECC/驱动开销后，CUDA 可用上限为 **`79.30 GiB`（`81,201 MiB`）**。`v0.2.0` 中 `MAX_NUM_BATCHED_TOKENS=4096` 会触发 OOM；`v0.3.0` 通过三项结构性瘦身合计腾出 **`~504 MiB/GPU`**，在保住 `>= 1.06M` GPU KV 的前提下无 OOM 解锁 `4096` 预填块，且压测后仍有 `> 1.16 GiB/GPU` 余量：

| 组成项 | 单卡显存 | `v0.3.0` 变化与说明 |
|---|---:|---|
| 模型权重（`DeepSeek-V4.1-Flash-1017` TP4） | `72.35 GiB` | `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`（`0.904 GiB` ViT 卸载）+ **共享 `INT8-g128` Marlin `lm_head`**（相对 BF16 省 `155.3 MiB`，相对 BF16+FP8 草稿头省 **`313.2 MiB`**） |
| GPU L0 KV 池（`VLLM_KV_CACHE_MEMORY=1220000000`） | `1.14 GiB` | **`1,061,528–1,324,302`** 活跃 tokens（1M 上下文的 `1.01×–1.26×`，不缩水） |
| CUDA Graphs（`FULL_AND_PIECEWISE` 解码 + 预填） | `~1.62 GiB` | 稠密解码桶 `1,2,3,4,6,8,12,16,24,32:2-5` + 混合宽度 `16..192` + 5 张分段预填图（`16,32,64,128,192`） |
| `HierNv12 v8.1 / v9` 工作区（`<= 40 MiB`） | `0.14 GiB` | `147.6 MiB/GPU`（按 50/50 精确缩槽，**省 `108.8 MiB/GPU`**；宿主 SHM `114.4 MiB`，省 `79.1 MiB`） |
| Track D-v2 `_FN_BF16_CACHE`（`80 × 0.9375 MiB`） | `+0.07 GiB` | `+75.0 MiB/GPU`（保持 `VLLM_OPT_DENSE_HDLAB_SEL=0` 省 `34 MiB/GPU` 抵消约 45%） |
| 零显存 HDLAB `_ext` cuBLAS/cuBLASLt 句柄复用 | **`0.00 GiB`** | 复用 PyTorch `current_blas_handle()` + `0.94 MiB` 共享暂存（相对独立句柄省 **`82 MiB/GPU`**，`0` 预填 OOM 告警） |
| Track E 路径 1 & 路径 2（概率采样 + 分块 AG） | **`0.00 GiB`** | `0 B` 静态显存；路径 2 每块 `del gathered` 将瞬时峰值压在 `16 MiB` |
| LMCache L1 SHM GPU 页表（`64 GiB` L1） | `0.26 GiB` | `cudaHostRegister` 实测约 `~4.2 MiB/GPU` 每 GiB L1 |
| **热身后 / 压测后空闲显存（`v0.3.0`）** | **`1,375–1,427` → `1,167–1,219 MiB`** | **`0` OOM / `0` Xid / `48/48` NVLink 零增量** |
| **`v0.4.0` 变化（`1214` + `HostKV=1` + `KV=1.60 GB` + 原地 Engram）** | **`1,141–1,189` → `319–365 MiB`** | **`3,459,085–7,643,462` 活跃 KV**（`3.30×–7.29×` @ 1M）；原地 Engram 省 `160 MiB/GPU` 峰值；`LMCACHE_L2_MAX_GB=120` LRU 封顶；**`0` OOM / `0` Xid / `0` 抢占** |

---

## 2. `v0.3.0` 全栈工程解析（Tracks A–E + `opt123` + 零显存 HDLAB）

### 2.1 分段预填图与共享 `INT8-g128` `lm_head`（`opt123`）
1. **`FULL_AND_PIECEWISE` 分段预填图**：从 `FULL_DECODE_ONLY` 切到 `prefill_cudagraph_capture_token_sizes=[16,32,64,128,192]`，消除 Broadwell-EP 上 43 层 eager Python 调度开销，短提示 TTFT 从 **`170–188 ms → 52–83 ms`（`-51% ~ -72%`, `3.3×`）**，16K 热预填从 `159 ms → 62 ms`（`2.6×`）。
2. **共享 `INT8-g128` Marlin `lm_head`**（`overlays/dspark_fp8_head.py`, `dspark.py`, `model.py`）：将 `lm_head.weight` 一次性量化为 `uint8b128` Marlin W8A16（`160.3 MiB/rank`），主模型与 DSpark 草稿头共用（`cos = 0.999974`, `top1 = 99.61%`, **`KL = 0.0030`**，比上游 FP8 草稿头 `0.0215` 低 7 倍），净省 `313.2 MiB/GPU` 并支撑 `MAX_NUM_BATCHED_TOKENS=4096`。

### 2.2 零显存 HDLAB 预填算子移植（`kernels/hdlab_sm80/`）
从 [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（`dd09518`, Apache-2.0）精选 5 个核心源码文件，并新增 `_ext` C ABI（`sm80_bf16_gemm_lt_nt_ext`、`hdlab_mhc_mix_gemm_cublas_ext`）直接复用 PyTorch 当前 cuBLAS/cuBLASLt 句柄，消除独立句柄占用的 `82 MiB/GPU` 及 54K–430K 预填期间的 `170` 次 `expandable_segments` OOM 告警。所有模块均**禁用 `--use_fast_math`** 且验证 `0 B stack / 0 B spill`。

### 2.3 Track A — 预填对齐与 `HierNv12-RS/AG-INT8`
- 收紧 `overlays/marlin_utils_fp8.py` 的 `cublasLt` 入口条件为 `m >= 768 and ((m & 255) == 0 or m in (1344, 2752))`，不规则尾块回退 `torch.mm` 避免 auto-tune 抖动。
- 在 `overlays/host_shm_all_reduce.py` 实现 6 个 0-spill `HierNv12-RS/AG-INT8` 核，修复非 32 倍数尺寸下的跨块 NVLink 竞态（`M=4/12/100/1000` RS、`S=1/3/25/250` AG 全 `bd == 0`），对 FP16 scale 做了 `amax <= 65504 * 127` 钳制杜绝 `0 * Inf = NaN`，移除 Stage-1 双重序号递增。

### 2.4 Track B-v2 — 原创 0-Spill SM80 BF16-TC 分组 MoE（`kernels/mxfp4_bf16tc_sm80.cu`）
- **核心设计**：单 FP32 累加器（`acc[M_TILES][4][4]`，64 寄存器 vs 双条带 128 → `BM=64` 达 3 CTAs/SM、`BM=32/16` 达 4 CTAs/SM，12 个核全 0 spill）、单乘预缩放 UE8M0（`(e+126)<<7` 对 `e <= 128` 精确）、消除二次 reference-tail 启动、自适应 `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)`、`MIN_M=256`。
- **实测收益**：`mid_cos = 0.9999945`, `out_cos = 0.9999866`；`M=48..4096` 领先 `hdlab BM=64` **`1.14×–1.51×`**（`M=1344`: `1.866` vs `2.344 ms` / `~2.95 ms` Marlin；`M=2752`: `2.794` vs `3.257 ms`；`M=4096`: `3.528` vs `4.110 ms`），直接推动 `4K×16` 与 `1K×64` 并发预填跳升 **`+8.69%–+8.90%`**。

### 2.5 Track C — `HierNv12 v8.1` + `v9` 解码通信融合
- **`v8.1` 竞态与显存加固**：隔离 `flat` / `flat_v7` / `flat_v8` 数据槽位，统一所有 5 条 H1/H2 路径共用 `_hier_seq_h12`（每次 `advance_seq_all()` 同步推进 32 槽），并按 `max(split, 100-split)% + 64 KiB` 缩槽省 `108.8 MiB/GPU`。
- **`v9` 融合后折叠（`VLLM_HIER_V9_MHC_FUSE=1`）**：4 个 0-spill 核（`hier_v9_flat_post_collapse` `M<=6`、`hier_v9_h1_int8_post_collapse` `M=7..192`）在通信 CTA 内融合 `moe_sum` + `shared_add` + `mhc_post_collapse` + RMSNorm（`M=192` CUDA Graph 省 `-1.39 ms/步`，`bd == 0`，`|v|=1e8` 零 NaN）。

### 2.6 Track D-v2 — 单项 BF16 `mHC` 混合（`overlays/ampere_mhc.py`）
- 用单项 BF16 TensorCore `CoefficientsMmaBf16`（`m16n8k16`）替代双项 hi+lo FP32 MMA，`fn` 权重 HBM 流量减半（`157 → 78.6 MB/步`）、MMA 减半（`2× → 1×`）、权重/累加寄存器减半（`120→60` / `24→12`）。
- 加固 `_FN_BF16_CACHE`（键含 `device/data_ptr/shape/stride/dtype/_version` + `weakref.finalize` 回收 + 转换后流同步），80 张量 HBM 池实测 `cos >= 0.9999996`，省 `+0.138 ms @ M=6` 至 `+0.405 ms @ M=192`，捕获 0 miss。

### 2.7 Track E（Wave-2）— `T > 0` TP 本地概率采样与分块 `HierNv12` AG
- **路径 1（`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`, `overlays/model_runner.py`）**：接入 `argmax_sm80.cu` 的 6 个 0-spill IEEE-754 核，将 `[192, 32320]` BF16 logits AllGather（TP4 `49.64 MB`）压缩为两轮 `16 B/行` 扁平包（每卡 `3,584 B`、TP4 `14.34 KB`，净减 **`49.63 MB`**）。采用 `Philox-4x32-10`（显式 `seed` 下位级确定，与原采样器同分布 `L1_TV < 0.025, cos >= 0.99955`）。
- **前置 rank 一致 Fail-Closed 守卫**：在 GEMM 与集合通信前拦截 LoRA（`base_layer`/`lora_config`）、`yoco_prefill_only`（同时查 `lm_model` 与 `lm_model.model`）、要求外层 `self.model.compute_logits_local`、有限正数 `lp.scale`、非标准 `Sampler`/`RejectionSampler`、`watermark_config`、added vocab、短尾部切片、`num_new_sampled_tokens_per_step != 1`、严格 `cu_num_logits_np` 与 `decode_query_len <= width`、极小/非有限温度（仅允许 `0` 或 `>= 1e-5`）、`top_p/top_k/min_p`、`may_mask_logits`（惩罚/偏置/违禁词/思考预算/自定义处理器）、logprobs、语法掩码及异设备 `temp`/`seeds`。
- **路径 2（`VLLM_HIER_AG_CHUNKED=1`, `overlays/cuda_communicator.py`）**：面向任意 2D `dim == 1`（`-1`）、16B 对齐 CUDA 张量的位级精确行分块 `HierNv12` AllGather（`hier_ag_max < nbytes <= 64 MiB`），每块 `del gathered` 限制瞬时峰值至 `16 MiB`，将 `top_p < 1` 回退路径 AG 提速 **`1.44×`**（`3,633.0 → 2,525.9 µs`）。

### 2.8 `v0.4.0` 升级 —— `DeepSeek-V4.1-Flash-1214`、Dual-NV12 HostKV、认证异步 `top_p/top_k`、`INT6` v9 与动态 YOCO Skip-Tail
1. **Dual-NV12 Host-RAM 稀疏 KV 卸载（`kernels/hostkv_sm80_kernels.cu`, `overlays/host_kv_offload.py`）**：
   - 将上游单副本宿主 KV 池改造为**双岛 NUMA 本地镜像**（每岛 `5.28 GiB`，`mbind=True` 绑定至 NUMA 0 / NUMA 1）叠加 **8 个 0-spill SM80 核**（`sm80_hisparse_gather_nv12_split`、`sm80_prefill_gather_nv12_split`、`sm80_prefill_dedup_remap`、`sm80_prefill_dedup_nv12_split`）。
   - 每个 NV12 孤岛内（`0↔1`、`2↔3`）双卡按 50/50 拆分本地 PCIe 读，再经 25 GB/s/lane NV12 P2P 互换另一半，配合单调代次屏障全程兼容 CUDA Graph 重放。
   - **审计加固**：`sm80_prefill_dedup_nv12_split` 由各岛独立 `atomicCAS` 构建唯一行表（岛 0 与岛 1 的置换序 `P0 != P1`）。若 NV12 dedup 成功后 gather 失败/跳过，回退路径严格走本卡 `hisparse_gather_compact`，杜绝跨岛 4 卡 `all_gather` 混叠置换表（`55/55` CPU overlay 自检 + `12/12` ABI 自检全过）。
2. **认证精确 TP 本地 `top_p` / `top_k` 异步采样（`kernels/tp_local_topp_sm80.cu`, `overlays/model_runner.py`）**：
   - **5 个 0-spill IEEE-754 核**（禁用 `--use_fast_math`，1-ULP `nextafterf` 证书安全边界）：各卡先将 `[M, 32320]` 分片规约成 `528 B/行` 的本地 top-64 + LSE + `cut_val` 证书，全局归并证明 nucleus 截断点严格高于 `cut_val` 后完成采样或 DSpark 验证/残差重采样（`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`）。
   - 彻底消除 `T=1.0, top_p=0.95` 的采样税：`C=32` `counting` 达 `4,211.9 tok/s / 43.89 ms`（对比 `T=0.0` `4,167.4 / 44.42 ms`），`prose` 达 `1,802.4 / 40.78 ms`（对比 `1,899.3 / 40.82 ms`）。
3. **`HierNv12 v9` 紧致 `INT6` 解码通信（`VLLM_HIER_V9_AR_DTYPE=int6`）**：
   - 在 `hier_v9_h1_int6_post_collapse<false/true>`（`96` regs, `0 B spill`, `84 B` smem）内实现 6-bit 打包/解包，跨岛解码流量较 INT8 再降 `25%`，同时规避 `fp4_moe` 4-bit E2M1 激活量化带来的长上下文 passkey 风险（`w2_fp4` 曾在 `32×155K` 掉至 `31/32`）。
4. **动态 YOCO Skip-Tail（`overlays/model_state.py`）与原地 Engram（`overlays/engram.py`）**：
   - 跳过长预填前段冗余的解码层 SWA 重放（`min_remaining=448`, `window=128`，带优先级与多模态守卫）。修复 `prepare_attn()` 在 `PIECEWISE + graph_uses_replay_batch` 前过早清零 `_skipped_swa_end_np` 及 `_prepare_replay_batch()` 漏记 partial-trim（`kept_lens < window`）的边界漏洞（`verification/test_yoco_skip_tail.py` 6/6 全过）。
   - 原地 Engram `_post_wkv`（`M >= 256` 非捕获路径）净省 `160.0 MiB/GPU` 峰值预填显存。

---

## 3. 270 W 物理双屋顶天花板归因

DeepSeek-V4.1-Flash 共 **40 层**（`0..20` 共 **21 层 YOCO 编码层**产出 KV + `21..39` 共 **19 层跨层 KV 解码层**，`sliding_window=128`）：长分块预填执行 `21L`，全深度解码执行 `40L`。

1. **Prefill（`270 W` 下约 `13.0–13.5K tok/s` 上限）**：`4096` 分块下四卡已贴满 `270.00 W` TDP（SM 利用率 `95–99%`），耗时主要分布在 21 层 BF16-TC MoE、Dense MXFP8 + `cublasLt`、Attention/DSpark 与 42 次跨岛 `H2_INT8` AllReduce（约 `1.69 ms/次`）。
2. **Decode `C=32`（约 `4,050–4,200 tok/s` 上限）**：由 384 专家 MXFP4 MoE 的 HBM2e 带宽（`31–38 ms/步`）+ 80 次跨岛 PCIe Gen3 INT8 AllReduce（`~10 ms/步` 硬地板）+ `mHC`/Dense/Attn（`~5.5 ms`）主导。Track E 消除 `T=1.0` 的 `+3.0–5.5 ms` logits AG 税后，当前功耗与硬件拓扑下纯软件剩余空间已不足 `1–2%`。
3. **Decode `C=1`（`8.7–9.5 ms/步`）**：已贴近 `~6.3 ms` 纯 HBM 读权重物理地板（`~6.3 ms` 权重 + `~1.9 ms` 80× AR + `~0.8 ms` mHC/Attn/DSpark）。

---

## 4. 关键排坑与工程纪律

1. **无跨路 P2P 时 `pcie_dma_ring.py:302` 崩溃**：必须保持 `VLLM_DSV41_PREFILL_DMA_RING=0` 与 `VLLM_DSV41_PREFILL_ROW_SHARD=0`。
2. **残留 root 属主 `/dev/shm/lmcache_l1_pool_dsv41`**：`ops/start-tp4.sh` 停容器后会显式清理 `/dev/shm` 残留段，避免 `lmcache-server` 静默降级为非 SHM 内存。
3. **systemd 功限守护偷偷改回 230 W**：务必将 `ops/cap-refresh.sh` 同步设为 `270 W` 并在压测后核对 `nvidia-smi` `power.limit`。
4. **Engram NUMA 亲和性**：`VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE=0` + `VLLM_DSV41_ENGRAM_NUMA_BIND=1` 将每卡 `23.60 GiB` Engram 表绑定到本地 NUMA 节点。
5. **跨块 NVLink 超级块竞态（`RS/AG-INT8`）**：当 `n_sb % nb != 0` 时，必须先按消费端划分 `[sb_lo, sb_hi)` 再跨 NVLink 推送。
6. **严禁插件内私建 cuBLAS 句柄**：贴近 80 GiB 显存边界时，外部 `.so` 应通过 `_ext` 接口复用 PyTorch 当前句柄。
7. **HostKV NV12 dedup 跨岛置换表隔离**：`sm80_prefill_dedup_nv12_split` 在各岛内独立 `atomicCAS` 分配槽位（`P0 != P1`），若后续 NV12 gather 失败，绝不可落入跨岛 4 卡 `all_gather`，必须 fail-closed 回退本卡 `hisparse_gather_compact`。
8. **动态 YOCO skip-tail 的 partial-trim 与 PIECEWISE 顺序**：只要 `kept_lens < query_lens` 使解码层 SWA KV 已填区间不足 `window`，必须记录 `seq_lens - kept_lens`；且当 `PIECEWISE` 仍会进入 `_prepare_replay_batch()` 时，禁止在 `prepare_attn()` 中提前清零 `_skipped_swa_end_np`。
9. **LMCache L2 磁盘封顶**：通过 `LMCACHE_L2_MAX_GB=120` 参数化 `--l2-adapter` `max_capacity_gb`，避免无上限膨胀打满根分区。

---

## 5. 负向实验（实测淘汰清单）

| 实验项 | 结论 | 原因 |
|---|---|---|
| `Track B v1`（`mma.m16n8k32` E2M1×INT8 MoE） | **淘汰** | GA100 每 32 通道一次的 `I2F.F32.S32` 缩放落在 XU 管线（`32–48 cyc/warp`），慢于 BF16 `m16n8k16` 直接 FP32 累加（`32 cyc/warp`），由此转向并胜出 **Track B-v2**。 |
| Wave-2 中批次解码 `BM=16/32` BF16-TC MoE | **淘汰** | `canoziia` `dsv4_mxfp4_decode`（`bs=8`）在 `M=48..192` 领先 `+0.64–5.98 ms/40L`，保持 `MIN_M=256` 最优。 |
| Wave-2 融合 `router_align_sm80`（`bs=8`） | **淘汰** | `canoziia` `_fgta` 在 `M=6/12` 胜出（`12.84/9.83` vs `16.68/16.70 µs`），非融合在 `M=192` 胜出（`27.54` vs `33.12 µs`）。 |
| Wave-2 分组 `wo_a`（`woa_sm80` 与 `2× cublasLt`） | **淘汰** | 解码 `r2.woa_marlin_ksplit` 全段胜出（`6.17–30.70` vs `8.71–45.51 µs`）；预填 `torch.einsum`（`150.5–324.5 µs`）同时击败 `lt_total`（`209.3–567.7 µs`）与 `lt_pretransposed`（`162.7–400.2 µs`）。 |
| `VLLM_OPT_DENSE_HDLAB_SEL=1` | **保持 `0`** | `OPT_PROFILE=auto` 已启用无锁 `ksplit_nobar`，`M <= 64` 持平且零额外工作区（省 `34 MiB/GPU`）。 |
| 上游单副本 `VLLM_DSV41_HOST_KV_OFFLOAD=1` | **`v0.4.0` 已攻克** | 上游单副本池强制跨 QPI 读内存导致 `-22% ~ -24%` 预填回退；`v0.4.0` 改造为双岛 NUMA 镜像 + NV12 1/2 拆分 gather + $O(N)$ GPU 去重后反超 `+12% ~ +19%`，活跃 KV 升至 `3.46M–7.64M`。 |
| `VLLM_HIER_V9_AR_DTYPE=fp4_moe`（4-bit MoE AR） | **由 `int6` 替代** | `C=32` 较 `int6` 仅省 `<0.5 ms/步`，但 4-bit E2M1 激活量化存在长上下文 passkey 退化风险（`32×155K` 曾掉至 `31/32`）；`int6` 8/8 门禁全绿且性能持平/更优。 |
| `LMCACHE_L1_SIZE_GB=128` | **淘汰** | `cudaHostRegister` 页表占用 `~536 MiB/GPU`，与稠密图并存易 OOM；`64 GiB` 零 OOM 最稳。 |
| 单卡降压/超频（`+225/1590`, `+150/1560`） | **淘汰** | 合成烤机全过但在真实 vLLM 混合核瞬态下有一张 128-SM 卡触发 `Xid 172/48`；默认 V/F + `270 W` 零 Xid。 |
| 跨 QPI 零拷贝读用 `ld.global.cg` | **淘汰** | 绕过 L1 将 128B 合并 PCIe 读打碎为 32B sector（`M=144..192` 慢 `+5–6 µs`）。 |
