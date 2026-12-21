# 优化账本、显存预算、物理天花板与排坑详解（`v0.1.0 – v0.9.0`）

[English](OPTIMIZATION.md) · 简体中文

本文档完整记录在 4× CMP 170HX 80GB（Dual-NV12 TP=4）上调优 `DeepSeek-V4.1-Flash`（`canoziia/vllm-sm80`）的精确显存账本、0-spill SM80 算子设计、270 W 物理屋顶归因以及所有**负向实验与硬件排坑**。

---

## 1. 精确显存账本（单卡可用 `79.30 GiB`，`v0.3.0 – v0.9.0`）

80 GB CMP 170HX（标称 `81,920 MiB`）扣除 ECC/驱动开销后，CUDA 可用上限为 **`79.30 GiB`（`81,201 MiB`）**。`v0.2.0` 中 `MAX_NUM_BATCHED_TOKENS=4096` 会触发 OOM；`v0.3.0` 通过三项结构性瘦身合计腾出 **`~504 MiB/GPU`**，在保住 `>= 1.06M` GPU KV 的前提下无 OOM 解锁 `4096` 预填块；`v0.4.0 – v0.6.0` 通过 Dual-NV12 HostKV 将活跃 KV 扩至 **`3.46M–7.64M`**，并以原地 Engram（`-160 MiB`）+ `model.py` 已死张量提前释放（`-200 MiB`）彻底封死 32 路 120K 并发峰值 OOM：

| 组成项 | 单卡显存 | 变化与说明 |
|---|---:|---|
| 模型权重（`DeepSeek-V4.1-Flash` TP4） | `72.35 GiB` | `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`（`0.904 GiB` ViT 卸载）+ **共享 `INT8-g128` Marlin `lm_head`**（相对 BF16 省 `155.3 MiB`，相对 BF16+FP8 草稿头省 **`313.2 MiB`**） |
| GPU L0 KV 池（`v0.3.0`: `1.22 GB` → `v0.4.0–v0.8.1`: `1.60 GB` → `v0.9.0`: `1.50 GB`） | `1.14 → 1.49 → 1.40 GiB` | `v0.3.0`: `1.06M–1.32M` GPU KV → `v0.4.0–v0.8.1`: `3,459,085–7,643,462`（1M 的 `3.30×–7.29×`）→ `v0.9.0`: **`3,200,655–7,072,416` 活跃 tokens**（1M 的 `3.05×–6.74×`，重压后空闲余量 `+134 MiB/GPU`） |
| CUDA Graphs（`FULL_AND_PIECEWISE` 解码 + 预填） | `~1.30 → 1.40 GiB` | 稠密解码桶 `1,2,3,4,6,8,12,16,24,32:2-5` + 14 个混合宽度桶 `16..192`（`v0.8.0` 新增 `112, 144, 176`）+ 5 张分段预填图（`v0.6.0` `HYBRID_MOE=1` `+20 MiB`，`v0.7.1` 40 层延迟混合 `+40 MiB`，`v0.8.0` +3 混合桶 `+40 MiB`） |
| `HierNv12 v8.1 / v9 / H2_INT6 / AG_H1` 工作区（`<= 40 MiB`） | `0.14 GiB` | `147.6 MiB/GPU`（按 50/50 精确缩槽省 `108.8 MiB/GPU`；`v0.6.0` `ag_h1` 独立 `4 × 128 KiB` 乒乓槽仅增 `+0.5 MiB/GPU`；`H2_INT6` `0 B`） |
| Track D-v2 `_FN_BF16_CACHE`（`80 × 0.9375 MiB`） | `+0.07 GiB` | `+75.0 MiB/GPU`（保持 `VLLM_OPT_DENSE_HDLAB_SEL=0` 省 `34 MiB/GPU` 抵消约 45%） |
| 零显存 HDLAB `_ext` cuBLAS/cuBLASLt 句柄复用 | **`0.00 GiB`** | 复用 PyTorch `current_blas_handle()` + `0.94 MiB` 共享暂存（相对独立句柄省 **`82 MiB/GPU`**，`0` 预填 OOM 告警） |
| Track E（概率采样 + 异步 `top_p` + 分块 AG） | **`0.00 GiB`** | `0 B` 静态显存；路径 2 每块 `del gathered` 将瞬时峰值压在 `16 MiB` |
| LMCache L1 SHM GPU 页表（`64 GiB` L1） | `0.26 GiB` | `cudaHostRegister` 实测约 `~4.2 MiB/GPU` 每 GiB L1 |
| **热身后 / 压测后空闲显存（`v0.3.0`）** | **`1,375–1,427` → `1,167–1,219 MiB`** | **`0` OOM / `0` Xid / `48/48` NVLink 零增量** |
| **`v0.4.0 / v0.5.0`（`1214` + `HostKV=1` + `KV=1.60 GB` + 原地 Engram）** | **`1,131–1,189` → `319–365 MiB`** | **`3.46M–7.64M` 活跃 KV**；原地 Engram 省 `160 MiB/GPU` 峰值；`LMCACHE_L2_MAX_GB=120` LRU 封顶；**`0` OOM / `0` Xid / `0` 抢占** |
| **`v0.6.0`（`HYBRID_MOE=1` + `AG_H1` + `model.py` 提前释放）** | **`1,119–1,171` → `473–523 MiB`（短解码）/ `33–83 MiB` 未映射 NVML（333K+32×120K）** | 混合 MoE 图池 **`+20 MiB`** + `ag_h1` **`+0.5 MiB`**；`model.py` 在 `engram.wkv` 前提前释放 **`~200 MiB/GPU`** 消除 LMCache 短路突发 `M=4096` OOM；**`0` OOM / `0` `expandable_segments` 告警 / `0` Xid** |
| **`v0.7.0`（`MQA_FAST_DECODE=1` + `HYBRID_MID_MIN_M=80` + `NVLINK_DECODE=0`）** | **`1,117–1,189` → `373–445 MiB`（`333K + 2×[32×120K]` 重压后）** | Track 2A/4B 零额外静态显存（负向 Track 1/3 不入线上 overlay）；`NVLINK_DECODE=0` 跳过对端 `gpu_slab` IPC 映射，双轮 `32×120K` 压测后仍余 **`373–445 MiB/GPU`**；**`0` OOM / `0` 粘性 NV12 / `0` Xid** |
| **`v0.7.1`（40 层延迟融合混合 MoE 解锁 + 深度审查全量加固）** | **`1,085–1,157` → `465–537 MiB`（`333K + 2×[32×120K]` 重压后）** | 捕获 40 层延迟混合图使 `Graph capturing` 升 `+40 MiB`（`1.34–1.36 GiB`），但重压后剩余显存反增 **`+92 MiB/GPU`**（`465–537 MiB/GPU`）；**`0` OOM / `0` 粘性 NV12 / `0` Xid** |
| **`v0.8.0`（5× 分片 Engram + `defer_coeff` + 合并 INT6 + `th=6/c11` + `M0=2560` + 14 混合桶）** | **`1,057–1,129` → `359–429 MiB`（3.84M 重压后）** | Dual-NV12 分片 Engram 直接消除 **`200 MiB/GPU`** 全量 `wkv` AG 缓冲（叠加 `160 MiB/GPU` 原地 `_post_wkv_sharded`），且静态显存开销为 `0 B`；合并 v9 INT6 零显存开销；新增 `+3` 混合宽度图（`112, 144, 176`）使 `Graph capturing` 仅升 `+40 MiB`（`1.38–1.40 GiB`），启动空闲仍余 **`1,057–1,129 MiB/GPU`**，3.84M 重压后余 **`359–429 MiB/GPU`**（较 `v0.7.1` `-106.75 MiB` 已精准闭合 = `-28 MiB` 图池/`_h_part` + `-78.75 MiB` `SPLIT_MOE=0` 不拆分 `M=4096` `intermediate_cache13` 高水位，零泄漏）；**`0` OOM / `0` 粘性 NV12 / `0` Xid** |
| **`v0.8.1`（深度审查加固 + `ENGRAM_SHARDED_MIN_M=1` + `SPLIT_MOE=auto` + `LMCACHE_MAX_GAP=960`）** | **`1,059–1,111` → `313–365 MiB`（3.84M 重压静置后）** | 全部 6 项 P1 修复与 3 项提速零静态显存开销（`Graph capturing: 1.40 GiB`, `46 s`）；**`0` OOM / `0` `_scales_ok` 捕获未命中 / `0` LMCache `Session not found` / `0` 粘性 NV12 / `0` Xid / `+0` NVLink 错误** |
| **`v0.9.0`（六赛道全栈：`PREFILL_GROUP=8` + `1→3` Engram 广播 + `coal_v2` 64-CTA + 27 项 `splitk_wide` + `COLD_W2=c11` + `flat_ag_4_bytes` + `KV=1.50 GB`）** | **`1,155–1,207` → `447–499 MiB`（`333K + 32×120K` 重压静置后）** | `VLLM_KV_CACHE_MEMORY=1500000000`（`-95 MiB`，保住 **`3,200,655–7,072,416` 活跃 KV / 1M 的 `3.05×–6.74×`**、`7,109` 共享块）+ 关闭占显存 `2c`（`+20 MiB` 私有图池）与 `W6`（多流分配碎片），使重压后余量反增 **`+134 MiB/GPU`**（`Graph capturing: 1.38–1.40 GiB`, `41 s`）；**`0` OOM / `0` 抢占 / `0` vLLM 错误 / `0` LMCache 告警 / `0` Xid** |

---

## 2. 全栈工程演进（`v0.3.0 – v0.9.0`）

### 2.1 分段预填图与共享 `INT8-g128` `lm_head`（`opt123`）
1. **`FULL_AND_PIECEWISE` 分段预填图**：从 `FULL_DECODE_ONLY` 切到 `prefill_cudagraph_capture_token_sizes=[16,32,64,128,192]`，消除 Broadwell-EP 上 43 层 eager Python 调度开销，短提示 TTFT 从 **`170–188 ms → 52–83 ms`（`-51% ~ -72%`, `3.3×`）**，16K 热预填从 `159 ms → 62 ms`（`2.6×`）。
2. **共享 `INT8-g128` Marlin `lm_head`**（`overlays/dspark_fp8_head.py`, `dspark.py`, `model.py`）：将 `lm_head.weight` 一次性量化为 `uint8b128` Marlin W8A16（`160.3 MiB/rank`），主模型与 DSpark 草稿头共用（`cos = 0.999974`, `top1 = 99.61%`, **`KL = 0.0030`**，比上游 FP8 草稿头 `0.0215` 低 7 倍），净省 `313.2 MiB/GPU` 并支撑 `MAX_NUM_BATCHED_TOKENS=4096`。

### 2.2 零显存 HDLAB 预填算子移植（`kernels/hdlab_sm80/`）
从 [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（`dd09518`, Apache-2.0）精选 5 个核心源码文件，并新增 `_ext` C ABI（`sm80_bf16_gemm_lt_nt_ext`、`hdlab_mhc_mix_gemm_cublas_ext`）直接复用 PyTorch 当前 cuBLAS/cuBLASLt 句柄，消除独立句柄占用的 `82 MiB/GPU` 及 54K–430K 预填期间的 `170` 次 `expandable_segments` OOM 告警。所有模块均**禁用 `--use_fast_math`** 且验证 `0 B stack / 0 B spill`。

### 2.3 Track A — 预填对齐与 `HierNv12-RS/AG-INT8`
- 收紧 `overlays/marlin_utils_fp8.py` 的 `cublasLt` 入口条件为 `m >= 768 and ((m & 255) == 0 or m in (1344, 2752))`，不规则尾块回退 `torch.mm` 避免 auto-tune 抖动。
- 在 `overlays/host_shm_all_reduce.py` 实现 6 个 0-spill `HierNv12-RS/AG-INT8` 核，修复非 32 倍数尺寸下的跨块 NVLink 竞态（`M=4/12/100/1000` RS、`S=1/3/25/250` AG 全 `bd == 0`），对 FP16 scale 做了 `amax <= 65504 * 127` 钳制杜绝 `0 * Inf = NaN`，移除 Stage-1 双重序号递增。

### 2.4 Track B-v2 — 原创 0-Spill SM80 BF16-TC 分组 MoE（`kernels/mxfp4_bf16tc_sm80.cu`）
- **核心设计**：单 FP32 累加器（`acc[M_TILES][4][4]`，64 寄存器 vs 双条带 128 → `BM=64` 达 3 CTAs/SM、`BM=32/16` 达 4 CTAs/SM，12 个核全 0 spill）、单乘预缩放 UE8M0（`(e+126)<<7` 对 `e <= 128` 精确）、消除二次 reference-tail 启动、自适应 `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)`、`MIN_M=256`（`v0.4.0` 下探至 `193`）。
- **实测收益**：`mid_cos = 0.9999945`, `out_cos = 0.9999866`；`M=48..4096` 领先 `hdlab BM=64` **`1.14×–1.51×`**，直接推动 `4K×16` 与 `1K×64` 并发预填跳升 **`+8.69%–+8.90%`**。

### 2.5 Track C — `HierNv12 v8.1` + `v9` 解码通信融合
- **`v8.1` 竞态与显存加固**：隔离 `flat` / `flat_v7` / `flat_v8` 数据槽位，统一所有 5 条 H1/H2 路径共用 `_hier_seq_h12`（每次 `advance_seq_all()` 同步推进 32 槽），并按 `max(split, 100-split)% + 64 KiB` 缩槽省 `108.8 MiB/GPU`。
- **`v9` 融合后折叠（`VLLM_HIER_V9_MHC_FUSE=1`）**：在通信 CTA 内融合 `moe_sum` + `shared_add` + `mhc_post_collapse` + RMSNorm（`M=192` CUDA Graph 省 `-1.39 ms/步`，`bd == 0`，`|v|=1e8` 零 NaN）。

### 2.6 Track D-v2 — 单项 BF16 `mHC` 混合（`overlays/ampere_mhc.py`）
- 用单项 BF16 TensorCore `CoefficientsMmaBf16`（`m16n8k16`）替代双项 hi+lo FP32 MMA，`fn` 权重 HBM 流量减半（`157 → 78.6 MB/步`）、MMA 减半（`2× → 1×`）、权重/累加寄存器减半（`120→60` / `24→12`），配合带版本 `_FN_BF16_CACHE` 实现 `cos >= 0.9999996` 与捕获 0 miss。

### 2.7 Track E（Wave-2）— `T > 0` TP 本地概率采样与分块 `HierNv12` AG
- **路径 1（`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`, `overlays/model_runner.py`）**：接入 `argmax_sm80.cu` 的 6 个 0-spill IEEE-754 核，将 `[192, 32320]` BF16 logits AllGather（TP4 `49.64 MB`）压缩为两轮 `16 B/行` 扁平包（TP4 `14.34 KB`，净减 **`49.63 MB`**），带完整前置 rank 一致 fail-closed 守卫。
- **路径 2（`VLLM_HIER_AG_CHUNKED=1`, `overlays/cuda_communicator.py`）**：位级精确行分块 `HierNv12` AllGather（`1.44×` 加速，瞬时峰值压在 `16 MiB`）。

### 2.8 `v0.4.0` 升级 —— `DeepSeek-V4.1-Flash-1214`、Dual-NV12 HostKV、认证异步 `top_p/top_k`、`INT6` v9 与动态 YOCO Skip-Tail
1. **Dual-NV12 Host-RAM 稀疏 KV 卸载**：双岛 NUMA 本地镜像（每岛 `5.28 GiB`, `mbind=True`）+ 8 个 0-spill SM80 核（岛内 50/50 拆分读 + NV12 P2P 互换），加固 NV12 dedup 回退严格走本卡 `hisparse_gather_compact`。
2. **认证精确 TP 本地 `top_p/top_k` 异步采样（`kernels/tp_local_topp_sm80.cu`）**：5 个 0-spill IEEE-754 核（`528 B/行` top-64 + LSE + 1-ULP `nextafterf` `cut_val` 证书），彻底抹平 `T=1.0, top_p=0.95` 采样税。
3. **`HierNv12 v9` 紧致 `INT6` 解码通信（`VLLM_HIER_V9_AR_DTYPE=int6`）**：跨岛解码流量较 INT8 再降 `25%`，规避 4-bit `fp4_moe` 长上下文 passkey 风险。
4. **动态 YOCO Skip-Tail 与原地 Engram**：修复 partial-trim / `PIECEWISE` 竞态（`6/6` 单测），原地 `_post_wkv` 峰值省 `160 MiB/GPU`。

### 2.9 `v0.5.0` 升级 —— `H2_INT6` 预填通信、HostKV 零 miss 早退/零同步预填与混合占用 `BM=64`
1. **`HierNv12 H2_INT6`（`VLLM_HIER_AR_H2_INT6=1`）**：`hier_nv12_rs_int6`（`37` regs）与 `hier_nv12_add_ag_int6`（`40` regs, `0 B spill`）将 256 元素超块压至 `208 B`（跨路 DMA `-23.5%`，`0 B` 额外显存，`bd == 0`, `cos = 0.999757`），4 卡较 `H2_INT8` 快 **`1.16–1.18×`**（较 `H2_BF16` 快 `1.92×`）。
2. **HostKV 零 miss 解码早退 + 零同步预填 `gather_dev`**：跨 rank 对称 1-warp 检查在 `swap_c <= 0` 时跳过每步 8 次 NV12 system barrier（`C=1` 省 `-0.30 ~ -0.43 ms`）；第 9 个核 `sm80_prefill_gather_nv12_split_dev`（`24` regs, `0 B spill`）让热复用尾块（`T <= 341`）做到 **0 次 CPU-GPU 同步**。
3. **混合占用率 `BM=64` BF16-TC MoE**：将短 K 循环 `BM=64 w2`（`FUSE_SWIGLU=false`）压至 `127–128` regs（`4 CTAs/SM`, `150.5 KiB <= 164 KiB` SMEM, `0 B spill`），同时为 80-tile `w13` 保留 `3 CTAs/SM`（`136` regs, `48 KiB` L1），`M=2048` 切片提速 `+3.1%`。

### 2.10 `v0.6.0` 升级 —— 七大优化赛道、HostKV 深度加固与 `-200 MiB/GPU` 峰值显存修复
1. **Track #7 — 混合 TP=4 冷热拆分 MoE（`VLLM_OPT_TP4_HYBRID_MOE=1`, `kernels/mxfp4_bf16tc_sm80.cu`, `overlays/dsv4_mxfp4_decode.py`）**：
   - 新增第 13 个核 `sm80_align_hybrid_tp4_kernel`（`22` regs, `0 B spill`），按 `THRESH=16`（`MIN_M=128`）将冷专家（`< 16` tokens）留给 `dec2`、热专家（`>= 16` tokens）在辅助流并发交由 0-spill `BF16-TC BM=32`（`CONCURRENT=1`，图池仅增 `+20 MiB`）。
   - GPU-0 `6/6` 全胜（`M=128` `1.08–1.185×`, `cos >= 0.999994`）；线上单变量 A/B 在 `C=32` 再省 **`-1.30 ~ -2.45 ms/步`**（`counting C=32`: **`4,433.1 tok/s / 41.89 ms`**, **`+5.6%`** vs `v0.5.0`；120K `counting C=32`: **`3,576.6 tok/s / 51.96 ms`**）。
2. **Track #2 — 170HX 实测 TP=4 Dense `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`VLLM_OPT_TP4_KSPLIT_NOBAR=1`, `overlays/dsv41_dense_mxfp8.py`）**：
   - GPU-0 实机扫描（`benchmarks/results/tp4-270w-1214-v060-dense-ksplit.json`）启用无锁 `ksplit_nobarrier_split`（`cfg ∈ {32, 42, 62, 82}`），将 `(1280, 12288)` 提速 **`3.67×–6.10×`**（`M=24: 101.48 → 16.62 µs`），其余宽矩阵与 `swiglu` 提速 `1.04×–1.38×`（全 `cos = 1.0`, `M=1..64` 穷举全过），推动 `counting C=8` 跳升 **`+4.5% ~ +6.5%`**。
3. **Track #3 — 零显存开销 `HierNv12` `hier_ag_h1_4` Indexer AllGather（`VLLM_HIER_AG_H1=1`, `overlays/host_shm_all_reduce.py`, `overlays/ampere_indexer.py`）**：
   - 3 个 0-spill `hier_ag_h1_4` 模板实例（`48` regs, `4 B` smem）配独立 `4 × 128 KiB` 乒乓 IPC/宿主槽位（`+0.5 MiB/GPU`），Indexer top-k AllGather 实测提速 **`1.81×–1.92×`**（`96 KB: 70.59 → 36.77 µs`, `122.9 KB: 73.49 → 40.58 µs`, `bd == 0`）。
4. **Track #4a/b & #1b — 变长分组 `paged_mqa_logits`（`group=6`）、`C=1` TP=4 行分片与多请求紧凑 Reader（`overlays/ampere_indexer.py`, `overlays/mqa_logits.py`）**：
   - 去重变长分支共享内存分配与 query 解码，并将 `C=1` indexer 行分片到 TP=4（120K `rows=48` 提速 **`2.48×`**, `1.172 → 0.473 ms`, `6/6` GPU 位级一致 `max_abs = 0.0`）。
5. **Track #1a — LMCache 本地覆盖 `lookup` + `end_session` 短路（`VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP=1`, `overlays/lmcache_mp_connector.py`）**：
   - 本地 GPU + HostKV 已完整覆盖前缀时跳过同步 `lookup` 与 `end_session` RPC（`0` 条 `Session not found` 告警），120K 热 TTFT 缩短 **`-14.4% ~ -33.8%`**（`C=32: 5.83–6.34 → 4.20–4.65 s`）。
6. **Track #1c & 加固 — 岛内 NV12 发布屏障 + P0/P1 修复 + `model.py` `-200 MiB/GPU` 峰值显存修复**：
   - 第 10 个 HostKV 核 `nv12_island_barrier_kernel`（`14` regs, `0 B spill`, **`17.56 µs/次`**）推动 `256K`（`333K` tok）冷预填再涨 **`+2.3% ~ +3.5%`**。
   - P0/P1 加固：`gather_dev` 越界跳过 + 溢出跨卡对称 `-1` 映射（`33/33` 4 卡通过）、`exit_barrier` 释放序、`entry_barrier` 粘性错误快速中止、非捕获周期 `RuntimeError` fail-closed（`59/59` CPU 通过）；`overlays/model.py:3559–3571` 在 `layer.engram(...)` 前释放已死 `hidden_states, residual, post_mix, res_mix` 净省 **`~200 MiB/GPU`**，彻底根除 32 路 120K 同步热接入 OOM。

### 2.11 `v0.7.0` 升级 —— 位级精确 `BF16x2` Indexer `MqaLogits` 与中等批量混合 TP=4 MoE
1. **Track 2A — 向量化 `BF16x2` MXFP4 Indexer 解码 + 单页 tile 查表外提（`VLLM_DSV41_MQA_FAST_DECODE=1`, `overlays/mqa_logits.py`）**：
   - 用 `e2m1x2_bf16`/`ue8m0_bf16x2` 向量化转换、批量 `issue_u32`/`issue_s32` 预取及 `block_size % 64 == 0` 单页外提替代标量逐键解码与逐键查表。
   - GPU-0 100% 位级一致（`max_abs = 0.0`, `137/137` CPU 全过）；2×2 消融实测 120K 解码 **`-16.6%`（`1.20×`）**、256K 解码 **`-21.0%`（`1.27×`）**、120K/256K 预填 **`-6.7% ~ -7.2%`（`1.07–1.08×`）**，将线上冷预填推至 **`14,540 / 13,802 / 12,432 tok/s`**（`64K/128K/256K` 全线历史新高），120K `C=1` 升至 **`532.3 / 320.6 / 265.0 tok/s`**。
2. **Track 4B — 中等批量（`M=80..127`）混合 TP=4 MoE（`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`, `MID_BM=32`, `MID_THRESH=8`, `overlays/dsv4_mxfp4_decode.py`）**：
   - 将混合 TP=4 MoE 扩展至 `M=80..127`（`v0.7.1` 含原生对齐的真冷 L2 扫描：`M=80: 1.09×`, `M=96: 1.05×`, `M=112: 1.09×`；`M=48/64` 保持原生 `c1`；`W13_C13_MIN_M=128`），在 `v0.7.0` 即已将 `prose C=32` 步耗时缩短 `-3.01 ms`（短）与 `-1.86 ~ -3.19 ms`（120K）。

### 2.12 `v0.7.1` 升级 —— 40 层骨干延迟融合混合 MoE 解锁与深度审查加固
1. **40 层骨干延迟融合混合 MoE 解锁（`overlays/dsv4_mxfp4_decode.py`, `verification/patch_tp4_hybrid_moe.py`）**：
   - `DeferringMarlinExperts.apply()`（`quantization.py:333`）在 `M <= 192` 的全部 40 层骨干 `E=384` MoE 中以 `mul_topk_weights_in_gemm2=False` 调用 `fused_marlin_moe`，以配合 `HierNv12 v9` 的 `AllReduceMHC.finalize`。放开 `mul_topk_weights_in_gemm2=False`、为 `ops2.gemm` W2 与 `opt_mxfp4_bf16tc_w2` 接通未加权输出、启用 `will_use_hybrid()` 跳过冗余对齐并加装 `_h_fallback_align` fail-closed 守卫后，一举拿下 **`15/15` 项 `C=32` 全线历史新高**（短上下文 `+4.1% ~ +13.4%`，`counting C=32` 达 **`4,657.6`** / **`4,606.5（39.19 ms）`** @ `p=0.95`，120K `counting C=32` 达 **`3,747.4（49.54 ms）`** @ `p=0.95`，`prose C=32` 达 **`2,215.1（35.35 ms）`**）。
2. **全部 5 项 P0 / 7 项 P1 / P2 深度审查修复**：
   - 消除 `overlays/mqa_logits.py` 中 3 处 `.contiguous().data_ptr()` 临时对象 CUDA UAF（P0-3），将 `VLLM_DSV41_INDEXER_FUSED_BLKMAX` 代码默认改回 `"0"`、清理孤立 `V060 END` 标记并修复 `block_max_out` CuTe 对齐 `16 → 4`（P0-4/P1-8）。
   - 在 `mxfp4_bf16tc_sm80.cu`（`REDUCE_MODE=1/2`）增加 `cudaMemsetAsync` 前置 `uintptr_t` 字节区间重叠守卫（GPU-0 验证 `rc1=-1, rc2=-1`），清理 `sm80_align_hybrid_tp4_kernel` 4 KiB 冗余 smem（`8208 → 4112 B`），修复 `MID_MIN_M <= 0` 关闭逻辑、`_custom_ops.moe_sum` 3 参调用与捕获期禁毒化（P0-1/P0-2/P1-3）。
   - 用 `__shared__ uint4 s_tx_pk[10][13]` 合并写重构 Track 1（`patch_hier_v9_fd.py`）+ `spin_eq` 退避，4 卡 `M=192` 延迟降 **1.90×**（`221.32 → 116.78 µs`），因仅在 `M=160/192` 小胜 `1.004×/1.013×` 且 `M=48..128` 仍 `0.944×–0.976×` 继续保持关闭。
   - 修复全部 15 项宿主机 CPU 自检开箱即跑、修正 `verify_dense_wide_m192.py` 异步冷 L2 冲刷与 `--min-speedup 1.03` 门禁，并将核数账本精确校正为 `64/64` 栈核（`50` 启用 + `14` 关闭）+ `10` 独立验证 = `74/74` 全 0-spill。

### 2.13 `v0.8.0` 升级 —— 破 5K 解码、15K 冷预填、无损 5× Engram、`defer_coeff` 重叠与 0-Spill 合并 `INT6`
1. **Track 1 — `defer_coeff` 反重叠缺陷修复（`VLLM_OPT_DEFER_COEFF_FIX=1`, `overlays/dsv4_mxfp4_decode.py`, `verification/patch_tp4_hybrid_moe.py`）**：
   - 此前 `fire_pending_mhc_coeff()` 仅在 `fused_gate_topk_align()`（`M <= 48`）内触发，导致 40 层骨干（`M = 49..192`）与 3 层 DSpark（`M = 9..192`）的 `CoefficientsMmaBf16`（`mhc_stream`）完全在 MoE 之后串行。在 `try_run()` 顶部幂等触发 `fire_pending_mhc_coeff(hidden_states.device)` 后（CUDA Graph 安全），GPU-0 实测 **`1.97×` 并发重叠**（`7.207 vs 14.163 ms`, `order_fired_before_moe=True`）。
2. **Track 2 — Dual-NV12 Engram 无损 5× 降带宽 + 2D `embed` AG（`VLLM_DSV41_ENGRAM_HIER_SHARDED=1`, `overlays/model.py`, `overlays/engram.py`, `verification/patch_v080_engram_nv12.py`, `verification/verify_v080_engram_nv12.py`）**：
   - 在不依赖全互联 Lamport P2P 的前提下为 Dual-NV12 TP=4 解锁上游无损 `_post_wkv_sharded`：将 3D `[M, 6, 256]` `embed` 展平为 2D `[M, 1536]` 走 `HierNv12` AG（**`1.26×–1.37×`**, `M=4096: 3,617.3 → 2,638.6 µs`），仅对 `[M, 8]` FP32 `stats` 做精确 FP32 AR，仅对占 `wkv` `1/5` 的 `V`（`[M, 5120]` BF16）走精确 BF16 `HierNv12`（`V_BCAST_MODE=hier_bf16`, `use_int8=False`, **`max_abs = 0.0`, `bd = 0`**, CUDA Graph `10×` 重放 `max_abs = 0.0`），`wkv` 实测 **`3.21×–5.06×`**（`M=192: 746.2 → 181.3 µs` [`-1.13 ms/步` 跨 2 层]；`M=4096: 14,419.3 → 2,851.9 µs` [`-23.13 ms/块` 跨 2 层]）并省去 `200 MiB/GPU` 全量 `wkv` AG 缓冲。
3. **Track 3 — 0-Spill 合并 `13×uint4` `HierNv12 v9` INT6 通信（`VLLM_HIER_V9_INT6_COALESCED=1`, `T2=0`, `overlays/host_shm_all_reduce.py`, `verification/patch_v080_hier_v9_coalesced.py`, `verification/verify_v080_hier_v9_coalesced.py`）**：
   - 新增 4 个 0-spill SM80 入口核（`hier_v9_h1_int6_coal_post_collapse<0/1>` [2 启用, `96` regs, `4,256 B` SMEM] + `hier_v9_h1_int6_t2_post_collapse<0/1>` [2 环境变量关闭, `96` regs, `19,624 B` SMEM 无 bank 冲突 `s_qsave[3][640]`]，全部 `0 B stack / 0 B spill`），用 SMEM 暂存 13-lane 合并 `st_cg_16` TX 与 L1 缓存 `uint4` RX 取代碎片写读（`bd = 0`，`M=16..192` 全胜 `1.015×–1.065×`, `M=160: 102.74 → 96.49 µs`, `M=192: 117.20 → 111.71 µs`）。栈核账本升至 **`68/68`（`50` 启用 + `18` 关闭）+ `10` 独立验证 = `78/78` 全 0-spill**。
4. **Track 4 — 冷 L2 混合 MoE `THRESH=6` + `COLD_W13_CFG=c11`、预填 `M0=2560` + `SPLIT_MOE=0` 与 `+3` 混合桶（`verification/patch_v080_prefill_m0.py`, `verification/verify_v080_overlap_moe.py`）**：
   - GPU-0 冷 L2 扫描（`BM=32, mul_tw=False`）定位全局最优点 `THRESH=5..6` + `COLD_W13_CFG=c11`（`E=384 M=192: 0.863 ms` vs `v0.7.1` `0.959 ms`，`-96 µs/层`；`E=128` `c11` `6/6` 全胜）。线上候选 A vs B A/B 确认 `SPLIT_MOE=0 + PREFILL_AR_M0=2560` + 3 个新增混合桶（`112, 144, 176`）全面胜出，一举实现短上下文 `C=32` **破 5K**（`5,092.5 tok/s / 36.60 ms`）、44K 冷预填 **破 15K**（`15,090.35 tok/s / 2.9434 s`）与 120K `C=32` **破 47 ms**（`3,960.5 tok/s / 46.86 ms`）。

### 2.14 `v0.8.1` 升级 —— 深度审查全量加固 + 全批量 Engram（`M>=1`）、自适应 `SPLIT_MOE=auto` 与 LMCache 跨块尾差短路
1. **全批量 Dual-NV12 分片 Engram（`VLLM_DSV41_ENGRAM_SHARDED_MIN_M=1`）**：
   - 4 卡 `--bench-ms 1,4,6,8,16,24,32,40,48,96,192,4096` 实测证实无损 BF16 `sharded[hier_exact]`（`max_abs=0.0, bd=0`）全区间领先 `FULL_AG` **`2.97×–5.18×`**（`M=1: 4.44×`, `M=4: 5.08×`, `M=6: 4.41×`, `M=8: 4.21×`, `M=32: 3.77×`, `M=4096: 5.18×`）。`MIN_M` 下调至 `1` 后 `counting C=8 T=0` **`+6.63% (-1.36 ms)`**、`prose C=8 T=0` **`+5.36%`**，`120K C=1` 三类负载全部压入 `11 ms/步`（`10.58–10.99 ms`）。
2. **自适应 `VLLM_DSV41_PREFILL_AR_SPLIT_MOE=auto`（`overlays/model.py`, `verification/patch_v080_prefill_m0.py`）**：
   - 大块（`M >= 2816`）保持自定义 `M0=2560` 不拆分，中块/尾块（`1024 <= M < 2816`）自动恢复拆分重叠，将**全部 4 档冷预填推高 `+3.13% ~ +4.30%`**（`15,562 / 14,941 / 14,378 / 12,885 tok/s`）。
3. **可选 LMCache 跨块尾差短路（`VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960`, `overlays/lmcache_mp_connector.py`）**：
   - 上界钳制为 `chunk_sz - 1`，跳过 120K 跨 1024 块尾差的冗余 ZMQ/NVMe 查询与 `end_session`，同时只将完整块记为已存保证新块异步回存，实测 **120K `C=32` 热 TTFT 缩短 `-16.4% ~ -20.2%`（`4.52–5.01 s`）**、**`C=1` 热 TTFT 缩短 `-14.5% ~ -26.1%`（`0.525–0.624 s`）**，并将 120K `C=32` 推破 **`4,000 tok/s`（`4,074.8 / 4,038.0 tok/s`）**且 `0` 条 `Session not found` 告警。
4. **全部 6 项 P1 与关键 P2 审查修复（`verification/patch_v081_out_safety.py`, `verification/verify_v081_hardening.py`）**：
   - `hier_v9_h1_int6_t2_post_collapse` 改用共享单调 `gen` + `hier_v9_launch` 补齐 `kRowQ`（`ptxas -v` 复验 4/4 `0 B spill`、4 卡 `40×` 错位/图重放 `bd=0`）；`hdlab_bf16_mm_lt_nt` / `apply_mxfp8_marlin_linear` / `_wo_b_proj` 全路径 `out=` 写入守卫；`_scales_ok()` 单次同步双写缓存 + 捕获未命中 `warning_once`；`engram.py` `nccl_bcast` 捕获回退双分支强制精确 BF16；基准脚本增加 SSE `2.5 ms` 聚簇告警（`acc > 6.0`，`v0.8.1` `0/39` 触发）；`ops/start-tp4.sh` 增加 `lmcache-server` 就绪超时失败退出；CoreText 验证 4 张 SVG `0` 字形重叠。

### 2.15 `v0.9.0` 升级 —— 六赛道全栈跃升（`15.80K` 冷预填、`5,152 tok/s` 36 ms 内生产 `C=32`、500 ms 级 120K `C=1` 热 TTFT 与 `+134 MiB/GPU` 显存余量）
1. **W5（2d）— 分组变长预填 Indexer `MqaLogits`（`VLLM_DSV41_INDEXER_PREFILL_GROUP=8`, `overlays/ampere_indexer.py`, `overlays/mqa_logits.py`, `verification/verify_indexer_v090.py`）**：
   - 单 CTA 打包至多 `8` 行变长预填查询（`heads=32`, 60K/120K/256K 单请求与 16 请求混合 `rows=1027` + `block_max` 全 `max_abs = 0.0`），并经 `_v090_k_gathered` 多子块追踪跳过空 TP 分片冗余 `cp_gather`（`261/261` CPU 全过）。GPU-0 冷 L2 实测 `60K` **`1.478×`**（`7.705 → 5.212 ms`）、`120K` **`1.239×`**（`13.822 → 11.158 ms`），推动**四档冷预填全部创历史新高**（`15,800 / 15,206 / 14,613 / 13,272 tok/s`, `+1.53% ~ +3.00%`）。
2. **W4 — 单向 `1→3` Engram `V` 宿主广播（`VLLM_DSV41_ENGRAM_V_1TO3_BCAST=1` 仅 `> 2 MiB`, `overlays/host_shm_all_reduce.py`, `overlays/engram.py`, `verification/verify_v090_h2_engram_bcast.py`）**：
   - 新增 `hier_nv12_bcast_stage1`（`REG:40, STACK:0, LOCAL:0`）与 `hier_nv12_bcast_stage3`（`REG:54, STACK:0, LOCAL:0`），在预填 `M >= 205`（`> hier_h1_max = 2 MiB`）替代 `zero_ + host_all_reduce(bf16)`（4 卡 `M=256..4096` 提速 **`1.13×–1.202×`**，`max_abs = 0.0, bd = 0`），解码 `M <= 192` 保持单核 `H1`。
3. **W3 — `HierNv12 v9` INT6 `coal_v2` QPI-Push 64-CTA（`VLLM_HIER_V9_INT6_COAL_V2=1`, `QPI_PUSH=1`, `MAX_BLOCKS=64`, `MIN_ROWS=80`, `overlays/host_shm_all_reduce.py`, `verification/verify_v090_hier_v9_coal_v2.py`）**：
   - 4 个模板实例（`REG:96, STACK:16, SHARED:4256, LOCAL:0` —— 0 B 局部溢出；2 个 QPI-push 在 `M>=80` 启用、2 个 pull 关闭），采用 64B 对齐 `192B+16B` 线格式、解耦 RX 与 `v9_ag` 后重叠自有行尾声、`[2][64]` 标志组（`IPC_HEADER_BYTES = 192 KiB`, `seq_h12 = 64`）与边界安全 `advance_seq_v9`。4 卡位级精确（`max_diff = 0, bd = 0`）：`post(Attn)` 在 `M=96..192` 领先 `coal_v081(32)` **`1.011×–1.129×`**（`M=96: 76.74 → 67.99 µs`、`M=128: 89.25 → 84.16 µs`、`M=192: 123.32 → 118.59 µs`），`finalize(MoE)` 在 `M=96..160` 领先 `1.016×–1.036×`，`M <= 64` 保留 `coal_v081(32)`。
4. **W2a + W2b — 27 项冷 L2 `splitk_wide` 与混合 MoE `COLD_W2_CFG=c11`（`VLLM_OPT_TP4_SPLITK_WIDE=1`, `VLLM_OPT_TP4_HYBRID_COLD_W2_CFG=c11`）**：
   - 嵌入 27 项冷 L2 验证 `splitk_wide` 调度项（`M=72..192`, `1.015×–1.433×`, `min_cos = 1.0`）并采用严格向上取档 `return None`；GPU-0 冷 L2 `BM=32`（`concurrent=1`）扫描 `(THRESH=6, c11, c11)` 居**总榜第 1**（`5,149.7` vs `v0.8.1` `c11/c2` `5,293.1 µs`，`count` `4/4` 胜且 `code M=128/160` 省 `-82.9 / -66.6 µs/层`）。
5. **W1a + W1b — LMCache 块分配上报旁路 + `flat_ag_4_bytes`（`VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT=1`, `VLLM_HIER_AG_TINY_BYTES=1`）**：
   - `flat_ag_4_bytes`（`REG:40, STACK:0, LOCAL:0`）将 `1..4096 B` AllGather 提速 **`7.46×–8.71×`**（`8 B: 202.04 → 26.16 µs`、`24 B: 165.15 → 18.96 µs`）；跳过 `_report_block_allocation_deltas` 将 120K `C=1` 热 TTFT 降至 **`0.503–0.526 s`（`-4.2% ~ -15.7%`）**、`C=8` 热 TTFT 降至 **`1.524–1.637 s`（`-3.6% ~ -11.1%`）**。
   - **累计 SM80 核资源账本（`cuobjdump -res-usage`）**：**`77/77`** 定制栈核（`55` 启用 + `22` 关闭；`73/77 STACK:0, LOCAL:0` + `4/77 coal_v2 STACK:16, LOCAL:0` → **`100% 0 B 局部溢出`**）+ `10` 独立验证核 = **`87/87` 零局部溢出**。

---

## 3. 270 W 物理双屋顶天花板归因

DeepSeek-V4.1-Flash 共 **40 层**（`0..20` 共 **21 层 YOCO 编码层**产出 KV + `21..39` 共 **19 层跨层 KV 解码层**，`sliding_window=128`）：长分块预填执行 `21L`，全深度解码执行 `40L`。

1. **Prefill（`v0.9.0` `270 W` 下 32K–64K `15.2–15.8K tok/s`、128K `14.6K`、256K `13.3K`）**：`4096` 分块下四卡贴满 `270.00 W` TDP（SM 利用率 `95–99%`），耗时分布在 21 层混合占用 BF16-TC MoE（`SPLIT_MOE=auto`, `PREFILL_AR_M0=2560`）、Dense MXFP8 + `cublasLt`、分组变长 `BF16x2` Indexer `MqaLogits`（`PREFILL_GROUP=8`）、Dual-NV12 5× 分片 Engram + `> 2 MiB` 单向 `1→3` 宿主广播、42 次跨岛 `H2_INT6` AllReduce（约 `1.40 ms/次`）及 HostKV NV12 拆分 gather + `17.6 µs` 岛内发布屏障。
2. **Decode `C=32`（`v0.9.0` 短上下文 `5,030–5,152 tok/s`、120K `3,988–4,037 tok/s`）**：由 384 专家 MXFP4 MoE 的 HBM2e 带宽（经 `THRESH=6 / c11 / c11` + `defer_coeff` mHC 重叠压至短上下文 **`35.86–36.74 ms/步`**、120K **`46.01–46.55 ms/步`**）+ 80 次 `coal_v2` QPI-push 64-CTA `INT6` AllReduce + 5× 分片 Engram + 27 项 `splitk_wide` Dense + Indexer/Attn 主导。
3. **Decode `C=1`（`v0.9.0` 开启 `HostKV=1` 下短上下文 `9.41–10.14 ms/步`、120K `10.69–10.98 ms/步`）**：距 `~6.3 ms` 纯 HBM 读权重物理地板仅 ~3.1 ms（`~6.3 ms` 权重 + `~1.8 ms` 80× AR + `~1.3 ms` mHC/Dense/Attn/DSpark/HostKV）。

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
10. **`VLLM_DSV41_COST_MS_FUSED=0` 会覆盖 `VLLM_DSV41_OPT_PROFILE=auto`**：`dsv41_measured_policy.py` 将显式 `"0"` 解释为关闭 `tp4_fused` 并退回单卡 `COST_MS_BASE`（导致 `prose C=32` 暴跌 `-11.6%`）；务必显式配置 **`VLLM_DSV41_COST_MS_FUSED=tp4`**，锁定 `prose C=32` 走统一 `k=2` 满图（`v0.9.0` 稳在 `35.31–37.08 ms`）。
11. **LMCache 短路触发的 `M=4096` 同步接入峰值显存（`overlays/model.py`）**：跳过同步 lookup 后约 29 路本地命中 120K 请求会同批汇入 `M=4096` + `capture_aux=True` 尾块。在 `layer.engram(...)` 前立即 `del hidden_states, residual, post_mix, res_mix` 可抢先释放 **`~200 MiB/GPU`**，零成本消除 `engram.wkv` AllGather OOM 且不缩水 KV。
12. **LMCache `end_session` 闭环**：本地覆盖短路掉 `lookup` 时必须同步跳过 `end_session`，防止服务端持续刷出 `Session ... not found, skipping touch` 告警。
13. **`ksplit_nobarrier_split` 合法配置集合**：仅有无锁子集 `cfg ∈ {32, 38, 42, 48, 62, 82}` 适用于 `ksplit_nobarrier_split`，扫描器严禁混入带自旋表 ID。
14. **`hisparse_resolve_residency` 跨卡非确定性（`v0.6.1` 热修）**：上游 `torch.ops._C_cache_ops.hisparse_resolve_residency` 使用多 warp 并行 LRU 原子操作，即便在两张同为 128-SM 的 GPU 上输入位级一致也会分叉（`T=1`: `ddgi=28/40, dsc=2/40`；`T=192`: `dsc=19/20, dsh=19/20, dsd=19/20`）。务必保持 **`VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`**，解码走本卡 `hisparse_gather_compact` 直读 NUMA 本地镜像（0-miss `~9 µs`、零跨卡 `gpu_slab` 错写与死锁），预填保留 `local_idx == 0` 单主控确定性 `sm80_prefill_dedup_nv12_split` + `gather_dev` + `nv12_island_barrier`。
15. **延迟融合 `mul_topk_weights_in_gemm2=False` 与 `will_use_hybrid()` 跳过对齐失配（`v0.7.1`）**：`DeferringMarlinExperts.apply()` 在 `M <= 192` 的全部 40 层骨干 `E=384` 上均传入 `mul_topk_weights_in_gemm2=False`。若 `will_use_hybrid()` 不校验 `mul_topk_weights_in_gemm2` 而下层分发仍要求 `True`，将使 `sorted_token_ids=None` 并把全部 40 层跌入慢速 `_fused_marlin_moe`（`+3.4 ms/步`）。必须保证上下游判定完全同源、原生支持未加权 W2，并配 `_h_fallback_align` fail-closed 回退原生 `dec2`。
16. **Engram `V_BCAST_MODE` 与 CUDA Graph 安全（`v0.8.0`）**：务必使用 `VLLM_DSV41_ENGRAM_V_BCAST_MODE=hier_bf16`（叠加 `V_EXACT_BF16=1`）而非 `nccl_bcast`：`hier_bf16` 既快 `1.54×–3.32×` 又 100% CUDA Graph 安全，而 `nccl_bcast` 已在捕获期（`torch.cuda.is_current_stream_capturing()`）显式熔断避免通信卡死。
17. **叠加 `patch_v080_hier_v9_coalesced.py` 与 `patch_hier_v9_fd.py`（`v0.8.0`）**：保持 `v9_coal_gate` 带 `not locals().get("_fd_active", False)` 守卫，确保同时开启 `VLLM_HIER_V9_INT6_FD=1` 时绝不会触发 `v9_fd_tail` 22/24 参签名错配。
18. **多子块预填 + `C1_SHARD=1` 的 `cp_gather` 跳过陷阱（`v0.9.0`, `overlays/ampere_indexer.py`）**：禁止空 TP 分片在 `sub0`（`skip_kv_gather=False`）提前 `continue` 跳过 `cp_gather`、又在 `sub1`（`skip_kv_gather=True`）再次跳过；必须用按块追踪的 `_v090_k_gathered` 确保 `sub1` 补采 `k` 缓冲。
19. **Engram `1→3` 宿主广播交叉阈值（`v0.9.0`, `overlays/engram.py`）**：`should_host_bcast` 必须严格以 `nbytes > self.hier_h1_max`（`> 2 MiB`, `M >= 205`）为界：`M=32..192` 走 6 块 H2 DMA 反比单核 `H1` 慢 `0.239×–0.945×`（解码 `+0.5–0.8 ms/步` 回退），而 `M >= 256` 稳定领先 `1.13×–1.202×`。
20. **`splitk_wide` 严格向上取档查表（`v0.9.0`, `overlays/dsv41_dense_mxfp8.py`）**：一旦 `M <= _t` 命中向上取档 `_t`，未收录/被拒的 `(K, N)` 必须立刻 `return None` 回退原生表，绝不可 `continue` 跌入 `_t+1` 档（曾导致 `prose C=32` `M=96` 跌入 `112/128` 档回退 `+1.8 ms`）。

---

## 5. 负向实验（实测淘汰清单）

| 实验项 | 结论 | 原因 |
|---|---|---|
| `Track B v1`（`mma.m16n8k32` E2M1×INT8 MoE） | **淘汰** | GA100 每 32 通道一次的 `I2F.F32.S32` 缩放落在 XU 管线（`32–48 cyc/warp`），慢于 BF16 `m16n8k16` 直接 FP32 累加（`32 cyc/warp`），由此转向并胜出 **Track B-v2**。 |
| `v0.3.0` 全量解码切 `BM=16/32` BF16-TC MoE | **`v0.6.0` 冷热拆分攻克** | 全量 384 专家走 `BM=32` 在冷专家（1–4 token）上填充浪费；`v0.6.0` 按 `THRESH=16` 拆分（`dec2` 冷 + `BF16-TC BM=32` 热）反转为 `C=32` **`+5.2% ~ +5.6%`** 显著收益。 |
| Wave-2 融合 `router_align_sm80`（`bs=8`） | **淘汰** | `canoziia` `_fgta` 在 `M=6/12` 胜出（`12.84/9.83` vs `16.68/16.70 µs`），非融合在 `M=192` 胜出（`27.54` vs `33.12 µs`）。 |
| Wave-2 分组 `wo_a`（`woa_sm80` 与 `2× cublasLt`） | **淘汰** | 解码 `r2.woa_marlin_ksplit` 全段胜出（`6.17–30.70` vs `8.71–45.51 µs`）；预填 `torch.einsum` 同时击败 `lt_total` 与 `lt_pretransposed`。 |
| `VLLM_OPT_DENSE_HDLAB_SEL=1` | **保持 `0`** | 上游 `ksplit_nobar`（及 `v0.6.0` `TP4_KSPLIT_NOBAR=1`）在宽矩阵解码反超 HDLAB `+8.0%–10.7%` 且零工作区（省 `34 MiB/GPU`）。 |
| `VLLM_DSV41_SPARSE_MLA_HEAD32=1` | **保持 `0`** | `v0.5.0` 单变量线上 A/B 证实 `HEAD32=0` 在冷预填（`+1.2%–8.0%`）与 `C=32` 解码（`-1.47 ms/步`）全面胜出。 |
| `VLLM_HIER_V9_FLAT_INT6=1`（`v0.6.0` Track #5a） | **保持 `0`** | 4 卡 A/B 实测 `M <= 6` 为 `70.75 → 76.06 µs`（`0.930×`）：`M <= 6` 受双屏障延迟主导，6-bit 编解码开销超过带宽收益。 |
| `VLLM_DSV41_COST_MS_FUSED=tp4_nv12`（`v0.6.0` Track #6） | **保持 `tp4`** | 更平缓的 `k=2→3` 斜率（`1.211→1.375`）导致 `prose C=32` 过度投机（`-4.5%`）；显式 `tp4`（`1.248→1.517`）锁定 `prose C=32` 稳定走 `k=2` 满图（`37.57–39.77 ms`）。 |
| 上游单副本 `VLLM_DSV41_HOST_KV_OFFLOAD=1` | **`v0.4.0–v0.6.0` 彻底攻克** | 上游单副本池强制跨 QPI 读内存导致 `-22% ~ -24%` 预填回退；经双岛 NUMA 镜像 + NV12 1/2 拆分 + 零同步 `gather_dev` + `17.6 µs` 岛内屏障改造后，实现 `3.46M–7.64M` 活跃 KV 与 32K `14.8–15.1K tok/s`。 |
| `VLLM_HIER_V9_AR_DTYPE=fp4_moe`（4-bit MoE AR） | **由 `int6` 替代** | `C=32` 较 `int6` 仅省 `<0.5 ms/步`，但 4-bit E2M1 激活量化存在长上下文 passkey 退化风险（`32×155K` 曾掉至 `31/32`）；`int6` 8/8 门禁全绿且性能持平/更优。 |
| `LMCACHE_L1_SIZE_GB=128` | **淘汰** | `cudaHostRegister` 页表占用 `~536 MiB/GPU`，与稠密图并存易 OOM；`64 GiB` 零 OOM 最稳。 |
| 单卡降压/超频（`+225/1590`, `+150/1560`） | **淘汰** | 合成烤机全过但在真实 vLLM 混合核瞬态下有一张 128-SM 卡触发 `Xid 172/48`；默认 V/F + `270 W` 零 Xid。 |
| HierNv12 跨 QPI 零拷贝读用 `ld.global.cg` | **淘汰** | 绕过 L1 将 128B 合并 PCIe 读打碎为 32B sector（`M=144..192` 慢 `+5–6 µs`）。*（注：HostKV 非时间局部性读场景下 `HOSTKV_HOST_LD_CG=1` 实测胜出并保持开启。）* |
| `VLLM_HIER_V9_INT6_FD=1`（`v0.7.0 / v0.7.1` Track 1 全双工 PCIe INT6） | **保持 `0`** | 2 个 0-spill 核（`96/95 regs`, 4 卡 `bd=0`）。`v0.7.1` 改用 SMEM 暂存 13-lane 合并 `st_cg_16` + `spin_eq` 退避后，`M=192` 延迟大降 **1.90×**（`221.32 → 116.78 µs`），但仅在 `M=160/192` 微弱领先半双工 `1.004× / 1.013×`（`-1.51 µs`），`M=48..128` 仍为 `0.944×–0.976×`。 |
| `VLLM_DSV41_INDEXER_FUSED_BLKMAX=1`（`v0.7.0` Track 2B） | **保持 `0`** | 位级一致（`max_abs=0.0`），120K 预填小胜 `+8%`，但 120K 解码 `-4%`（`0.762 → 0.797 ms`）、256K 解码 `-17%`（`1.344 → 1.612 ms`），因内循环 `mqa_logits` 占用率下降。 |
| `VLLM_OPT_DENSE_WIDE_M192=1`（`v0.7.0` Track 3 `S=1` 稠密 MXFP8） | **保持 `0`** | 8 个 0-spill 核（`1,152/1,152` 精度全过、`worst cos=0.999998`），冷 L2 扫描 **`0/108` 胜率（`0.42×–0.98×`）**，受冗余 M 分块（`BM=32/64`）、`STG.32` 写出及 `S=1` 仅发射 `27–84` CTA 导致 122 SM 尾波饥饿拖累。 |
| `VLLM_OPT_BF16TC_W2_FUSED_SUM=bf16/fp32`（`v0.7.0` Track 4A） | **保持 `0`** | 9 个 0-spill 核（`libmxfp4_bf16tc.so` `22/22` 全 0 spill，`12/12` 精度全过），但全层（`w13 + w2 + moe_sum`）SM80 跨 CTA L2 原子写（`bf16` CAS `0.855–0.889×`、`fp32` RED `0.923–0.951×`）慢于 `STG.128` + `1.6 TB/s` `ops.moe_sum`。 |
| `VLLM_HIER_V9_INT6_COALESCED_T2=1`（`v0.8.0` Track 3 T=2 流水线） | **保持 `0`** | 2 个 0-spill 核（`96` regs, 无 bank 冲突 SMEM `s_qsave[3][640]` 共 `19,624 B`, `bd=0`），但 4 卡三方 A/B 实测 `int6_t2`（`M=160/192` 为 `101.71 / 116.73 µs`）慢于单块 `int6_coal`（`96.49 / 111.71 µs`），受多一次宿主标志往返拖累。 |
| `VLLM_DSV41_ENGRAM_V_BCAST_MODE=nccl_bcast`（`v0.8.0` Track 2） | **由 `hier_bf16` 替代** | 位级精确（`max_abs=0.0`），但 4 卡实测 `hier_bf16` 在全部 `M=48..4096` 均领先 **`1.54×–3.32×`** 且 100% CUDA Graph 安全。 |
| `VLLM_DSV41_PREFILL_AR_SPLIT_MOE=1`（`v0.8.0` 候选 A vs B） | **由 `auto + M0=2560` 替代** | 候选 B（`SPLIT_MOE=0 + PREFILL_AR_M0=2560`）冷预填 4 档全胜，`v0.8.1` `auto` 在中等块（`1024 <= M < 2816`）自动恢复拆分重叠。 |
| `VLLM_HIER_AR_H2_INT6_NO_BF16_BUF=1`（`v0.9.0` W4） | **保持 `0`** | 2 个 0-spill 核（`37/42` regs, `6.6 KiB` SMEM, 4 卡 `bd = 0`），但实测 `0.973×–0.993×` 略慢于旧 `H2_INT6`（`M=4096: 1,430.70 vs 1,413.53 µs`）；`H2_CHUNKS=6` 确认最优。 |
| `VLLM_DSV41_INDEXER_DOUBLE_BUF=1`（`v0.9.0` W5 2a） | **保持 `0`** | 位级一致（`max_abs = 0.0`），但双缓冲 `sK` 使 SM80 共享内存翻倍、CTA 占用率腰斩，解码回退 **`0.833×–0.889×`**（`L2/8/14: 0.299 → 0.345 ms`、`L20: 0.305 → 0.344 ms`、`C=1: 0.085 → 0.102 ms`）。 |
| `VLLM_DSV41_INDEXER_CAND_HOIST=1`（`v0.9.0` W5 2b-1） | **保持 `0`** | 位级一致（`max_abs = 0.0`），但 10 轮 `shuffle_sync_bfly` warp ALU 开销超过 L1 广播读（`0.274 → 0.340 ms`, **`0.808×`**）。 |
| `VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK=1`（`v0.9.0` W5 2c） | **保持 `0`** | 位级精确微基准 `1.356×`（`0.076 → 0.056 ms` = L20 每步仅省 `0.020 ms` / `0.04%`），却会在 CUDA Graph 私有池钉死 `+20 MiB` `compact_logits`。 |
| `VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS=1` 与 `ZERO_COPY_AR=1`（`v0.9.0` W6） | **保持 `0`（未入线上 `model.py`）** | GPU-0 独立微基准达 **`1.473×`**（`0.9439 → 0.6408 ms`），但 4 卡 270W 功限下实测 `32K` 冷预填反降 `-2.24%`，且 `record_stream(comm_stream)` 与分片 `torch.cat` 导致 `32×120K` 多流显存池碎片化。 |
