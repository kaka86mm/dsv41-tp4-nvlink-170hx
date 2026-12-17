<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx — DeepSeek-V4.1-Flash-1214 双 NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>43/43 全零溢出 SM80 CUDA 算子</b>与 20 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— 实测 <b>14,525 / 14,096 / 13,167 tok/s</b> 冷预填（<code>32K/64K/128K</code>）、Dual-NV12 NUMA 镜像 HostKV 卸载提供 <b>3.46M–7.64M 活跃 KV</b>、短上下文 <code>C=32</code> 在 <b><code>T=1.0, top_p=0.95</code></b> 下实测 <b>4,212 / 2,417 / 1,802 tok/s</b>（认证 TP 本地异步 <code>top_p/top_k</code> 追平 <code>T=0</code>），并在满 <b>32 × 120K</b>（<code>3.81M</code> 独立上下文）下实现 <b>3,454 / 1,920 / 1,591 tok/s</b> 纯并发解码，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.4.0` 核心升级（`DeepSeek-V4.1-Flash-1214` + 真 32×120K 并发 + 认证异步 `top_p/top_k`）

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。在 `v0.3.0` 全零溢出 SM80 算子与集合通信底座之上，`v0.4.0` 彻底攻克了**满 32 路长上下文容量瓶颈**与**生产态 `top_p < 1` 采样税**：

- **Dual-NV12 Host-RAM 稀疏 KV 卸载（`3.46M–7.64M` 活跃 KV，[`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py)）**：
  - **8 个 0-spill SM80 核**（`0 B stack / 0 B spill`）：CUDA IPC 句柄管理、支持全 CUDA Graph 的岛内 1/2 拆分解码 gather（`sm80_hisparse_gather_nv12_split`）、预填 1/2 拆分 gather（`sm80_prefill_gather_nv12_split`）、$O(N)$ 零排序 GPU 去重（`sm80_prefill_dedup_remap`）与 NV12 拆分去重（`sm80_prefill_dedup_nv12_split`）。
  - **双岛 NUMA 本地镜像**（每岛 `5.28 GiB`，`mbind=True` 绑定至 NUMA 0 / NUMA 1），彻底消除跨 QPI 读宿主 KV；加固 `nv12_split` dedup 回退路径，失败时严格回退本卡 `hisparse_gather_compact`，杜绝跨岛 `atomicCAS` 独立置换表混叠（`55/55` CPU overlay 自检 + `12/12` ABI 自检全过）。
  - 活跃 KV 从 `1.06M–1.32M` 跃升至 **`3,459,085–7,643,462` tokens（1M 上下文的 `3.30×–7.29×`）**，冷预填反超上游 HostKV **`+12.0% ~ +19.4%`**（32K–256K 实测 `14,525 / 14,096 / 13,167 / 11,502 tok/s`，32×119K = `3.81M` 独立前缀并发预热 `13,575 tok/s`、`0` 抢占）。
- **认证精确 TP 本地 `top_p` / `top_k` 异步采样（[`kernels/tp_local_topp_sm80.cu`](kernels/tp_local_topp_sm80.cu), [`overlays/model_runner.py`](overlays/model_runner.py)）**：
  - **5 个 0-spill IEEE-754 SM80 核**（禁用 `--use_fast_math`，1-ULP `nextafterf` 证书安全边界）：单卡将 `[M, 32320]` 分片压缩为 `528 B/行` 的本地 top-64 + log-sum-exp + fail-closed `cut_val` 证书，再执行全局归并 + Philox 采样 / DSpark 验证与残差重采样（`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`）。
  - 彻底抹平 `T=1.0, top_p=0.95` 生产采样税：`C=32` 下 `counting` 达 **`4,211.9 tok/s（43.89 ms）`**（较 `v0.3.0` `top_p=0.95` 提速 **`+10.4%`**，直接追平/小幅快于 `T=0.0` `4,167.4 / 44.42 ms`），`prose` 达 **`1,802.4 tok/s（40.78 ms）`**（较 `v0.3.0` `top_p=0.95` 提速 **`+6.7%`**）。本地 `32/32` 自检全过。
- **`HierNv12 v9` 紧致 `INT6` 融合解码通信（`VLLM_HIER_V9_AR_DTYPE=int6`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py)）**：
  - 在 0-spill `hier_v9_h1_int6_post_collapse<false/true>` CTA 内完成 6-bit 打包与解包（`96` regs, `0 B spill`，相对 INT8 跨岛流量再降 `25%`），规避 4-bit MoE 激活量化精度风险，8/8 质量门全绿且 `C=32` 短/长上下文性能全面持平或反超 `fp4_moe`。
- **动态 YOCO Skip-Tail、原地 Engram 与 DSpark 混合裁剪（[`overlays/model_state.py`](overlays/model_state.py), [`overlays/engram.py`](overlays/engram.py), [`overlays/dflash_speculator.py`](overlays/dflash_speculator.py)）**：
  - `VLLM_DSV41_YOCO_DYNAMIC_SKIP=1` 动态跳过长预填前段冗余的解码层 SWA 重放（`min_remaining=448`, `window=128`，带优先级与多模态保护），并修复了 partial-trim（`kept_lens < window`）与 `PIECEWISE + graph_uses_replay_batch` 提前清零缺陷（实机 `model_state.py` 6/6 单测全过）。
  - `VLLM_DSV41_ENGRAM_INPLACE=1` 对 `M >= 256` 非捕获路径执行 `_post_wkv` 原地写回，峰值预填显存净省 **`160.0 MiB/GPU`**；配合 `VLLM_KV_CACHE_MEMORY=1600000000` 与 `LMCACHE_L2_MAX_GB=120` LRU 封顶，开机空闲显存 **`1,141–1,189 MiB/GPU`**，3.81M 高压后仍有 **`319–365 MiB/GPU`** 安全余量。
- **完整保留 `v0.3.0` 全零溢出底座**：原创 12 核 SM80 BF16-TC MoE（`kernels/mxfp4_bf16tc_sm80.cu`, `MIN_M=193`）、Track A `HierNv12-RS/AG-INT8`、Track D-v2 单项 BF16 `mHC`、Track E `T > 0` 概率采样 + 分块 AG、共享 `INT8-g128` Marlin `lm_head`、分段预填/重放图及零显存 HDLAB `_ext` cuBLAS/cuBLASLt 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.4.0 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.4.0` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.4.0 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，压测后温度 `58–62°C`，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV），`ar_dtype=int6`，全程 `running=0->0` 零干扰实测。以下数据逐字来自 [`benchmarks/results/tp4-270w-1214-auditfix-prefill-exact.json`](benchmarks/results/tp4-270w-1214-auditfix-prefill-exact.json)、[`benchmarks/results/tp4-270w-1214-auditfix-ab.jsonl`](benchmarks/results/tp4-270w-1214-auditfix-ab.jsonl) 与 [`benchmarks/results/tp4-270w-1214-auditfix-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-auditfix-longctx-120k.jsonl)。

### 1. 冷预填（`cached_tokens=0`, `running=0->0`, `HostKV=1`）

| 场景 | Prompt Tokens | TTFT (s) | **`v0.4.0`（`1214` + NV12 HostKV + YOCO Skip）** | 相对上游 HostKV |
|---|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,485 | 3.063 | **14,525.1 tok/s** | **+19.4%**（`12,166`） |
| **64K 冷预填**（`c=1`） | 86,433 | 6.132 | **14,096.0 tok/s** | **+17.7%**（`11,976`） |
| **128K 冷预填**（`c=1`） | 172,793 | 13.123 | **13,167.4 tok/s** | **+16.2%**（`11,327`） |
| **256K 冷预填**（`c=1`） | 333,075 | 28.957 | **11,502.4 tok/s** | **+12.0%**（`10,267`） |
| **32 × 119K 并发预热**（`wave=4`） | 3,807,148 | 280.5 | **13,575.0 tok/s** | `0` 抢占 |

### 2. 短上下文解码（`v0.4.0`, `T=0.0` vs 生产态 `T=1.0, top_p=0.95`, `max_tokens=500`）

| 负载 | 并发 `C` | `T=0.0, top_p=1.00`（tok/s / step） | **`T=1.0, top_p=0.95`（tok/s / step）** | `est_acc`（`T=1.0, p=0.95`） |
|---|---:|---:|---:|---:|
| **`counting`** | 1 | `587.7`（`10.00 ms`） | **`572.4`（`10.27 ms`）** | 5.88 |
| **`counting`** | 8 | `2,513.6`（`18.53 ms`） | **`2,529.5`（`18.42 ms`）** | 5.88 |
| **`counting`** | **32** | `4,167.4`（`44.42 ms`） | **`4,211.9`（`43.89 ms`）** | 5.81 |
| **`code`** | 1 | `439.1`（`10.44 ms`） | **`408.8`（`10.54 ms`）** | 4.31 |
| **`code`** | 8 | `1,568.7`（`22.85 ms`） | **`1,330.4`（`24.08 ms`）** | 4.02 |
| **`code`** | **32** | `2,921.2`（`49.16 ms`） | **`2,417.2`（`55.09 ms`）** | 4.16 |
| **`prose`** | 1 | `273.3`（`9.94 ms`） | **`250.8`（`10.17 ms`）** | 2.55 |
| **`prose`** | 8 | `954.5`（`21.92 ms`） | **`921.1`（`21.62 ms`）** | 2.49 |
| **`prose`** | **32** | `1,899.3`（`40.82 ms`） | **`1,802.4`（`40.78 ms`）** | 2.30 |

*（认证 TP 本地异步 `top_p/top_k` 让 `T=1.0, top_p=0.95` 步耗时完全追平 `T=0.0`：`counting 43.89 vs 44.42 ms`、`prose 40.78 vs 40.82 ms`。）*

### 3. 120K 满槽纯并发解码（`32 × 119K = 3.81M` 独立前缀，`99.8%` 命中，`0` 抢占）

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | `est_acc` |
|---|---:|---|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **503.2** | 503.2 | `11.69 / 11.64` | 5.88 |
| **`code`** | 1 | `T=1.0, p=0.95` | **300.2** | 300.2 | `11.48 / 11.52` | 3.45 |
| **`prose`** | 1 | `T=1.0, p=0.95` | **233.1** | 233.1 | `11.46 / 11.51` | 2.67 |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,077.8** | 259.7 | `22.37 / 22.35` | 5.88 |
| **`code`** | 8 | `T=1.0, p=0.95` | **976.8** | 122.1 | `23.90 / 23.62` | 2.93 |
| **`prose`** | 8 | `T=1.0, p=0.95` | **819.7** | 102.5 | `23.88 / 23.76` | 2.44 |
| **`counting`** | **32** | `T=0.0, p=1.00` | **3,452.1** | 107.9 | `53.44 / 53.51` | 5.88 |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,454.2** | **107.9** | **`53.78 / 53.75`** | 5.92 |
| **`code`** | **32** | `T=0.0, p=1.00` | **2,024.4** | 63.3 | `50.92 / 42.85` | 3.24 |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **1,919.7** | **60.0** | **`50.64 / 42.35`** | 3.05 |
| **`prose`** | **32** | `T=0.0, p=1.00` | **1,668.3** | 52.1 | `46.53 / 41.23` | 2.43 |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,591.2** | **49.7** | **`43.27 / 41.90`** | 2.16 |

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **43/43** 个上线 SM80 CUDA 核（Track A 6 + Track B-v2 12 + Track C 6 [`int8/int6/fp4`] + Track E prob 6 + Track E top_p 5 + HostKV 8）均经 `ptxas -v` 验证 **`0 bytes stack frame / 0 bytes spill`**。
- **自动化验证套件**：`verify_host_kv_overlay.py` **`55/55`**、`verify_hostkv_sm80.py` **`12/12`**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4 卡**、`test_yoco_skip_tail.py` **`6/6`**、`stress_32way_longctx.py` **`4/4`** 全绿。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle `13,576 tok/s`、147K 热复用 `0.72 s / 99.6%`、Seeded `T=1.0` 确定性一致）。
- **硬件健康**：启动后空闲显存 **`1,141–1,189 MiB/GPU`**（经历 256K + 32×120K 全量高压后仍有 **`319–365 MiB/GPU`**），**`0` OOM / `0` Xid / `0` 抢占**，**`48/48` NVLink 保持 Active**（3.81M 压测期间 GPU 0↔1 Link 10 出现 1 次硬件瞬态 Recovery，零业务报错）。

---

## 快速开始

### 环境准备
- 4× NVIDIA CMP 170HX 80GB（或 SM80 80GB GPU），Dual-NV12 拓扑（无刷 VBIOS 解锁补丁见 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)），宿主机内存 `>= 256 GiB`，`/dev/shm >= 128 GiB`。
- Docker + NVIDIA Container Toolkit，及 `canoziia/vllm-sm80` 基础镜像：
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- 官方未改 `DeepSeek-V4.1-Flash-1214` 权重（`MXFP4/FP8`）。

### 从源码构建算子并启动

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 1. 校验 20 个只读 Python overlay 的 SHA256
(cd overlays && sha256sum -c SHA256SUMS)

# 2. 从源码编译全部 4 个 0-spill SM80 动态库（默认调用 $VLLM_IMAGE 容器编译并做严格 ptxas 门禁）
bash kernels/build.sh

# 3. 配置模型路径与 API Key
cp ops/env.example .env
$EDITOR .env

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.4.0 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 CPU 自检
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.4.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.4.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # v0.4.0 Dual-NV12 HostKV gather/dedup/IPC（8 个 0-spill 核）
│   ├── tp_local_topp_sm80.cu              # v0.4.0 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 原创 Track B-v2 0-spill BF16-TC MoE（12 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 20 个只读 Python overlay 校验和
│   ├── host_kv_offload.py                 # v0.4.0 NUMA 双镜像 + NV12 拆分 + 置换安全回退
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9（int8/int6/fp4）+ RS/AG-INT8
│   ├── model_runner.py                    # 认证 TP 本地异步 top_p/top_k + prob_sample + greedy
│   ├── model_state.py                     # 动态 YOCO skip-tail（已修复 partial-trim 与 PIECEWISE 竞态）
│   ├── engram.py                          # 原地 _post_wkv（-160 MiB/GPU）+ NUMA 亲和绑定
│   ├── dflash_speculator.py / ampere_indexer.py / row_shard.py / cudagraph_utils.py / lmcache_mq.py
│   └── cuda_communicator.py / model.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / dsv41_dense_mxfp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.4.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（20 overlays + 4 编译库 + 120 GiB L2 上限）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # HostKV、top_p、YOCO skip-tail、v9 quant 及 Track A/C/D/E 校验套件
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码基准
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准
│   └── results/                           # summary.json 及提交的 v0.3.0 / v0.4.0 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.4.0` 逆转了 `v0.3.0` 被淘汰的 `HostKV Offload`**：上游单副本宿主池导致跨路 GPU 走 QPI 远程读内存，引起 `-22% ~ -24%` 冷预填回退。引入**双岛 NUMA 本地镜像（`mbind=True`）+ NV12 1/2 拆分 gather + $O(N)$ GPU 去重**后，HostKV 不仅反超上游 **`+12.0% ~ +19.4%`**（32K 达 `14,525 tok/s`），更将活跃 KV 容量扩大 3 倍至 **`3.46M–7.64M` tokens**。
- **为何选用 `VLLM_HIER_V9_AR_DTYPE=int6` 而非 `fp4_moe`**：4-bit E2M1 量化 MoE 输出在 `C=32` 下仅节省 `<0.5 ms/步`，但长上下文 passkey 存在退化风险（`32×155K` 曾落至 `31/32`）。6-bit 紧致 `INT6` 保持 8/8 质量门全绿且短/长上下文实测吞吐持平或反超 `fp4_moe`。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（`13.2–14.5K tok/s`），`C=32` 解码受限于 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛 INT6/INT8 AllReduce（`~41–55 ms/步`）。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
