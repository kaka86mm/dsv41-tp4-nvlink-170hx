<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx — DeepSeek-V4.1-Flash Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、原创 <b>0-spill SM80 CUDA 算子</b> 与只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— 实测 <b>13,478 tok/s</b> 冷预填（<code>128K</code>，<code>64K–256K</code> 全线 &gt;12.8K，<code>512K</code> 达 11,833 tok/s）、<b>52–83 ms</b> 短提示 TTFT（<code>-51% ~ -72%</code>）、<b>623.5 / 547.8 / 236.6 tok/s</b> 单路解码（<code>prose 8.82 ms/步</code>）、<b>4,081 / 3,443 / 1,938 tok/s</b> <code>c=32</code> 解码、<b><code>T=1.0</code> 追平 <code>T=0</code></b>（TP 本地概率采样提速 <code>15.1×</code>，<code>4,075 tok/s / 45.52 ms</code>），以及 <b>1.06M–1.32M GPU KV + 64 GiB 内存 + 500 GiB NVMe</b> 三级缓存，全程 <code>0</code> OOM、<code>0</code> Xid、<code>48/48</code> NVLink 零误码增量。
</p>

---

## `v0.3.0` 核心升级（全栈 0-Spill SM80 算子与通信体系）

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.3.0` 在 `canoziia/vllm-sm80` 之上叠加了五条独立可开关、全量 **`0 B stack / 0 B spill`**（`ptxas -v`）的自研/融合路线：

- **Track B-v2 — 原创单累加器预缩放 SM80 BF16-TC 分组 MoE（[`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu)）**：
  - 12 个原创 0-spill SM80 核（`VLLM_OPT_BF16TC_MOE=1`, `VLLM_OPT_BF16TC_MIN_M=256`）：单 FP32 累加器（`64` 寄存器 vs 双条带 `128`）、单乘预缩放 UE8M0 反量化（`(e+126)<<7` 对 `e <= 128` 位级精确）、消除二次 reference-tail 启动、自适应 `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)`。
  - `out_cos = 0.9999866`，在 `M=48..4096` 上全面领先 Marlin 与 `hdlab BM=64` 达 **`1.14×–1.51×`**。
- **Tracks A & C — `HierNv12 v8.1` + `v9` 解码通信融合与 `RS/AG-INT8`（[`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py)）**：
  - `HierNv12 v8.1`：按 50/50 拆分精确收紧槽位（**省 `108.8 MiB/GPU` 显存、`-79.1 MiB` 宿主 SHM**）、统一 H1/H2 序列号 `_hier_seq_h12` 彻底杜绝跨核乒乓竞态、`H1_INT8_MIN=61440`（`M>=6`）、上限扩至 `40 MiB` 匹配 `4096` token 预填块。
  - `HierNv12 v9`（`VLLM_HIER_V9_MHC_FUSE=1`）：4 个 0-spill 核将 `mhc_post_collapse` + RMSNorm + `moe_sum` + `shared_add` 融合进通信 CTA（`M=192` CUDA Graph 省 `-1.39 ms/步`，`bd == 0`，`|v|=1e8` 极值零 NaN）。
  - `HierNv12-RS/AG-INT8`（6 个 0-spill 核，`bd == 0`）+ `cublasLt` 对齐收紧（`(m & 255) == 0 or m in (1344, 2752)`）。
- **Track D-v2 — 单项 BF16 `mHC` 混合（[`overlays/ampere_mhc.py`](overlays/ampere_mhc.py)）**：
  - `CoefficientsMmaBf16`（`m16n8k16`, `VLLM_OPT_MHC_BF16_FN=1`）将 `fn` 权重 HBM 流量减半（`157 → 78.6 MB/步`）、MMA 指令减半（`2× → 1×`），配合带版本号与 `weakref.finalize` 的 `_FN_BF16_CACHE`（`cos >= 0.9999996`，80 张量 HBM 池实测省 `+0.138 ms @ M=6` 至 `+0.405 ms @ M=192`，捕获缓存 0 miss）。
- **Track E（Wave-2）— `T > 0` TP 本地概率采样 + 分块 `HierNv12` AllGather（[`overlays/model_runner.py`](overlays/model_runner.py), [`overlays/cuda_communicator.py`](overlays/cuda_communicator.py)）**：
  - **路径 1（`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`）**：接入 6 个 0-spill IEEE-754 `argmax_sm80.cu` 核（Philox-4x32-10 Gumbel-Max + TP 分片 Leviathan 验证/重采样），把 `[192, 32320]` BF16 logits AllGather（TP4 **`49.64 MB`**）压缩为两个 **`16 B/行`** 扁平包（TP4 共 **`14.34 KB`**），耗时 **`3,633.0 µs → 240.0 µs`（`15.14×`）**，`C=32` 下 `T=1.0 top_p=1.0` 直接追平 `T=0`（`4,075.1 tok/s / 45.52 ms`）。对 LoRA、`yoco_prefill_only`、水印、added vocab、`top_p/top_k/min_p`、惩罚项、logprobs、语法约束均严格 fail-closed。
  - **路径 2（`VLLM_HIER_AG_CHUNKED=1`）**：位级精确行分块 `HierNv12` AllGather（`3,633.0 → 2,525.9 µs`，**`1.44×`**，`0 B` 静态显存增量，峰值临时块 `16 MiB`，支持 CUDA Graph），同步加速 `top_p < 1` 等回退采样路径。
- **共享 `INT8-g128` Marlin `lm_head` + `4096` 预填块 + 分段预填图 + 零显存 HDLAB 预填移植**：
  - 主模型与 DSpark 共享一份 INT8-g128 量化头（`cos=0.999974`, `KL=0.0030`，相对 BF16 省 `155.3 MiB/GPU`、相对 BF16+FP8 省 `313.2 MiB/GPU`），叠加零显存外部 PyTorch cuBLAS/cuBLASLt 句柄复用（`_ext` C ABI，见 [`kernels/hdlab_sm80/`](kernels/hdlab_sm80/)，源自 [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)），无 OOM 解锁 `MAX_NUM_BATCHED_TOKENS=4096`（压测后仍余 `1,167–1,219 MiB/GPU`）。
  - `FULL_AND_PIECEWISE` 分段预填图（`16,32,64,128,192`）将短提示 TTFT 从 **`170–188 ms` 压至 `52–83 ms`（`-51% ~ -72%`，`3.3×`）**，16K 热预填从 `159 ms → 62 ms`（`2.6×`）。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.3.0`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash Dual-NV12 TP=4 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，满载温度 `67–71°C`，`0 µs` 降频）。官方未改权重 `DeepSeek-V4.1-Flash-1017`（`474 GiB` MXFP4/FP8），`1M` 上下文，`DSpark k=5` 自适应验证。表 1–2 来自 [`benchmarks/results/tp4-270w-opt20pct-full-ab.jsonl`](benchmarks/results/tp4-270w-opt20pct-full-ab.jsonl)（`T=0`）；表 3 逐字来自 [`benchmarks/results/tp4-270w-track-e-t1-ab.jsonl`](benchmarks/results/tp4-270w-track-e-t1-ab.jsonl)（`T=0` vs `T=1.0`，由 [`benchmarks/bench_track_e_steady.py`](benchmarks/bench_track_e_steady.py) 实测）。

### 1. 冷预填与并发预填（`cached_tokens=0`, `tok/s`）

| 场景 | 基线（`230W` PyNCCL） | `v0.1.0`（`v6`） | `v0.2.0`（`v7`, 3072） | **`v0.3.0`（`4096` + Tracks A–D）** | 相对 `v0.2.0` / 基线 |
|---|---:|---:|---:|---:|---:|
| **64K 冷预填**（`53.7K`, `c=1`） | 7,448 | 9,803 | 10,320 | **13,120**（`4.09s`） | **+27.1%** / **+76.1%** |
| **128K 冷预填**（`107.3K`, `c=1`） | 7,819 | 10,289 | 10,684 | **13,478**（`7.96s`） | **+26.2%** / **+72.4%** |
| **256K 冷预填**（`214.7K`, `c=1`） | 7,610 | 9,570 | 10,145 | **12,867**（`16.69s`） | **+26.8%** / **+69.1%** |
| **512K 冷预填**（`429.6K`, `c=1`） | 7,221 | 8,371 | 9,258 | **11,833**（`36.31s`） | **+27.8%** / **+63.9%** |
| **并发 `16K × 4`** | — | — | — | **12,763**（`4.20s`） | 相对 HDLAB v2 `+1.76%` |
| **并发 `4K × 16`** | — | — | — | **13,044**（`4.13s`） | 相对 HDLAB v2 **`+8.90%`** |
| **并发 `1K × 64`** | — | — | — | **12,212**（`4.49s`） | 相对 HDLAB v2 **`+8.69%`** |

### 2. 解码全并发扩展（`T=0`, `full_batch_tok_s` / `step_ms = 1000 / full_batch_step_s`, `max_tokens=500`）

| 并发 `c` | `prose`（`v0.2.0` → **`v0.3.0`**） | `code`（`v0.2.0` → **`v0.3.0`**） | `counting`（`v0.2.0` → **`v0.3.0`**） | 相对基线（`230W` PyNCCL） |
|---:|---:|---:|---:|---:|
| **1** | 227.3 → **236.6**（`8.82 ms`） | 526.3 → **547.8**（`10.28 ms`） | 579.2 → **623.5**（`9.53 ms`, acc 5.88） | **`+25.0% / +25.8% / +28.4%`** *（TTFT `-51–72%`）* |
| **2** | 357.0 → **392.7**（`10.81 ms`） | 792.0 → **795.0**（`13.80 ms`） | 955.7 → **993.9**（`12.01 ms`, acc 5.88） | `+19.4% / +18.0% / +21.9%` |
| **4** | 595.8 → **623.2**（`13.05 ms`） | 1,202.6 → **1,265.1**（`17.46 ms`） | 1,562.9 → **1,656.8**（`14.45 ms`, acc 5.88） | `+24.3% / +21.8% / +27.1%` |
| **8** | 1,028.1 → **1,075.4**（`14.97 ms`） | 1,899.2 → **1,877.7** *（3 次复测 `1,949–1,986`）* | 2,472.6 → **2,510.9**（`19.09 ms`） | **`+69.5% / +23.4% / +29.9%`** |
| **16** | 1,314.8 → **1,437.8**（`19.54 ms`） | 2,654.5 → **2,787.2**（`30.79 ms`） | 3,292.3 → **3,299.3**（`28.55 ms`, acc 5.81） | **`+50.2% / +34.7% / +35.7%`** |
| **32** | 1,878.2 → **1,937.8**（`27.13 ms`） | 3,467.0 → **3,443.4**（`51.08 ms`） | 4,037.7 → **4,081.4**（`46.74 ms`, acc 5.88） | **`+46.3% / +39.1% / +44.9%`** |

### 3. `T > 0` 概率采样与 `T = 0` 齐平（`v0.3.0` Track E, `C=32`, `max_tokens=500`）

4 卡 CUDA Event 实测 `M=192, C=32`：**NCCL Ring AG `3,633.0 µs`** → **路径 2 分块 `HierNv12` AG `2,525.9 µs`（`1.44×`）** → **路径 1 TP 本地概率验证+重采样 `240.0 µs`（`15.14×`，省 `49.63 MB` AG 流量）**。

| 负载（`C=32`） | `T=0.0, top_p=1.00`（贪心） | **`T=1.0, top_p=1.00`（路径 1）** | `T=1.0, top_p=0.95`（路径 2） | 路径 1 vs 路径 2 |
|---|---:|---:|---:|---:|
| **`counting`**（`win_acc 5.83–5.84`） | `4,051.9`（`45.58 ms`, med `45.65`） | **`4,075.1`（`45.52 ms`, med `45.66`）** | `3,816.5`（`48.57 ms`, med `48.66`） | **`-3.05 ms` / `+6.78%`（追平 `T=0`）** |
| **`code`**（`win_acc 3.93–4.13`） | `2,461.9`（`53.79 ms`, med `55.05`） | **`2,208.3`（`56.80 ms`, med `58.15`）** | `2,139.2`（`59.01 ms`, med `60.35`） | **`-2.21 ms` / `+3.23%`** |
| **`prose`**（`win_acc 2.17–2.37`） | `1,860.0`（`40.52 ms`, med `38.86`） | **`1,736.0`（`39.85 ms`, med `38.73`）** | `1,690.0`（`41.50 ms`, med `40.54`） | **`-1.65 ms` / `+2.72%`** |

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 28 个上线 SM80 CUDA 核（Track A 6 + Track B-v2 12 + Track C 4 + Track E 6 接入 / `argmax_sm80.cu` 全部 10 入口核）均经 `ptxas -v` 验证 **`0 bytes stack frame / 0 bytes spill`**。
- **单元测试与 4 卡回归**：`verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4 卡全过**（CPU Gloo 规约 `0` 失败，`HierNv12 error flags = [0,0,0,0]`，Suite 2d 实证全 4 卡 `best_v_res = -inf` 空残差回退与阳性对照、Suite 2e 排除槽 0 + `NaN` 毒槽 + 混合温度、20/20 CUDA Graph 位级一致）；`verify_hier_rs_ag.py` 与 `verify_hier_v9.py` **`bd == 0` 全过**；`test_track_d_v2.py` 80 张量 HBM 池（`cos >= 0.9999996`，0 次捕获 miss）**全过**。
- **线上生产门禁**：**`7/7` 质量与 TTFT 门禁全过**（120K 大海捞针冷/热+25/热+300、数学、Tool-Call、严格 JSON、`T=1.0` `<think>`）、**32 路混合批次 `32/32` 全过**、**6 项回退路径全过**（`top_p`/`top_k`/`min_p`/`presence_penalty`/`logprobs`/`json_object`）、**`48/48` NVLink 误差增量 `0`**、压测后空闲显存 **`1,167–1,219 MiB/GPU`**、**`0` OOM / `0` Xid**。

---

## 快速开始

### 环境准备
- 4× NVIDIA CMP 170HX 80GB（或 SM80 80GB GPU），Dual-NV12 拓扑（无刷 VBIOS 解锁补丁见 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)），宿主机内存 `>= 256 GiB`，`/dev/shm >= 128 GiB`。
- Docker + NVIDIA Container Toolkit，及 `canoziia/vllm-sm80` 基础镜像：
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- 官方未改 `DeepSeek-V4.1-Flash` 权重（`474 GiB` MXFP4/FP8）。

### 从源码构建算子并启动

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 1. 校验 12 个只读 Python overlay 的 SHA256
(cd overlays && sha256sum -c SHA256SUMS)

# 2. 从源码编译两个 0-spill SM80 动态库（默认调用 $VLLM_IMAGE 容器编译并做严格 ptxas 检查）
bash kernels/build.sh

# 3. 配置模型路径与 API Key
cp ops/env.example .env
$EDITOR .env

# 4. 一键启动 LMCache（64 GiB L1 + 500 GiB L2）+ vLLM TP4 全栈
bash ops/start-tp4.sh

# 5. 等待约 9 分钟完成权重加载与 CUDA Graph 捕获后验证
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_needle_multimodal.py

# 可选：本地零 GPU 运行 Track E 119 项 CPU 自检
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.3.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.3.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG
├── kernels/
│   ├── build.sh                           # 一键 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── mxfp4_bf16tc_sm80.cu               # 原创 Track B-v2 0-spill BF16-TC MoE（12 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 12 个只读 Python overlay 校验和
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 融合解码 + RS/AG-INT8
│   ├── cuda_communicator.py               # TP4 CudaCommunicator + Track E 路径 2 分块 BF16 AG
│   ├── model_runner.py                    # Track E 路径 1 T>0 TP 本地概率采样
│   ├── model.py                           # 预填重叠 AR + Track A/C + 共享 INT8-g128 lm_head
│   ├── ampere_mhc.py                      # Track D-v2 CoefficientsMmaBf16 + 带版本 _FN_BF16_CACHE
│   ├── mhc.py                             # Track C v9 + 零显存 HDLAB 预填 mHC
│   ├── marlin_moe.py                      # Track B-v2 BF16-TC MoE（MIN_M=256）+ HDLAB 回退
│   ├── marlin_utils_fp8.py                # Track A cublasLt 对齐 + 零显存 _ext GEMM
│   ├── dsv41_dense_mxfp8.py               # Track D-v2 备选稠密选择器（默认关闭）
│   ├── attention.py / dspark.py / dspark_fp8_head.py  # 预填 cublasLt + 共享 INT8-g128 头部
├── ops/
│   ├── env.example                        # 脱敏的 v0.3.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（12 overlays + 2 编译产物 + /dev/shm 清理）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # Track A / C / D-v2 / E 的 CPU 与 4 卡校验套件
├── benchmarks/
│   ├── verify_needle_multimodal.py        # 文本 + 大海捞针 + 多模态线上校验
│   ├── bench_track_e_steady.py            # 半开区间 (t0, t1] + 链式聚类 T=0/T=1.0 稳态基准脚本
│   └── results/                           # summary.json 及提交的 opt20pct / Track E JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解
```

---

## 负向实验与 270 W 物理天花板

完整逐算子 CUDA Event 账本、消融记录与排坑指南见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **INT8 `mma.m16n8k32` E2M1×INT8 MoE（`Track B v1`）**：已证伪 —— GA100 上每 32 通道一次的 `I2F.F32.S32` 缩放落在 XU 管线（`~32–48 cyc/warp`），慢于 BF16 `mma.m16n8k16` 直接 FP32 累加（`32 cyc/warp`），由此催生出胜出的原创 **Track B-v2** BF16-TC 核。
- **Wave-2 实测淘汰项**：中批次解码 `BM=16/32` MoE（`canoziia` `dsv4_mxfp4_decode` 在 `M=48..192` 领先 `+0.64–5.98 ms/40L`）、`router_align_sm80`（`_fgta`/非融合在 `M=6/12/192` 更优）、分组 `wo_a`（解码 `r2.woa_marlin_ksplit` 胜出，预填 `torch.einsum` 同时击败 `lt_total` 与 `lt_pretransposed`）。
- **稠密投影备选开关（`VLLM_OPT_DENSE_HDLAB_SEL=0`）**：线上 `VLLM_DSV41_OPT_PROFILE=auto` 已自动开启无锁 `ksplit_nobar`，`M <= 64` 持平/优于 `hdlab` 且零额外工作区（省 `34 MiB/GPU`）。
- **为何 ~13.5K 预填与 ~4.1K `C=32` 解码逼近物理上限**：在 Broadwell-EP PCIe Gen3 + `270 W` 功限下，预填受限于 TDP + 122 SM 算力/HBM，而 `C=32` 解码受限于 384 专家 MXFP4 的 HBM2e 带宽（~31–38 ms/步）+ 80 次跨岛 PCIe Gen3 INT8 AllReduce（~10 ms/步硬地板）。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
