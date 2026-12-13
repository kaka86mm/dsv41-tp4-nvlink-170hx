<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx — DeepSeek-V4.1-Flash Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  Production <b>Dual-NV12 TP=4</b> deployment stack, original <b>0-spill SM80 CUDA kernels</b>, and read-only overlay suite for official unmodified <b>DeepSeek-V4.1-Flash</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — delivering <b>13,478 tok/s</b> cold prefill (<code>128K</code>, <code>64K–256K</code> all &gt;12.8K, <code>512K</code> 11,833 tok/s), <b>52–83 ms</b> short TTFT (<code>-51% to -72%</code>), <b>623.5 / 547.8 / 236.6 tok/s</b> <code>c=1</code> decode (<code>8.82 ms/step</code> prose), <b>4,081 / 3,443 / 1,938 tok/s</b> <code>c=32</code> decode, <b><code>T=1.0</code> parity with <code>T=0</code></b> (<code>4,075 tok/s / 45.52 ms</code> via 15.1× faster TP-local probabilistic sampling), and <b>1.06M–1.32M GPU KV + 64 GiB RAM + 500 GiB NVMe</b> with <code>0</code> OOM, <code>0</code> Xid, and <code>48/48</code> NVLink zero error delta.
</p>

---

## What's New in `v0.3.0` (Full Zero-Spill SM80 Stack)

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.3.0` layers five verified, independently toggleable, **0-byte-spill** (`ptxas -v`) kernel & collective tracks on top of `canoziia/vllm-sm80`:

- **Track B-v2 — Original Single-Accumulator Prescaled SM80 BF16-TC MoE ([`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu))**:
  - Original 12-kernel SM80 grouped MXFP4 MoE (`VLLM_OPT_BF16TC_MOE=1`, `VLLM_OPT_BF16TC_MIN_M=256`): single FP32 accumulator (`64` regs vs dual-stripe `128`), single-multiply prescaled UE8M0 (`(e+126)<<7` exact for `e <= 128`), zero reference-tail launch, adaptive `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)`.
  - Verified **`0 B stack / 0 B spill`** across all 12 kernels, `out_cos = 0.9999866`, beating both Marlin and `hdlab BM=64` by **`1.14×–1.51×`** across `M=48..4096`.
- **Tracks A & C — `HierNv12 v8.1` + `v9` Fused Decode Collectives & `RS/AG-INT8` ([`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py))**:
  - `HierNv12 v8.1`: split-exact slot sizing (`-108.8 MiB/GPU` VRAM, `-79.1 MiB` host SHM), unified `_hier_seq_h12` sequence counter across all H1/H2 paths, `H1_INT8_MIN=61440` (`M>=6`), and `40 MiB` max AllReduce (`4096`-token chunks).
  - `HierNv12 v9` (`VLLM_HIER_V9_MHC_FUSE=1`): 4 zero-spill kernels fusing `mhc_post_collapse` + RMSNorm + `moe_sum` + `shared_add` into the collective CTA (`-1.39 ms/step` at `M=192` in CUDA Graph, `bd == 0`, `|v|=1e8` finite/zero-NaN).
  - `HierNv12-RS/AG-INT8` (6 zero-spill kernels, `bd == 0`) + tightened `cublasLt` alignment (`(m & 255) == 0 or m in (1344, 2752)`).
- **Track D-v2 — Single-Term BF16 `mHC` Mixing ([`overlays/ampere_mhc.py`](overlays/ampere_mhc.py))**:
  - `CoefficientsMmaBf16` (`m16n8k16`, `VLLM_OPT_MHC_BF16_FN=1`) halves `fn` HBM weight bandwidth (`157 → 78.6 MB/step`) and MMA count (`2× → 1×`) with a versioned `weakref.finalize` cache (`cos >= 0.9999996`, `+0.138 ms @ M=6` to `+0.405 ms @ M=192` on an 80-tensor HBM pool, `0` capture misses).
- **Track E (Wave-2) — `T > 0` TP-Local Probabilistic Sampling & Chunked `HierNv12` AG ([`overlays/model_runner.py`](overlays/model_runner.py), [`overlays/cuda_communicator.py`](overlays/cuda_communicator.py))**:
  - **Path 1 (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`)**: compresses the `[192, 32320]` BF16 logits AllGather (**`49.64 MB`** across TP4) into two **`16 B/row`** packets (**`14.34 KB`** TP4) using 6 zero-spill IEEE-754 `argmax_sm80.cu` kernels (Philox-4x32-10 Gumbel-Max + TP-sharded Leviathan verify/resample) — **`3,633.0 µs → 240.0 µs` (`15.14×`)**, eliminating the `T=1.0` sampling tax so `T=1.0 top_p=1.0` matches `T=0.0` at `C=32` (`4,075.1 tok/s / 45.52 ms`). Strictly fail-closed on LoRA, `yoco_prefill_only`, watermarks, added vocab, `top_p/top_k/min_p`, penalties, logprobs, and grammar.
  - **Path 2 (`VLLM_HIER_AG_CHUNKED=1`)**: bit-exact row-chunked `HierNv12` AllGather (`3,633.0 → 2,525.9 µs`, **`1.44×`**, `0 B` extra static VRAM, `16 MiB` transient cap, CUDA-Graph safe) accelerating `top_p < 1` and fallback sampling paths.
- **Shared `INT8-g128` Marlin `lm_head` + `4096` Prefill Chunks + Piecewise Prefill CUDA Graphs + Zero-VRAM HDLAB Prefill Port**:
  - One shared INT8-g128 Marlin head (`cos=0.999974`, `KL=0.0030`, `-155.3 MiB/GPU` vs BF16, `-313.2 MiB/GPU` vs BF16+FP8) plus zero-VRAM external cuBLAS/cuBLASLt handle reuse (`_ext` C ABI in [`kernels/hdlab_sm80/`](kernels/hdlab_sm80/), derived from [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)) unlocks `MAX_NUM_BATCHED_TOKENS=4096` with `>1.16 GiB/GPU` free VRAM headroom and `0` OOMs.
  - `FULL_AND_PIECEWISE` prefill CUDA graphs (`16,32,64,128,192`) collapse short TTFT from **`170–188 ms → 52–83 ms` (`-51% to -72%`, `3.3×`)** and 16K warm prefill from `159 ms → 62 ms` (`2.6×`).

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.3.0`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, peak stress temp `67–71°C`, `0 µs` thermal throttling). Official unmodified `DeepSeek-V4.1-Flash-1017` (`474 GiB` MXFP4/FP8), `1M` context, `DSpark k=5` adaptive verification. Tables 1–2 come from [`benchmarks/results/tp4-270w-opt20pct-full-ab.jsonl`](benchmarks/results/tp4-270w-opt20pct-full-ab.jsonl) (`T=0`); Table 3 comes verbatim from [`benchmarks/results/tp4-270w-track-e-t1-ab.jsonl`](benchmarks/results/tp4-270w-track-e-t1-ab.jsonl) (`T=0` vs `T=1.0`, measured with [`benchmarks/bench_track_e_steady.py`](benchmarks/bench_track_e_steady.py)).

### 1. Cold & Concurrent Prefill (`cached_tokens=0`, `tok/s`)

| Workload | Baseline (`230W` PyNCCL) | `v0.1.0` (`v6`) | `v0.2.0` (`v7`, 3072) | **`v0.3.0` (`4096` + Tracks A–D)** | Gain vs `v0.2.0` / Baseline |
|---|---:|---:|---:|---:|---:|
| **64K Cold** (`53.7K`, `c=1`) | 7,448 | 9,803 | 10,320 | **13,120** (`4.09s`) | **+27.1%** / **+76.1%** |
| **128K Cold** (`107.3K`, `c=1`) | 7,819 | 10,289 | 10,684 | **13,478** (`7.96s`) | **+26.2%** / **+72.4%** |
| **256K Cold** (`214.7K`, `c=1`) | 7,610 | 9,570 | 10,145 | **12,867** (`16.69s`) | **+26.8%** / **+69.1%** |
| **512K Cold** (`429.6K`, `c=1`) | 7,221 | 8,371 | 9,258 | **11,833** (`36.31s`) | **+27.8%** / **+63.9%** |
| **Concurrent `16K × 4`** | — | — | — | **12,763** (`4.20s`) | `+1.76%` vs HDLAB v2 |
| **Concurrent `4K × 16`** | — | — | — | **13,044** (`4.13s`) | **`+8.90%`** vs HDLAB v2 |
| **Concurrent `1K × 64`** | — | — | — | **12,212** (`4.49s`) | **`+8.69%`** vs HDLAB v2 |

### 2. Decode Scaling (`T=0`, `full_batch_tok_s` / `step_ms = 1000 / full_batch_step_s`, `max_tokens=500`)

| Concurrency `c` | `prose` (`v0.2.0` → **`v0.3.0`**) | `code` (`v0.2.0` → **`v0.3.0`**) | `counting` (`v0.2.0` → **`v0.3.0`**) | Gain vs Baseline (`230W` PyNCCL) |
|---:|---:|---:|---:|---:|
| **1** | 227.3 → **236.6** (`8.82 ms`) | 526.3 → **547.8** (`10.28 ms`) | 579.2 → **623.5** (`9.53 ms`, acc 5.88) | **`+25.0% / +25.8% / +28.4%`** *(TTFT `-51–72%`)* |
| **2** | 357.0 → **392.7** (`10.81 ms`) | 792.0 → **795.0** (`13.80 ms`) | 955.7 → **993.9** (`12.01 ms`, acc 5.88) | `+19.4% / +18.0% / +21.9%` |
| **4** | 595.8 → **623.2** (`13.05 ms`) | 1,202.6 → **1,265.1** (`17.46 ms`) | 1,562.9 → **1,656.8** (`14.45 ms`, acc 5.88) | `+24.3% / +21.8% / +27.1%` |
| **8** | 1,028.1 → **1,075.4** (`14.97 ms`) | 1,899.2 → **1,877.7** *(3-run `1,949–1,986`)* | 2,472.6 → **2,510.9** (`19.09 ms`) | **`+69.5% / +23.4% / +29.9%`** |
| **16** | 1,314.8 → **1,437.8** (`19.54 ms`) | 2,654.5 → **2,787.2** (`30.79 ms`) | 3,292.3 → **3,299.3** (`28.55 ms`, acc 5.81) | **`+50.2% / +34.7% / +35.7%`** |
| **32** | 1,878.2 → **1,937.8** (`27.13 ms`) | 3,467.0 → **3,443.4** (`51.08 ms`) | 4,037.7 → **4,081.4** (`46.74 ms`, acc 5.88) | **`+46.3% / +39.1% / +44.9%`** |

### 3. `T > 0` Probabilistic Sampling Parity (`v0.3.0` Track E, `C=32`, `max_tokens=500`)

4-GPU CUDA-event AllGather+Sampling latency at `M=192, C=32`: **NCCL Ring AG `3,633.0 µs`** → **Path 2 Chunked `HierNv12` AG `2,525.9 µs` (`1.44×`)** → **Path 1 TP-Local Prob Verify+Resample `240.0 µs` (`15.14×`, `-49.63 MB` AG saved)**.

| Workload (`C=32`) | `T=0.0, top_p=1.00` (Greedy) | **`T=1.0, top_p=1.00` (Path 1)** | `T=1.0, top_p=0.95` (Path 2) | Path 1 vs Path 2 |
|---|---:|---:|---:|---:|
| **`counting`** (`win_acc 5.83–5.84`) | `4,051.9` (`45.58 ms`, med `45.65`) | **`4,075.1` (`45.52 ms`, med `45.66`)** | `3,816.5` (`48.57 ms`, med `48.66`) | **`-3.05 ms` / `+6.78%` (`T=0` parity)** |
| **`code`** (`win_acc 3.93–4.13`) | `2,461.9` (`53.79 ms`, med `55.05`) | **`2,208.3` (`56.80 ms`, med `58.15`)** | `2,139.2` (`59.01 ms`, med `60.35`) | **`-2.21 ms` / `+3.23%`** |
| **`prose`** (`win_acc 2.17–2.37`) | `1,860.0` (`40.52 ms`, med `38.86`) | **`1,736.0` (`39.85 ms`, med `38.73`)** | `1,690.0` (`41.50 ms`, med `40.54`) | **`-1.65 ms` / `+2.72%`** |

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All 28 deployed SM80 CUDA kernels (`Track A` 6 + `Track B-v2` 12 + `Track C` 4 + `Track E` 6 wired / 10 entry in `argmax_sm80.cu`) verified **`0 bytes stack frame / 0 bytes spill`** via `ptxas -v`.
- **Unit & 4-GPU Suites**: `verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4-GPU PASS** (`HierNv12 error flags = [0,0,0,0]`, true empty-residual Suite 2d `best_v_res = -inf` on rank 0 & rank 3 + positive control, slot-0-free `NaN`-poisoned Suite 2e, 20/20 CUDA-Graph replays bit-exact); `verify_hier_rs_ag.py` & `verify_hier_v9.py` **`bd == 0` PASS**; `test_track_d_v2.py` 80-tensor HBM pool (`cos >= 0.9999996`, `0` capture misses) **PASS**.
- **Live Production Gates**: **`7/7` Quality & TTFT Gates PASS** (120K Needle cold/warm+25/warm+300, Math, Tool-Call, JSON, `<think>` @ `T=1.0`), **32-way mixed `T=0 + T=1.0` `32/32` PASS**, **6/6 fallback modes PASS** (`top_p`, `top_k`, `min_p`, `presence_penalty`, `logprobs`, `json_object`), **`48/48` NVLink `0` error delta**, **`1,167–1,427 MiB/GPU` free VRAM**, **`0` OOM / `0` Xid**.

---

## Quick Start

### Prerequisites
- 4× NVIDIA CMP 170HX 80GB (or SM80 80GB GPUs) in Dual-NV12 topology (see [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) for the flashless NVLink unlock patch) with `>= 256 GiB` host RAM and `>= 128 GiB` `/dev/shm`.
- Docker + NVIDIA Container Toolkit and base images from `canoziia/vllm-sm80`:
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- Official unmodified `DeepSeek-V4.1-Flash` weights (`474 GiB` MXFP4/FP8).

### Build Kernels & Launch

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 1. Verify read-only Python overlay checksums
(cd overlays && sha256sum -c SHA256SUMS)

# 2. Build both zero-spill SM80 shared libraries from source (uses $VLLM_IMAGE via Docker)
bash kernels/build.sh

# 3. Configure paths & API key
cp ops/env.example .env
$EDITOR .env

# 4. Start LMCache (64 GiB L1 + 500 GiB L2) + vLLM TP4 with v0.3.0 full stack
bash ops/start-tp4.sh

# 5. Wait ~9 min for weight load + CUDA graph capture, then verify
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_needle_multimodal.py

# Optional: run Track E CPU selftests locally (119/119)
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
```

---

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.3.0 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.3.0)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs
├── kernels/
│   ├── build.sh                           # One-command SM80 source build + strict 0-spill ptxas gate
│   ├── mxfp4_bf16tc_sm80.cu               # Original Track B-v2 0-spill BF16-TC MoE (12 kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 12 read-only Python overlays
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 fused decode + RS/AG-INT8
│   ├── cuda_communicator.py               # TP4 CudaCommunicator + Track E Path 2 chunked BF16 AG
│   ├── model_runner.py                    # Track E Path 1 T>0 TP-local probabilistic sampling
│   ├── model.py                           # Prefill overlap AR + Track A/C + Shared INT8-g128 lm_head
│   ├── ampere_mhc.py                      # Track D-v2 CoefficientsMmaBf16 + versioned _FN_BF16_CACHE
│   ├── mhc.py                             # Track C v9 + zero-VRAM HDLAB prefill mHC
│   ├── marlin_moe.py                      # Track B-v2 BF16-TC MoE (MIN_M=256) + HDLAB fallback
│   ├── marlin_utils_fp8.py                # Track A cublasLt alignment + zero-VRAM _ext GEMM
│   ├── dsv41_dense_mxfp8.py               # Track D-v2 standby dense selector (default OFF)
│   ├── attention.py / dspark.py / dspark_fp8_head.py  # Prefill cublasLt + Shared INT8-g128 head
├── ops/
│   ├── env.example                        # Sanitized v0.3.0 production .env template
│   ├── start-tp4.sh                       # One-command launcher (12 overlays + 2 built .so + /dev/shm cleanup)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # Track A / C / D-v2 / E CPU + 4-GPU verification & patcher suite
├── benchmarks/
│   ├── verify_needle_multimodal.py        # Text + Needle + Multimodal live verification
│   ├── bench_track_e_steady.py            # Half-open (t0, t1] + chained-burst T=0/T=1.0 steady-state bench
│   └── results/                           # summary.json + committed opt20pct & Track E JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.3 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Negative Findings & Physical 270 W Ceilings

Full details, CUDA-Event per-operator ledgers, and ablation tables are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **INT8 `mma.m16n8k32` E2M1×INT8 MoE (`Track B v1`)**: Rejected — GA100's per-`k32` `I2F.F32.S32` rescale executes on the XU pipe (`~32–48 cyc/warp`), losing to BF16 `mma.m16n8k16` direct FP32 accumulation (`32 cyc/warp`), which led to our winning original **Track B-v2** BF16-TC kernel.
- **Wave-2 Candidates Rejected on Hardware**: Mid-M decode `BM=16/32` MoE (`canoziia` `dsv4_mxfp4_decode` wins `M=48..192` by `+0.64–5.98 ms/40L`), `router_align_sm80` (`_fgta`/unfused wins `M=6/12/192`), and grouped `wo_a` (`r2.woa_marlin_ksplit` wins decode; `torch.einsum` beats both `lt_total` and `lt_pretransposed` on prefill).
- **Standby Dense Selector (`VLLM_OPT_DENSE_HDLAB_SEL=0`)**: Live `VLLM_DSV41_OPT_PROFILE=auto` already activates lock-free `ksplit_nobar`, matching `hdlab` at `M <= 64` with `0 B` extra workspace (saving `34 MiB/GPU`).
- **Why ~13.5K Prefill & ~4.1K `C=32` Decode Hit Physics**: At `270 W` PL on Broadwell-EP PCIe Gen3, prefill saturates TDP + 122-SM HBM/TC, while `C=32` decode is bounded by 384-expert MXFP4 HBM2e bandwidth (~31–38 ms/step) + 80× cross-island PCIe Gen3 INT8 AllReduce (~10 ms/step floor).

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
