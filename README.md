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
  Production <b>Dual-NV12 TP=4</b> deployment recipe and 3-file read-only <b>HierNv12 v7</b> overlay for official unmodified <b>DeepSeek-V4.1-Flash</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — delivering <b>10,684 tok/s</b> cold prefill (<code>128K</code>, <code>64K–256K</code> all &gt;10K), <b>526.3 / 579.2 / 227.3 tok/s</b> single-user decode, <b>3,467 / 4,038 / 1,878 tok/s</b> at <code>c=32</code>, and a <b>3-tier KV pool</b> (<code>1.41M GPU + 64 GiB RAM + 500 GiB NVMe</code>) with zero OOMs and zero Xids.
</p>

---

## Why Dual-NV12 TP=4 + HierNv12 v7 on CMP 170HX

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). Stock PyNCCL over host SHM bottlenecks both decode latency and prefill AllReduce on this topology.

- **3-File Read-Only `HierNv12 v7` Overlay (Zero Image Rebuild, `+0.0 MiB` Extra VRAM)**:
  - [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py): Zero-spill (`0 bytes stack / 0 bytes spill` via `-Xptxas -v`) SM80 CUDA kernels for Python 3.14 / PyTorch 2.14 / CUDA 13.2 (`-std=c++20`, `<c10/cuda/CUDAStream.h>`), verified **`rank_bit_diff == 0`** across all 23 decode & prefill sizes (`M=1..3072`) plus 40× staggered cross-block race stress tests:
    - **`<= 16 KiB` (`M=1`)**: `flat_oneshot_4_v7` (scalar reg cache + NUMA-local flags + L1-coalesced peer reads + `BF16x8` + tight poll) → **`10.65 us`** (`-16.8%` vs v6).
    - **`240 KiB – 1.5 MiB` (`M=24..144`)**: `hier_striped_int8_v7` (single-kernel zero-copy per-32 symmetric block INT8, `32` blocks, superblock-aligned NV12 phases) → `M=144` drops **`213.4 → 103.7 us` (`-51.4%`)**.
    - **`1.5 – 2.0 MiB` (`M=192`)**: `hier_striped_int8_fd_v7` (warp-specialized **full-duplex** PCIe TX/RX in one CUDA Graph node with explicit PTX CTA release/acquire) → `M=192` drops **`212.6 → 127.2 us` (`-40.1%`)**.
    - **`> 2.0 MiB` (`10–30 MiB` Prefill)**: `H2_INT8` (`24` blocks, `6` chunks) with symmetric cross-island FP16 scale + BF16 rounding (`bd == 0`).
    - **Opt-in 100% Lossless Decode**: Set `VLLM_HIER_AR_H1_INT8_MIN=0` to route all decode `<= 2 MiB` through lossless BF16 (`hier_striped_bf16_fd_v7` full-duplex for `>= 768 KiB`).
  - [`overlays/cuda_communicator.py`](overlays/cuda_communicator.py): Hooks `HostShmAllreduce` (`all_reduce`, `all_gather`, `destroy`) into the TP4 `CudaCommunicator`.
  - [`overlays/model.py`](overlays/model.py): Hooks `hostshm` into `_run_layers_prefill_ar_overlap`'s `_ar_inplace` on `comm_stream`, overlapping layer compute with cross-socket collectives.
- **Dense + Mixed-Width CUDA Graph Buckets (`1.60 GiB`, 61 Graphs)**:
  - Default power-of-2 buckets (`1,2,4,8,16,32`) cause severe padding cliffs at real-world intermediate concurrencies (`c=24` padded to `c=32` was **12.5%–18.3% slower than `c=16`**).
  - Combining dense buckets (`1,2,3,4,6,8,12,16,24,32` × widths `2–6`) with `VLLM_DSV41_MIXED_SPEC_FULL_GRAPH=1` (`16..192` mixed-width graphs) eliminates both non-power-of-2 cliffs and adaptive-width eager fallbacks (`prose c=8` broke `1,028 tok/s`, `c=12` jumped `+18.5%`).
- **3-Tier KV Hierarchy Fitted to the Exact `79.30 GiB` Usable HBM Envelope**:
  - `L0` GPU HBM (`1.21 GiB/GPU`): **`1.19M–1.41M` active tokens** (`1.14×–1.35×` 1M context).
  - `L1` LMCache Host SHM (`64 GiB` RAM, **`~4.2 MiB/GPU`** MMU page-table cost per GiB of L1): **`~77M` tokens** (`13.6×` TTFT speedup on prefix hit: `4.106s → 0.302s`).
  - `L2` LMCache Local NVMe (`500 GiB`): **`~600M` tokens**, survives full host reboot (`105,650` tokens recovered in **`1.87 s` / `56,574 tok/s`**).
- **Zero-Compromise Native Vision**: `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` (already default in `tp4_fused`) streams the `0.904 GiB` ViT + aligner block-by-block on demand — zero permanent VRAM cost and **`0.98 s`** cold multimodal image latency.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.2.0`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, dual `NV12` islands via flashless NVLink unlock, `270 W` power cap, stock V/F, peak stress temp `70–73°C`, `0 us` thermal throttling). Official unmodified `DeepSeek-V4.1-Flash-1017` (`474 GiB` MXFP4/FP8), `1M` context, `DSpark k=5` adaptive verification. Measured via `canoziia/vllm-sm80`'s `scripts/run-standard-benchmark.sh` (`max_tokens=500`, `cached_tokens=0` cold prefill).

### 1. Cold Prefill (`c=1`, `cached_tokens=0`, `tok/s`)

| Prompt Length | Baseline (`230W` PyNCCL) | `v0.1.0` (`270W` HierNv12 v6) | **`v0.2.0` (`270W` HierNv12 v7)** | Gain vs Baseline |
|---:|---:|---:|---:|---:|
| **64K** (`53,669` tok) | 7,448 | 9,803 | **10,320** (`5.20s`) | **+38.6%** |
| **128K** (`107,334` tok) | 7,819 | 10,289 | **10,684** (`10.05s`) | **+36.6%** |
| **256K** (`214,719` tok) | 7,610 | 9,570 | **10,145** (`21.17s`) | **+33.3%** *(>10K @ 256K)* |
| **512K** (`429,644` tok) | 7,221 | 8,371 | **9,258** (`46.41s`) | **+28.2%** |

### 2. Full Decode Scaling (`full_batch_tok_s` / `step_ms`, `max_tokens=500`)

| Concurrency `c` | `prose` (`v0.1.0` → **`v0.2.0`**) | `code` (`v0.1.0` → **`v0.2.0`**) | `counting` (`v0.1.0` → **`v0.2.0`**) | Gain vs Baseline (`230W` PyNCCL) |
|---:|---:|---:|---:|---:|
| **1** | 211.9 → **227.3** (`9.72 ms`) | 525.3 → **526.3** (`10.77 ms`) | 576.9 → **579.2** (`10.26 ms`, acc 5.88) | `+20.1% / +20.8% / +19.3%` |
| **2** | 385.1 → **357.0** (`11.41 ms`) | 765.8 → **792.0** (`13.91 ms`) | 948.5 → **955.7** (`12.49 ms`, acc 5.88) | `+8.5% / +17.5% / +17.2%` |
| **3** | 518.5 → **470.0** (`13.09 ms`) | 972.0 → **1,090.5** (`15.69 ms`) | 1,255.6 → **1,272.4** (`14.10 ms`, acc 5.88) | Dense + v7 |
| **4** | 598.1 → **595.8** (`13.79 ms`) | 1,139.8 → **1,202.6** (`18.66 ms`) | 1,542.8 → **1,562.9** (`15.32 ms`, acc 5.88) | `+18.8% / +15.8% / +19.9%` |
| **6** | 800.8 → **813.8** (`14.87 ms`) | 1,502.1 → **1,552.9** (`21.06 ms`) | 1,922.2 → **2,062.2** (`17.43 ms`, acc 5.88) | `counting` > 2K |
| **8** | 944.5 → **1,028.1** (`15.58 ms`) | 1,811.8 → **1,899.2** (`22.77 ms`) | 2,292.0 → **2,472.6** (`19.39 ms`, acc 5.88) | **`+62.0% / +24.8% / +28.0%`** |
| **12** | 1,084.0 → **1,284.3** (`16.52 ms`) | 2,183.3 → **2,382.1** (`27.35 ms`) | 2,623.7 → **2,843.5** (`25.20 ms`, acc 5.88) | `prose` **+18.5%** vs v0.1.0 |
| **16** | 1,234.3 → **1,314.8** (`20.23 ms`) | 2,393.2 → **2,654.5** (`31.98 ms`) | 2,982.5 → **3,292.3** (`28.61 ms`, acc 5.81) | **`+37.4% / +28.3% / +35.4%`** |
| **24** | 1,514.0 → **1,645.1** (`24.02 ms`) | 2,494.2 → **3,113.2** (`41.68 ms`) | 2,898.5 → **3,570.5** (`39.57 ms`, acc 5.81) | **`code` +24.8% / `count` +23.2% vs v0.1.0** |
| **32** | 1,697.8 → **1,878.2** (`28.10 ms`) | 3,004.8 → **3,467.0** (`49.46 ms`) | 3,395.2 → **4,037.7** (`47.55 ms`, acc 5.88) | **`+41.8% / +40.0% / +43.4%` (>4K!)** |

### 3. Accuracy & Reliability Gates
- **4-GPU Bit-Exactness**: `rank_bit_diff == 0` across all 23 sizes (`M=1..3072`), 40× staggered alternating-sign non-multiple-of-32 stress (`M=24,36,42,60,72,156,180,192`), and 50× mixed-path CUDA Graph replay.
- **High-Concurrency Exact Math (`H1_INT8`)**: `c=6` **6/6 PASS**, `c=24` **24/24 PASS**.
- **Long-Context Needle (`H2_INT8`, `bd=0`)**: 81K, 105K, and **115K (`115,252` tok, `7.32s`)** 100% exact recall.
- **Multimodal Vision & Stability**: Native vision cold reply **`0.98 s`**, post-stress VRAM `81.0 / 81.9 GiB`, **`0` OOM / `0` Xid**.

---

## Quick Start

### Prerequisites
- 4× NVIDIA CMP 170HX 80GB (or SM80 80GB GPUs) in Dual-NV12 topology (see [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) for the flashless NVLink unlock patch) with `>= 256 GiB` host RAM and `>= 128 GiB` `/dev/shm`.
- Docker + NVIDIA Container Toolkit and base images from `canoziia/vllm-sm80`:
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- Official unmodified `DeepSeek-V4.1-Flash` weights (`474 GiB` MXFP4/FP8).

### Launch

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# Verify overlay checksums
(cd overlays && sha256sum -c SHA256SUMS)

# Configure paths & API key
cp ops/env.example .env
$EDITOR .env

# Start LMCache (64 GiB L1 + 500 GiB L2) + vLLM TP4 with HierNv12 v7 overlays
bash ops/start-tp4.sh

# Wait ~9 min for weight load + 61 CUDA graph capture, then verify
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_needle_multimodal.py
```

---

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs
├── ops/
│   ├── env.example                        # Sanitized production environment template
│   ├── start-tp4.sh                       # One-command launcher (LMCache + vLLM + /dev/shm cleanup)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 3 read-only overlays
│   ├── host_shm_all_reduce.py             # HierNv12 v7 (zero-spill full-duplex, C++20 / CUDA 13.2)
│   ├── cuda_communicator.py               # TP4 CudaCommunicator integration
│   └── model.py                           # Prefill overlap AllReduce hook
├── benchmarks/
│   ├── verify_needle_multimodal.py        # Text + 105K Needle + Multimodal verification
│   └── results/summary.json               # Machine-readable benchmark progression
└── docs/
    ├── OPTIMIZATION.md                    # VRAM ledger, negative findings, pitfalls (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Negative Findings & Hardware Limits

Full details are documented in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **`VLLM_DSV41_HOST_KV_OFFLOAD=1`**: Regressed cold prefill by `-22%` to `-24%` over PCIe Gen3 + QPI and hit `CUDA error: unknown error` under mixed concurrency. Keep `0`.
- **`MAX_NUM_BATCHED_TOKENS=4096`**: OOMs during 4K peak prefill activations even at minimal `1.40 GB` KV (`79.30 GiB` usable HBM). `3072` is the physical ceiling on 80 GB Pure TP4.
- **`LMCACHE_L1_SIZE_GB=128`**: `cudaHostRegister` consumes **`~4.2 MiB/GPU` of GPU MMU page tables per GiB of L1 RAM** (`~536 MiB/GPU` at `128 GiB`), leaving insufficient scratch margin alongside 50 CUDA graphs and `>=1.30 GB` KV. `64 GiB` is the verified 0-OOM sweet spot.
- **Per-Card Undervolt/Overclock on Unlocked 128-SM Cards**: All 4 cards passed 16/16 hot 95% VRAM sweeps + 329,360 bit-exact GEMMs at `+225 MHz / 1590 MHz`, yet one unlocked 128-SM card hit uncorrectable GPC SRAM ECC faults (`Xid 172/48`) under real vLLM mixed-kernel transients at both `+225/1590` and `+150/1560`. Because TP=4 runs lock-step, **stock V/F + `270 W` cap** is the verified zero-Xid production optimum.
- **Fused `HierNv12` + `mhc_post_collapse` Kernel**: Even at `0 bytes spill`, fusing row-wise `mhc_post_collapse` into the AllReduce blocks serialized multi-row reductions and delayed NV12 broadcast (`+0.8` to `+10 us` slower than keeping `ampere/mhc.py`'s parallel `M`-CTA `5.2 us` kernel separate). Rejected in favor of unfused `HierNv12 v7`.

---

## Acknowledgments

Built directly on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
