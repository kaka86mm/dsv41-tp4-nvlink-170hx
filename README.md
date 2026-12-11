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
  Production <b>Dual-NV12 TP=4</b> deployment recipe and 3-file read-only <b>HierNv12 v6</b> overlay for official unmodified <b>DeepSeek-V4.1-Flash</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — delivering <b>10,289 tok/s</b> cold prefill (<code>128K</code>), <b>525.3 / 576.9 / 211.9 tok/s</b> single-user decode, <b>3,005 / 3,395 / 1,698 tok/s</b> at <code>c=32</code>, and a <b>3-tier KV pool</b> (<code>1.41M GPU + 64 GiB RAM + 500 GiB NVMe</code>) with zero OOMs and zero Xids.
</p>

---

## Why Dual-NV12 TP=4 + HierNv12 v6 on CMP 170HX

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). Stock PyNCCL over host SHM bottlenecks both decode latency and prefill AllReduce on this topology.

- **3-File Read-Only `HierNv12 v6` Overlay (Zero Image Rebuild)**:
  - [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py): Ported from [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) to Python 3.14 / PyTorch 2.14 / CUDA 13.2 (`-std=c++20`, `<c10/cuda/CUDAStream.h>`). Verified bit-exact (`rank_bit_diff=0`) against PyNCCL; microbenchmarked at **`4.59×`** (10 KB), **`2.97×`** (60 KB), **`2.02×`** (20–30 MB), and **`3.00×`** AllGather (16 KB/rank).
  - [`overlays/cuda_communicator.py`](overlays/cuda_communicator.py): Hooks `HostShmAllreduce` (`all_reduce`, `all_gather`, `destroy`) into the TP4 `CudaCommunicator`.
  - [`overlays/model.py`](overlays/model.py): Hooks `hostshm` into `_run_layers_prefill_ar_overlap`'s `_ar_inplace` on `comm_stream`, overlapping layer compute with cross-socket collectives.
  - **Lossless Decode + Block-32 INT8 Prefill (`VLLM_HIER_AR_H2_INT8=1`)**: Decode payloads (`<= 1 MiB`) stay 100% lossless BF16/FP32; prefill payloads (`> 1 MiB`) use per-32-element symmetric INT8 + FP16 scale packing (`1.882×` less QPI traffic), verified 100% exact on 81K & 105K Needle-in-a-Haystack probes.
- **Dense CUDA Graph Buckets (`+0.23 GiB` VRAM, `+16.5%` Non-Power-of-2 Fix)**:
  - Default power-of-2 buckets (`1,2,4,8,16,32`) cause severe padding cliffs at real-world intermediate concurrencies (`c=24` padded to `c=32` was **12.5%–18.3% slower than `c=16`**).
  - Adding `1,2,3,4,6,8,12,16,24,32` × widths `2–6` (50 main + 10 DSpark graphs, only `+0.23 GiB` extra VRAM) completely eliminates the cliff (`+11.1%` to `+16.5%` at `c=24`).
- **3-Tier KV Hierarchy Fitted to the Exact `79.30 GiB` Usable HBM Envelope**:
  - `L0` GPU HBM (`1.21 GiB/GPU`): **`1.19M–1.41M` active tokens** (`1.14×–1.35×` 1M context).
  - `L1` LMCache Host SHM (`64 GiB` RAM, **`~4.2 MiB/GPU`** MMU page-table cost per GiB of L1): **`~77M` tokens** (`13.6×` TTFT speedup on prefix hit: `4.106s → 0.302s`).
  - `L2` LMCache Local NVMe (`500 GiB`): **`~600M` tokens**, survives full host reboot (`105,650` tokens recovered in **`1.87 s` / `56,574 tok/s`**).
- **Zero-Compromise Native Vision**: `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` (already default in `tp4_fused`) streams the `0.904 GiB` ViT + aligner block-by-block on demand — zero permanent VRAM cost and **`0.98 s`** cold multimodal image latency.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.1.0`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, dual `NV12` islands via flashless NVLink unlock, `270 W` power cap, stock V/F, peak stress temp `73–76°C`, `0 us` thermal throttling). Official unmodified `DeepSeek-V4.1-Flash-1017` (`474 GiB` MXFP4/FP8), `1M` context, `DSpark k=5` adaptive verification. Measured via `canoziia/vllm-sm80`'s `scripts/run-standard-benchmark.sh` (`max_tokens=500`, `cached_tokens=0` cold prefill).

### 1. Cold Prefill (`c=1`, `cached_tokens=0`, `tok/s`)

| Prompt Length | Baseline (`230W` PyNCCL) | `230W` HierNv12 (BF16, `8G` L1) | `270W` (BF16, `64G` L1) | **`270W` + Dense + `H2_INT8` (Prod)** | Gain vs Baseline |
|---:|---:|---:|---:|---:|---:|
| **64K** (`53,669` tok) | 7,448 | 9,663 | 9,974 | **9,803** *(230W H2_INT8: 10,095)* | **+31.6%** |
| **128K** (`107,334` tok) | 7,819 | 9,999 | 9,509 | **10,289** | **+31.6%** |
| **256K** (`214,719` tok) | 7,610 | 9,542 | 8,539 | **9,570** | **+25.7%** |
| **512K** (`429,644` tok) | 7,221 | 8,931 | 8,504 | **8,371** *(230W H2_INT8: 8,840)* | **+15.9%** |

### 2. Non-Power-of-2 Padding Cliff Fix (`270W` Power-of-2 → `270W` Dense Buckets, `full_batch_tok_s`)

| Concurrency `c` | `prose` (Old → **New**) | `code` (Old → **New**) | `counting` (Old → **New**) | Gain |
|---:|---:|---:|---:|---:|
| **c=3** | 444.1 → **518.5** | 974.6 → **972.0** | 1,182.0 → **1,255.6** | prose **+16.8%**, counting **+6.2%** |
| **c=6** | 735.4 → **800.8** | 1,378.7 → **1,502.1** | 1,798.8 → **1,922.2** | **+6.9% ~ +9.0%** |
| **c=12** | 1,008.4 → **1,084.0** | 1,947.2 → **2,183.3** | 2,386.5 → **2,623.7** | **+7.5% ~ +12.1%** |
| **c=24** | 1,363.2 → **1,514.0** | 2,178.2 → **2,494.2** | 2,487.5 → **2,898.5** | **+11.1% ~ +16.5%** *(inversion fixed)* |

### 3. Full Decode Scaling (`full_batch_tok_s` / `step_ms`, `max_tokens=500`)

| Concurrency `c` | `prose` (Baseline → **Prod**) | `code` (Baseline → **Prod**) | `counting` (Baseline → **Prod**) |
|---:|---:|---:|---:|
| **1** | 189.3 → **211.9** (`9.65 ms`) | 435.6 → **525.3** (`10.79 ms`, **+20.6%**) | 485.6 → **576.9** (`10.30 ms`, **+18.8%**) |
| **2** | 328.9 → **385.1** (`11.50 ms`) | 674.0 → **765.8** (`14.23 ms`) | 815.6 → **948.5** (`12.59 ms`) |
| **4** | 501.4 → **598.1** (`13.47 ms`) | 1,038.8 → **1,139.8** (`19.07 ms`) | 1,303.7 → **1,542.8** (`15.52 ms`) |
| **8** | 634.5 → **944.5** (`17.04 ms`, **+48.9%**) | 1,521.4 → **1,811.8** (`24.50 ms`) | 1,932.2 → **2,292.1** (`20.92 ms`) |
| **16** | 957.0 → **1,234.3** (`21.52 ms`, **+29.0%**) | 2,068.9 → **2,393.2** (`35.73 ms`) | 2,431.4 → **2,982.5** (`31.58 ms`) |
| **32** | 1,324.1 → **1,697.8** (`31.20 ms`, **+28.2%**) | 2,476.0 → **3,004.8** (`57.87 ms`, **+21.4%**) | 2,816.6 → **3,395.2** (`55.49 ms`, **+20.5%**) |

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

# Start LMCache (64 GiB L1 + 500 GiB L2) + vLLM TP4 with HierNv12 v6 overlays
bash ops/start-tp4.sh

# Wait ~9 min for weight load + 50 CUDA graph capture, then verify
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
│   ├── host_shm_all_reduce.py             # HierNv12 v6 (C++20 / PyTorch 2.14 / CUDA 13.2)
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

---

## Acknowledgments

Built directly on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
