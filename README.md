<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.9.2 — DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  Production <b>Dual-NV12 TP=4</b> deployment stack, <b>77/77 custom SM80 stack kernels at 0 B local spill (55 active + 22 env-gated off; 73/77 STACK:0,LOCAL:0 + 4/77 coal_v2 STACK:16,LOCAL:0; +10 standalone verified = 87/87)</b>, and <b>25 read-only overlays</b> for official unmodified <b>DeepSeek-V4.1-Flash-1214</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — breaking <b>sub-100 s &amp; &gt;10K tok/s on <code>1M</code> cold prefill</b> (<b>96.50 s / 10,345 tok/s</b>, <b>-16.47 s / +17.1%</b> vs <code>v0.9.0</code>; <code>512K</code> <b>41.67 s / 12,436 tok/s</b>; <code>64K–256K</code> <b>15.59K / 14.97K / 14.01K tok/s</b>), cutting <b><code>1M</code> warm cache TTFT by 7.97× to 0.631 s</b> (<code>512K</code> <b>0.307 s</b>, <code>147K</code> <b>0.33 s</b>) via bit-exact <b>13.87× parallel BPE tokenization</b>, pushing <b><code>1M</code> depth decode to 193.1 tok/s</b> (<code>C1</code> Think OFF <b>302.3 tok/s</b>, 6-turn Agent follow-up TTFT <b>395.9 ms</b>, prod short <code>C=32</code> <b>5,151.8 tok/s @ 35.86 ms</b>), and passing <b>8/8 live gates + 32×120K stress (32/32 passkeys, 3.61M prompt tokens)</b> with <b>3.07M–6.78M active KV</b>, <code>353–423 MiB/GPU</code> post-stress free VRAM, <code>0</code> preemptions, <code>0</code> OOM, and <code>0</code> Xid.
</p>

---

## What's New in `v0.9.2` (Sub-100s `1M` Cold Prefill, `0.63s` `1M` Warm TTFT & Bit-Exact Parallel BPE Tokenizer)

`v0.9.2` (combining `v0.9.1`, `v0.9.2`, and `v0.9.2.1` deep-audit hardening) attacks the `512K–1M` quadratic prefill wall and long-context warm TTFT with **100% bit-exact** prefill/tokenizer optimizations while keeping decode paths completely untouched (`INDEXER_DOUBLE_BUF=0 / FUSED_BLKMAX=0 / L20_SUBCAND_TOPK=0`) at `270.00 W` PL:

### Active `v0.9.2` Wins (All Verified Live on 4× CMP 170HX @ `270 W`)
- **`(4, 2, 1)` Warp-Tiled MQA Prefill + Prefill-Only Double-Buffering + `TARGET_CTAS=976`** (`VLLM_DSV41_INDEXER_PREFILL_MMA_4X2=1`, `PREFILL_DOUBLE_BUF=1`, `TARGET_CTAS=976`, [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`verification/verify_v092_mqa_prefill.py`](verification/verify_v092_mqa_prefill.py)):
  - Cuts `ldmatrix` `2.13×`, cuts `sQ` SMEM traffic `4×`, holds weights in 8 loop-invariant registers, uses compile-time static `tScS` reduction indices, and guards the double-buffer tile-0 prologue with `if tile_begin < tile_end:` for `same_start == 0` multi-request groups.
  - GPU-0 verified ([`tp4-270w-1214-v0921-mqa-gpu0.json`](benchmarks/results/tp4-270w-1214-v0921-mqa-gpu0.json)): **`390` configs / `881.8M` elements `max_abs_diff = 0.0`**; Cold-L2 `4x2+T976+db1` achieves **`1.589×`** @ 512K (`31.09 ms`) and **`1.583×`** @ 1M (`62.55 ms`).
- **Coalesced Compact Indexer Reader + Prefill-Only L20 Subcand Top-K + `256 MiB` Workspace** (`READER_MIN_N=53248`, `READER_COALESCE=1`, `PREFILL_L20_SUBCAND_TOPK=1`, `MAX_LOGITS_MB=256`, `PREFILL_FUSED_BLKMAX=0`, [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/verify_v092_prefill_indexer.py`](verification/verify_v092_prefill_indexer.py)):
  - GPU-0 verified ([`tp4-270w-1214-v0921-indexer-gpu0.json`](benchmarks/results/tp4-270w-1214-v0921-indexer-gpu0.json)): **`3.763×`** @ 1M (`96 MiB`) & **`1.409×`** @ 1M (`256 MiB`) reader coalescing (`bitwise_equal=True`), and L20 `subcand=1 & fused=0` **`max_score_diff = 0.0`** through `1,048,576`.
- **Bit-Exact Parallel BPE Tokenizer (`VLLM_DSV41_FAST_TOKENIZE=1`, `32` chunks)** ([`overlays/deepseek_v41_tokenizer.py`](overlays/deepseek_v41_tokenizer.py), [`verification/verify_v091_fast_tokenizer.py`](verification/verify_v091_fast_tokenizer.py)):
  - Verified **`96/96` PASS** on real `DeepSeek-V4.1-Flash-1214` (`131K: 10.85×`, `524K: 12.20×`, **`1M: 13.87×` [`2.815 → 0.203 s`]**, `exact=True` including full truncation & special-token edge cases), cutting `1M` warm TTFT **`5.028 → 0.631 s` (`7.97×`)**.
- **HostKV `96 MiB` NV12 Prefill Staging + Dynamic Reserve + Partner IPC Check** (`VLLM_DSV41_HOST_KV_NV12_STAGING_MB=96`, [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py)):
  - Doubles zero-sync NV12 prefill unique-row capacity (`174K → 349K`), dynamically reserves staging in `estimate_host_kv_offload_gpu_bytes()`, and validates partner `"staging_rows"` equality fail-closed.

### Cross-Device `4K → 1M` Standard Benchmark Summary (`v0.9.0` → `v0.9.1` → `v0.9.2`, `270 W`)

Full 4-way comparison report (including `4× DGX Spark` reference, C1/Concurrency/Agent/Hard-20/Structured/Logprobs KL): [`benchmarks/results/spark-vs-170hx-v090-v091-v092-comparison.md`](benchmarks/results/spark-vs-170hx-v090-v091-v092-comparison.md).

| Context Depth | Cold Prefill `v0.9.0` | Cold Prefill `v0.9.1` | **Cold Prefill `v0.9.2`** | Warm TTFT `v0.9.0` → **`v0.9.2`** | Depth Decode **`v0.9.2`** |
|---|---:|---:|---:|---:|---:|
| **64K** (`65,101`) | `4.505 s` (`14,450`) | `4.198 s` (`15,509`) | **`4.176 s` (`15,591 tok/s`)** | `0.428 s` → **`0.172 s`** | `187.3 tok/s` |
| **128K** (`129,635`) | `9.216 s` (`14,066`) | `8.778 s` (`14,769`) | **`8.659 s` (`14,971 tok/s`)** | `0.723 s` → **`0.231 s`** | `205.7 tok/s` |
| **256K** (`258,901`) | `20.023 s` (`12,930`) | `18.947 s` (`13,665`) | **`18.475 s` (`14,014 tok/s`)** | `1.329 s` → **`0.300 s`** | `221.2 tok/s` |
| **512K** (`518,196`) | `45.867 s` (`11,298`) | `43.870 s` (`11,812`) | **`41.668 s` (`12,436 tok/s`)** | `2.603 s` → **`0.307 s`** | `200.6 tok/s` |
| **1M** (`998,252`) | `112.967 s` (`8,837`) | `108.651 s` (`9,188`) | **`96.500 s` (`10,345 tok/s`)** | `5.028 s` → **`0.631 s` (`7.97×`)** | **`193.1 tok/s` (`5.18 ms`)** |

*Quality & stress gates (`v0.9.2`): Hard-20 **`20/20` OFF & `20/20` ON**, Structured **`100%` (1K & 64K)**, Long Degeneration **`0/3`**, Forward KL vs Pure-FP8 Spark **`0.01315`** (`JSD 0.00307`, `PPL 1.100`), **`8/8` live gates PASS**, **`32×120K` stress `32/32` passkeys (`3.61M` prompt tokens, `0` preemptions, `0` OOM, `353–423 MiB/GPU` free)**.*

---

## Retained `v0.9.0` Six-Track Full-Stack Base (`15.80K` Prefill, `5,152 tok/s` Sub-36 ms Prod `C=32` & `~500 ms` 120K `C=1` Warm TTFT)

`v0.9.0` systematically evaluates 6 orthogonal optimization tracks (`W1–W6`) at `270.00 W` PL unchanged, ships all **7 empirically verified wins**, keeps every negative/VRAM-gated track cleanly OFF by default, and increases settled post-stress VRAM margin by **`+134 MiB/GPU`**:

### Active Performance Wins (All Verified Live on 4× CMP 170HX @ `270 W`)
- **W5 (2d) — Grouped Ragged Prefill Indexer `MqaLogits` + Pre-Gather Empty-Shard Skip (`VLLM_DSV41_INDEXER_PREFILL_GROUP=8`, [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`verification/verify_indexer_v090.py`](verification/verify_indexer_v090.py))**:
  - Groups up to `8` ragged prefill rows per CTA (`heads=32`, bit-exact `max_abs = 0.0` across `60K/120K/256K` single-req and mixed-16-req `rows=1027` + `block_max`) and skips redundant `cp_gather` on empty TP shards while tracking multi-subchunk `_v090_k_gathered` (`261/261` CPU PASS).
  - GPU-0 Cold-L2 A/B: **`1.478×`** at `L=60K` (`7.705 → 5.212 ms`) and **`1.239×`** at `L=120K` (`13.822 → 11.158 ms`), driving **4/4 all-time cold prefill records** (`+1.53% to +3.00%`, `-0.752 s` at 256K).
- **W4 — Unidirectional `1→3` Engram `V` Host Broadcast (`VLLM_DSV41_ENGRAM_V_1TO3_BCAST=1` for `> 2 MiB`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`overlays/engram.py`](overlays/engram.py), [`verification/verify_v090_h2_engram_bcast.py`](verification/verify_v090_h2_engram_bcast.py))**:
  - Adds `hier_nv12_bcast_stage1` (`REG:40, STACK:0, LOCAL:0`) and `hier_nv12_bcast_stage3` (`REG:54, STACK:0, LOCAL:0`), replacing `zero_ + host_all_reduce(bf16)` on prefill `M >= 205` (`> hier_h1_max = 2 MiB`) with a true unidirectional `1→3` Dual-NV12 broadcast (`max_abs = 0.0, bd = 0`, 4-GPU **`1.13×–1.202×`** across `M=256..4096`; `M=4096: 2,857.03 → 2,532.04 µs`), while decode `M <= 192` stays on single-kernel `H1`.
- **W3 — Register-Resident `HierNv12 v9` INT6 `coal_v2` with QPI-Push & 64-CTA Wavefront (`VLLM_HIER_V9_INT6_COAL_V2=1`, `QPI_PUSH=1`, `MAX_BLOCKS=64`, `MIN_ROWS=80`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/verify_v090_hier_v9_coal_v2.py`](verification/verify_v090_hier_v9_coal_v2.py))**:
  - 64B-aligned `192B+16B` wire layout, decoupled RX with overlapped owned epilogues behind `v9_ag`, `kPushToPeer=true` QPI push, dedicated `[2][64]` flag banks (`IPC_HEADER_BYTES = 192 KiB`, `seq_h12 = 64`), and bounds-safe `advance_seq_v9` (`REG:96, STACK:16, SHARED:4256, LOCAL:0` — 0 B local spill).
  - 4-GPU Tier-1/Tier-2/40× stagger/40× interleaved CUDA Graph PASS (`max_diff = 0, bd = 0`): `post(Attn)` beats `coal_v081(32)` across `M=96..192` (**`1.011×–1.129×`**, `M=96: 76.74 → 67.99 µs`, `M=128: 89.25 → 84.16 µs`, `M=192: 123.32 → 118.59 µs`), `finalize(MoE)` beats `coal_v081(32)` at `M=96..160` (`1.016×–1.036×`), and `M <= 64` stays on `coal_v081(32)`.
- **W2a — Cold-L2 170HX (128-SM) TP=4 Dense `splitk_wide` Table (`VLLM_OPT_TP4_SPLITK_WIDE=1`, [`overlays/dsv41_dense_mxfp8.py`](overlays/dsv41_dense_mxfp8.py), [`verification/patch_dense_splitk_wide.py`](verification/patch_dense_splitk_wide.py))**:
  - Embeds **`27` Cold-L2 verified cells** (`M=72..192`, `1.015×–1.433×`, `min_cos = 1.0`, top `M=112 (1280,8192): 1.433×`) with strict ceiling-tier lookup (`return None` on rejected tier shapes so tier `96` never falls through to `112/128`).
- **W2b — Cold-L2 Hybrid MoE `COLD_W2_CFG=c11` (`VLLM_OPT_TP4_HYBRID_COLD_W2_CFG=c11`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/sweep_v090_moe_270w.py`](verification/sweep_v090_moe_270w.py))**:
  - GPU-0 Cold-L2 `BM=32` (`concurrent=1`) sweep ranks `(THRESH=6, c11, c11)` **#1 overall** (`5,149.7` vs `v0.8.1` `c11/c2` `5,293.1 µs`: `4/4` `count` wins and `-82.9 / -66.6 µs/L` on `code M=128/160`, `cos >= 0.999992`).
- **W1a + W1b — LMCache Block-Alloc Report Bypass + Zero-Spill Tiny-Byte Flat AG (`VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT=1`, `VLLM_HIER_AG_TINY_BYTES=1`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py), [`verification/verify_v090_ttft_tinyag.py`](verification/verify_v090_ttft_tinyag.py))**:
  - `flat_ag_4_bytes` (`REG:40, STACK:0, LOCAL:0`) accelerates `1..4096 B` AllGathers **`7.46×–8.71×`** vs PyNCCL (`8 B: 202.04 → 26.16 µs`, `24 B: 165.15 → 18.96 µs`, `256 B: 163.45 → 20.11 µs`); skipping EventBus block-allocation deltas pushes 120K `C=1` warm TTFT to **`0.503–0.526 s` (`-4.2% to -15.7%`)** and `C=8` warm TTFT to **`1.524–1.637 s` (`-3.6% to -11.1%`)**.

### Retained `v0.8.x` + `v0.7.x` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.9.0` builds seamlessly on top of:

- **`v0.8.0 / v0.8.1` Foundation**: `defer_coeff` anti-overlap fix (`1.97×` concurrent `CoefficientsMmaBf16` + MoE across 43 layers), full-range `M >= 1` Dual-NV12 5× lossless sharded Engram (`-200 MiB/GPU` full-`wkv` AG buffer eliminated + `2D` embed AG), adaptive `PREFILL_AR_SPLIT_MOE=auto` + `PREFILL_AR_M0=2560`, LMCache straddling-tail short-circuit (`MAX_GAP_TOKENS=960`), `out=` write-contract hardening, dual-populated `_scales_ok()`, and 14 mixed-spec buckets (`16..192`).
- **`v0.7.0 / v0.7.1` Deferred-Finalize Hybrid MoE & `BF16x2` Indexer**: 40-layer deferred-finalize (`mul_topk_weights_in_gemm2=False`) + Mid-M (`M=80..127`) Hybrid TP=4 MoE with `will_use_hybrid()` skip-align & fail-closed `_h_fallback_align`; bit-exact vectorized `BF16x2` Indexer `MqaLogits` (`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`).
- **`v0.6.0 / v0.6.1` Dense Sweep, LMCache SC & Safe HostKV**: 170HX-swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`3.67×–6.10×`), zero-VRAM `hier_ag_h1_4` (`1.81×–1.92×`), varlen grouped `paged_mqa_logits` (`2.48×`), LMCache local-covered lookup & `end_session` short-circuit, `17.6 µs` `nv12_island_barrier`, `-200 MiB/GPU` `model.py` early-free, explicit `VLLM_DSV41_COST_MS_FUSED=tp4`, and `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` safe local NUMA decode.
- **`v0.5.0 / v0.4.0 / v0.3.0` Core**: `HierNv12 H2_INT6` 6-bit packed prefill AR (`1.16–1.18×` vs `H2_INT8`, `bd == 0`), Dual-NV12 NUMA-mirrored HostKV (`5.28 GiB/island`, **`3,200,655–7,072,416` active KV** at `1.50 GB` GPU budget + zero-miss early-exit + zero-sync `gather_dev`), hybrid-occupancy `BM=64` BF16-TC MoE, 5-kernel certified IEEE-754 TP-local `top_p/top_k` async sampling + Track E `T > 0` prob-sample & chunked AG, dynamic YOCO skip-tail, shared `INT8-g128` Marlin `lm_head`, piecewise prefill graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.9.0 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.9.0` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.9.0 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`VLLM_KV_CACHE_MEMORY=1500000000` → `3.20M–7.07M` active KV, `HOST_KV_NVLINK_DECODE=0`), `DEFER_COEFF_FIX=1`, `ENGRAM_HIER_SHARDED=1` (`SHARDED_MIN_M=1`, `hier_bf16`, `V_EXACT_BF16=1`, `V_1TO3_BCAST=1`), `HIER_V9_INT6_COAL_V2=1` (`QPI_PUSH=1, MAX_BLOCKS=64, MIN_ROWS=80`), `HIER_AG_TINY_BYTES=1`, `HYBRID_MOE=1` (`THRESH=6, COLD_W13_CFG=c11, COLD_W2_CFG=c11`), `OPT_TP4_SPLITK_WIDE=1`, `INDEXER_PREFILL_GROUP=8`, `PREFILL_AR_SPLIT_MOE=auto` + `M0=2560`, `LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960` + `SKIP_BLOCK_ALLOC_REPORT=1`, `running=0->0, ext_fin=0` zero-interference runs (`max_tokens=500`). All `v0.9.0` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v090-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v090-track-e-steady.jsonl), [`benchmarks/results/tp4-270w-1214-v090-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v090-longctx-120k.jsonl), and [`benchmarks/results/tp4-270w-1214-v090-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v090-prefill-exact.json).

### 1. Short-Context Decode (`v0.9.0`, `NVLINK_DECODE=0`, `max_tokens=500`, `r0=0, r1=0, ext_fin=0`) — Prod `p=0.95` `C=32` Breaks 5,150 tok/s & Sub-36 ms!

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`p=0.95`)\* | Key Highlights (`Δ` vs `v0.8.1` / `v0.8.0`) |
|---|---:|---:|---:|---:|---:|---|
| **`counting`** | 1 | `614.0` (`9.57 ms`) | **`604.4` (`9.73 ms`)** | **`597.6` (`9.83 ms`)** | 5.88 | Sub-9.9 ms across all 3 modes; `0` burst merges |
| **`counting`** | 8 | **`2,703.3` (`17.25 ms`)** | `2,558.8` (`18.22 ms`) | **`2,602.0` (`17.91 ms`)** | 5.88 | **`+1.93%` (`-0.34 ms`)** @ `p=0.95` vs `v0.8.1` |
| **`counting`** | **32** | `5,030.1` (`36.64 ms`) | `5,031.7` (`36.74 ms`) | **`5,151.8` (`35.86 ms`)** | 5.81 | **Sub-36 ms & >5,150 tok/s Prod `p=0.95`!** **`+2.96%` (`-1.07 ms`)** vs `v0.8.1`, **`+4.26%`** vs `v0.8.0` |
| **`code`** | 1 | `465.8` (`9.94 ms`) | **`425.7` (`10.12 ms`)** | **`440.2` (`10.14 ms`)** | 4.46 | **`+14.61%`** @ `p=0.95`, **`-0.02 to -0.03 ms`** step across all 3 modes |
| **`code`** | 8 | `1,682.3` (`21.51 ms`) | **`1,460.3` (`22.73 ms`)** | **`1,447.3` (`23.07 ms`)** | 4.17 | **`+5.39%` (`-0.53 ms`)** @ `p=0.95`, **`-0.71 ms`** @ `T=1,p=1` |
| **`code`** | **32** | `3,355.3` (`42.49 ms`) | `2,807.7` (`47.24 ms`) | `2,815.2` (`47.28 ms`) | 4.13 | **`-0.16 ms`** mean / **`-0.53 ms`** med @ `p=0.95` vs `v0.8.1` |
| **`prose`** | 1 | **`277.6` (`9.47 ms`)** | `248.1` (`9.41 ms`) | `262.5` (`9.57 ms`) | 2.51 | **`-0.02 to -0.28 ms`** step across all 3 modes (`9.41–9.57 ms`) |
| **`prose`** | 8 | `1,032.0` (`20.19 ms`) | **`962.8` (`20.48 ms`)** | `945.9` (`21.22 ms`) | 2.50 | **`+5.91%` (`-0.49 ms`)** @ `T=1,p=1`, **`-0.41 ms`** @ `p=0.95` |
| **`prose`** | **32** | `2,164.6` (**`35.31 / med 34.94 ms`**) | `1,957.4` (**`36.21 / med 35.82 ms`**) | `1,951.4` (`37.08 / med 36.20 ms`) | 2.27 | **`-0.44 ms`** @ `T=0`, **`-0.24 ms`** @ `T=1,p=1` vs `v0.8.1` (`17/27` step wins) |

*\*Note on `est_acc` & SSE burst clustering: With DSpark `k=5`, a single engine step emits at most `k+1 = 6.0` tokens. Both `bench_track_e_steady.py` and `bench_longctx_decode.py` emit `[WARN: acc>6.0; SSE 2.5ms burst-merge]` if client-side 2.5 ms clustering merges consecutive steps; **`0/39`** `v0.9.0` decode points triggered this warning.*

### 2. 120K Pure Concurrent Decode (`32 × 119.9K = 3.84M` Unique Prefixes, `99.74–99.93%` Hit, `max_tokens=500`, `run0=0.0`, `0` Preemptions) — `~500 ms` `C=1` Warm TTFT & New `prose C=32` Highs!

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | **Warm TTFT (s)** | **TTFT Δ vs `v0.8.1`** | `est_acc` | **Δ vs `v0.8.1`** | **Δ vs `v0.8.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | `535.6` | `535.6` | `10.98 / 10.98` | **`0.503`** | **`-0.048 s (-8.7%)`** | 5.88 | `-0.63%` | **`+1.23%`** |
| **`code`** | 1 | `T=1.0, p=0.95` | `323.3` | `323.3` | **`10.74 / 10.72`** | **`0.503`** | **`-0.022 s (-4.2%)`** | 3.47 | `-10.52%` (`-0.25 ms`) | **`+1.00%`** |
| **`prose`** | 1 | `T=1.0, p=0.95` | **`250.1`** | **`250.1`** | `10.69 / 10.72` | **`0.526`** | **`-0.098 s (-15.7%)`** | 2.67 | **`+4.30%`** | `-2.00%` (`-0.64 ms`) |
| **`counting`** | 8 | `T=1.0, p=0.95` | `2,180.6` | `272.6` | `21.34 / 21.33` | **`1.524`** | **`-0.191 s (-11.1%)`** | 5.88 | `-0.12%` | `-0.42%` |
| **`code`** | 8 | `T=1.0, p=0.95` | `1,055.1` | `131.9` | `23.82 / 23.13` | **`1.627`** | **`-0.061 s (-3.6%)`** | 3.14 | `-0.39%` | `-2.85%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | `838.8` | `104.8` | `23.79 / 23.45` | **`1.637`** | **`-0.150 s (-8.4%)`** | 2.49 | `-0.39%` | `-0.44%` |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **`4,036.9`** | **`126.2`** | `46.01 / 45.88` | `7.269`† | `+2.522 s`† | 5.88 | `-0.93%` | **`+1.93%`** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | `3,987.6` | `124.6` | `46.55 / 46.52` | **`4.539`** | **`-0.077 s (-1.7%)`** | 5.88 | `-1.25%` | **`+1.63%`** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | `2,276.1` | `71.1` | **`44.53 / 38.02`** | **`4.823`** | **`-0.189 s (-3.8%)`** | 3.18 | `-1.35%` (**`-0.47/-0.66 ms`**) | **`+1.35%`** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | `2,096.7` | `65.5` | **`45.70 / 38.63`** | **`4.801`** | `-0.010 s (-0.2%)` | 3.00 | `-0.98%` (**`-0.88/-1.64 ms`**) | **`+0.34%`** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **`1,818.0`** | **`56.8`** | **`43.27 / 38.55`** | **`4.975`** | `-0.031 s (-0.6%)` | 2.47 | **`+0.96%` (`-0.72/-0.70 ms`)** | **`+3.92%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **`1,749.4`** | **`54.7`** | **`40.45 / 39.37`** | `4.919` | `+0.399 s` | 2.21 | **`+3.17%` (`-1.60/-0.13 ms`)** | **`+3.91%`** |

*†`counting C=32 T=0.0` is the first `C=32` wave after `C=8` and absorbed a one-time cold KV-table warm-up spike (`7.269 s`); all subsequent `C=32` waves stayed at `4.539–4.975 s`.*

### 3. Exact Cold Prefill (`cached_tokens=0`, `running=0->0`, `ext_fin=0`, `HostKV=1`) — 4/4 All-Time Records (`15.80K` Peak)!

| Workload | Prompt Tokens | `v0.7.0` (cool) | `v0.8.0` | `v0.8.1` | **`v0.9.0`** | **TTFT (s)** | **Δ vs `v0.8.1`** | **Δ vs `v0.8.0` / `v0.7.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,421 | 14,980.2 (`2.965 s`) | 15,090.35 (`2.943 s`) | 15,562.29 (`2.854 s`) | **15,800.13** | **`2.811 s`** | **`+1.53%` (`-0.043 s`)** | **`+4.70%`** / **`+5.47%`** |
| **64K Cold** (`c=1`) | 86,278 | 14,540.0 (`5.934 s`) | 14,444.10 (`5.974 s`) | 14,941.20 (`5.775 s`) | **15,205.98** | **`5.674 s`** | **`+1.77%` (`-0.101 s`)** | **`+5.27%`** / **`+4.58%`** |
| **128K Cold** (`c=1`) | 172,519 | 13,802.1 (`12.499 s`) | 13,866.13 (`12.442 s`) | 14,377.82 (`11.999 s`) | **14,612.71** | **`11.806 s`** | **`+1.63%` (`-0.193 s`)** | **`+5.38%`** / **`+5.87%`** |
| **256K Cold** (`c=1`) | 332,538 | 12,432.3 (`26.748 s`) | 12,353.52 (`26.919 s`) | 12,884.92 (`25.808 s`) | **13,271.73** | **`25.056 s`** | **`+3.00%` (`-0.752 s`)** | **`+7.43%`** / **`+6.75%`** |

### 4. Verification & Hardware Stability Gates
- **SM80 Kernel Hygiene (`cuobjdump -res-usage`)**: All **`77/77`** compiled custom SM80 stack kernels (**55 active** + **22 env-gated off**; **`73/77` `STACK:0, LOCAL:0`** + `4/77` `v0.9.0` `coal_v2` `STACK:16, LOCAL:0` → **`77/77` `0 B local spill`**; live `hostshm_hier_nv12_379c33215f.so` has `60/60` `LOCAL:0`) PLUS **`10`** standalone verified negative-track kernels = **`87/87` `0 B local spill`**.
- **Automated Verification Suites**: All **`35/35` standalone host CPU selftests** (`34` `verification/*.py --cpu-selftest` + `benchmarks/stress_32way_longctx.py --selftest`, plus container `test_yoco_skip_tail.py` = 36 total) PASS out of the box, plus all GPU-0 & 4-GPU `v0.9.0` suites (`verify_v090_ttft_tinyag.py`, `verify_v090_hier_v9_coal_v2.py`, `verify_v090_h2_engram_bcast.py`, `verify_indexer_v090.py`, `sweep_dense_splitk_wide.py`, `sweep_v090_moe_270w.py`, `verify_v090_prefill_overlap.py`) verified on `4× CMP 170HX`.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS** (Think+Math `0.28 s`, Parallel 3-Tool Calling `0.43 s` & Multi-Turn Synthesis `0.33 s`, Structured JSON `0.21 s`, Native Vision `carrots.jpeg` `0.44 s`, 147K Cold Needle **`10.08 s / 14,585 tok/s`** [initial post-boot **`9.98 s / 14,738 tok/s`**], 147K Warm Reuse **`0.71 s / 99.6%`** [initial `0.68 s`], Seeded `T=1.0` `exact_match=True len=234` + `5/5` seeded determinism `ALL_EQUAL: True`).
- **Hardware Health**: Post-boot idle free VRAM **`1,155–1,207 MiB/GPU`** (`Graph capturing`: `1.38–1.40 GiB`, `41 s`), settled post-`333K + 32×120K` stress free VRAM **`447–499 MiB/GPU`** (**`+134 MiB/GPU`** vs `v0.8.1`), **`0` OOM**, **`0` preemptions**, **`0` vLLM `ERROR/Traceback`**, **`0` LMCache `Session not found`**, **`0` sticky NV12 flags**, **`0` Xid**, **`48/48` NVLink active (`+0` recovery errors; minor Link-6 ECC replay `+1/+71`, CRC `+0/+5` across full stress)**, `270.00 W` PL unchanged.

---

## Quick Start

### Prerequisites
- 4× NVIDIA CMP 170HX 80GB (or SM80 80GB GPUs) in Dual-NV12 topology (see [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) for the flashless NVLink unlock patch) with `>= 256 GiB` host RAM and `>= 128 GiB` `/dev/shm`.
- Docker + NVIDIA Container Toolkit and base images from `canoziia/vllm-sm80`:
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- Official unmodified `DeepSeek-V4.1-Flash-1214` weights (`MXFP4/FP8`).

### Build Kernels & Launch

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 1. Verify all 24 read-only Python overlay checksums
(cd overlays && sha256sum -c SHA256SUMS)

# 2. Build all four zero-spill SM80 shared libraries from source (enforces 0 B spill via ptxas -v)
bash kernels/build.sh

# 3. Configure paths & API key
cp ops/env.example .env
$EDITOR .env

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.9.0 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run all 35 standalone host CPU selftests (zero GPU required)
python3 - <<'PY'
import glob, re, subprocess, sys
scripts = [p for p in sorted(glob.glob("verification/*.py"))
           if re.search(r"add_argument\([^)]*--cpu-selftest", open(p).read(), re.S)]
for s in scripts:
    subprocess.run([sys.executable, "-B", s, "--cpu-selftest"], check=True)
subprocess.run([sys.executable, "-B", "benchmarks/stress_32way_longctx.py", "--selftest"], check=True)
print(f"ALL {len(scripts) + 1}/{len(scripts) + 1} STANDALONE HOST CPU SELFTESTS PASSED")
PY
```

---

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.9.0 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.9.0)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs (v0.9.0, CoreText 0-overlap)
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev/island_barrier (10 __global__ / 9 C exports)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy BF16-TC MoE + sm80_align_hybrid_tp4 + guarded w2 reduce (22 zero-spill kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 24 read-only Python overlays
│   ├── dsv4_mxfp4_decode.py               # defer_coeff overlap + dual-populated _scales_ok + 40L Hybrid MoE (THRESH=6, c11/c11)
│   ├── engram.py / model.py               # Dual-NV12 5x sharded Engram (M>=1 + 1->3 host_broadcast >2 MiB) + SPLIT_MOE=auto + M0=2560
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 coal_v2 (QPI push, 64 CTAs, 0 B local spill) + flat_ag_4_bytes + bcast + H2_INT6 + ag_h1
│   ├── dsv41_dense_mxfp8.py               # 170HX-swept TP=4 KSPLIT_NOBAR (M<=64) + 27-cell Cold-L2 splitk_wide (M=72..192, strict return None)
│   ├── ampere_indexer.py / mqa_logits.py  # BF16x2 MXFP4 decode + grouped ragged prefill (group=8) + _v090_k_gathered + varlen group + C=1 shard + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache local-covered + MAX_GAP=960 + SKIP_BLOCK_ALLOC_REPORT=1 + L2 cap
│   ├── marlin_utils_fp8.py / attention.py # Zero-VRAM cublasLt _ext + full out= write-contract safety guards
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 prefill split + local decode + zero-sync gather_dev + island barrier
│   ├── model_runner.py / model_state.py   # Certified TP-local top_p/top_k async + prob_sample + dynamic YOCO skip-tail
│   ├── dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.9.0 production .env template
│   ├── start-tp4.sh                       # One-command launcher (24 overlays + 4 built .so + readiness failure check)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # Full v0.3–v0.9.0 patcher, sweep & verification suites (34 host CPU suites)
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode + warm TTFT benchmark (w/ SSE burst warning)
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark (w/ SSE burst warning)
│   └── results/                           # summary.json + committed v0.3.0 – v0.9.0 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.9.0 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Engineering Notes & Physical 270 W Ceilings

Full details, VRAM ledgers, and negative experiments are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **Why `v0.9.0` Set 4/4 Cold Prefill Records, Broke `5,150 tok/s` Sub-36 ms Prod `C=32`, and Added `+134 MiB/GPU` Headroom**: Grouped ragged prefill indexer (`PREFILL_GROUP=8`, `1.24–1.48×` GPU-0) + unidirectional `1→3` Engram `V` host broadcast (`> 2 MiB`, `1.13–1.20×`) lifted all 4 cold prefill lengths to **`15,800 / 15,206 / 14,613 / 13,272 tok/s`**; `coal_v2` QPI-push 64-CTA INT6 decode AR (`M >= 80`), `27`-cell Cold-L2 `splitk_wide` (with strict `return None`), and `BM=32` Hybrid MoE `COLD_W2_CFG=c11` pushed prod `counting C=32 p=0.95` to **`5,151.8 tok/s` (`35.86 ms`)** and 120K `prose C=32` to **`1,818.0 / 1,749.4 tok/s`**; `flat_ag_4_bytes` (`7.46–8.71×`) + `SKIP_BLOCK_ALLOC_REPORT=1` cut 120K `C=1/C=8` warm TTFT to **`0.503–0.526 s` / `1.524–1.637 s`**; and keeping negative/VRAM-heavy tracks (`W6`, `2c`) OFF while setting `VLLM_KV_CACHE_MEMORY=1500000000` (`3.20M–7.07M` active KV) lifted settled post-stress free VRAM to **`447–499 MiB/GPU`**.
- **Why `VLLM_DSV41_COST_MS_FUSED=tp4` Must Stay Explicit (Neither `tp4_nv12` Nor `0`)**: Setting `0` overrides `VLLM_DSV41_OPT_PROFILE=auto` down to single-GPU `COST_MS_BASE` (`-11.6%` on `prose C=32`), while flatter `tp4_nv12` over-drafts `prose C=32` (`-4.5%`). Explicit `tp4` keeps `prose C=32` locked to uniform `k=2` full graphs (`35.31–37.08 ms` in `v0.9.0`).
- **Physical `270 W` Ceilings**: At `4096`-token chunks on 4× Broadwell-EP PCIe Gen3 CMP 170HX, cold prefill saturates `270 W` TDP (`15.2–15.8K tok/s` @ `32K–64K`, `14.6K` @ `128K`, `13.3K` @ `256K`), while `C=32` decode reaches **`5,152 tok/s` (`35.86 ms`)** short prod `p=0.95` and **`4,037 / 3,988 tok/s` (`46.01–46.55 ms`)** at 120K within the 384-expert MXFP4 HBM2e + 80× cross-island coalesced `INT6` AR roofline.

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
