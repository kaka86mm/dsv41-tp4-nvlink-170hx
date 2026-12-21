<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.7.1 — DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  Production <b>Dual-NV12 TP=4</b> deployment stack, <b>64/64 zero-spill SM80 stack kernels (50 active + 14 env-gated off; +10 standalone verified = 74/74)</b>, and 24 read-only overlays for official unmodified <b>DeepSeek-V4.1-Flash-1214</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — unlocking all-time highs across <b>15/15 <code>C=32</code> points</b>: short <code>C=32</code> up to <b>4,658 / 3,087 / 2,215 tok/s</b> (<code>T=0</code>) and <b>4,607 / 2,638 / 2,033 tok/s</b> @ <code>T=1.0, p=0.95</code> (<b>sub-40 ms</b> at <code>39.19 ms</code> counting &amp; <code>36.80 ms</code> prose), full <b>32 × 120K</b> (<code>3.81M</code> unique KV, <code>99.7–99.8%</code> hit) up to <b>3,747 / 2,179 / 1,729 tok/s</b> (<b>sub-50 ms</b> at <code>49.54 ms</code> counting @ <code>p=0.95</code>, <code>10.47 ms</code> 120K <code>C=1</code>), cool cold prefill peaks of <b>14,980 / 14,540 / 13,802 / 12,432 tok/s</b> (<code>32K–256K</code>), <b>3.46M–7.64M active KV</b> via hardened Dual-NV12 HostKV, <code>465–537 MiB/GPU</code> post-stress free VRAM, <code>0</code> preemptions, <code>0</code> OOM, and <code>0</code> Xid.
</p>

---

## What's New in `v0.7.1` (40-Layer Deferred-Finalize Backbone Hybrid MoE Unlock + Deep-Review Hardening)

Following a full dual-auditor deep review of `v0.7.0`, `v0.7.1` resolves **all 5 P0, 7 P1, and P2** findings across kernels, overlays, patchers, verifiers, and docs — **AND** unlocks a latent `v0.6.0–v0.7.0` architecture gate that delivers **`+4.1% to +13.4%` (`-1.4 to -6.3 ms/step`)** on live `C=32` decode across both short and 120K contexts:

- **40-Layer Deferred-Finalize (`mul_topk_weights_in_gemm2=False`) Backbone Hybrid MoE Unlock ([`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - `DeferringMarlinExperts.apply()` invokes `fused_marlin_moe(..., mul_topk_weights_in_gemm2=False)` on **all 40 backbone `E=384` layers at `M <= 192`** so `AllReduceMHC.finalize` (`HierNv12 v9`) fuses router scaling + `moe_sum` + `shared_add` + `INT6` pack. Because `v0.6.0–v0.7.0` previously required `mul_topk_weights_in_gemm2=True`, Hybrid TP=4 MoE had never activated on deferred backbone layers.
  - Both `ops2.gemm` W2 (`empty(0)` weights) and `opt_mxfp4_bf16tc_w2` (`mul_topk_weights=0, nullptr`) natively support unweighted route-major outputs. `v0.7.1` enables `mul_topk_weights_in_gemm2=False` across `M=80..192` with `will_use_hybrid()` skip-align and a fail-closed `_h_fallback_align` guard (guaranteeing declined calls always fall back to native `dec2`, never slow Marlin).
  - **Live impact (`15/15` `C=32` all-time highs)**:
    - Short `C=32`: `counting` **`4,657.6`** (`T=0`, **`+8.76%`**) / **`4,606.5 (39.19 ms)`** (`p=0.95`, **`+7.99% / -4.34 ms`**); `code` **`3,086.5 (42.62 ms, -6.33 ms)`** (`T=0`) / **`2,637.7 (47.16 ms, +4.15% / -6.13 ms)`** (`p=0.95`); `prose` **`2,215.1 (35.35 ms / med 32.46 ms, +13.36%)`** (`T=0`) / **`2,033.3 (36.80 ms, +12.36% / -3.23 ms)`** (`p=0.95`).
    - 120K `C=32`: `counting` **`3,746.3 / 3,747.4 (50.14 / 49.54 ms)`** (**`+5.93% / +6.83%`**); `code` **`2,179.1 / 2,042.8`** (**`+6.87% / +4.68%`**); `prose` **`1,728.5 / 1,713.5 (med 39.93 ms)`** (**`+4.12% / +6.30%`**).
- **Deep-Review P0 / P1 / P2 Safety & Correctness Hardening**:
  - **CUDA UAF & Default-Alignment Fixes ([`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/patch_indexer_v070.py`](verification/patch_indexer_v070.py))**: Bound `row_starts_c`/`row_ends_c`/`lens_c` locals across all 3 `mqa_logits` wrappers to eliminate dangling `.contiguous().data_ptr()` temporaries; flipped `VLLM_DSV41_INDEXER_FUSED_BLKMAX` code default to `"0"` and stripped the orphaned `V060` END marker; fixed `block_max_out` CuTe alignment `16 → 4` and added `block_size > 0` guard. Expanded GPU-0 verification adds mixed-request `group=6` (`same_req=0` + `req=-1`, `max_abs=0.0`) & extreme UE8M0 `[0,1,127,128,253,254]` bit-exact tests (`152/152` CPU PASS; `1.25×` @ 120K / `1.29×` @ 256K decode, `1.08×` @ 256K prefill).
  - **MoE Kernel & Patcher Hardening ([`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`overlays/marlin_moe.py`](overlays/marlin_moe.py), [`verification/patch_track_b_v2.py`](verification/patch_track_b_v2.py), [`verification/bench_bf16tc_occ.py`](verification/bench_bf16tc_occ.py))**: Pre-`cudaMemsetAsync` `uintptr_t` byte-range overlap guards in `REDUCE_MODE=1/2` (GPU-0 verified `rc1=-1`, `Mid` untouched, `rc2=-1`) + Python `_ob_overlaps`; safe `_h_env_int` parsing (`MID_MIN_M <= 0` cleanly disables Mid-M); `_custom_ops.moe_sum` 3-arg fix; capture-time no-poison & `with torch.cuda.device(dev):`; removed 4 KiB unused smem in `sm80_align_hybrid_tp4_kernel` (`8208 → 4112 B`); true Cold-L2 `--mid-m-bench` with native align included confirms **`1.05×–1.09×`** at `M=80..112` (`243/243` bench + `157/157` patcher CPU PASS).
  - **Coalesced Track 1 (`VLLM_HIER_V9_INT6_FD=0`, [`verification/patch_hier_v9_fd.py`](verification/patch_hier_v9_fd.py), [`verification/verify_hier_v9_fd.py`](verification/verify_hier_v9_fd.py))**: Staging each 208B superblock in `__shared__ uint4 s_tx_pk[10][13]` for 13-lane coalesced `st_cg_16` + `spin_eq` backoff (`0 B spill`) cut 4-GPU `M=192` latency **1.90×** (`221.32 → 116.78 µs`). Because it still only edges half-duplex by `1.004× / 1.013×` (`-1.51 µs`) at `M=160/192` while trailing `0.944×–0.976×` at `M=48..128`, it remains honestly OFF in production.
  - **Out-of-the-Box Verifiers & Async Cold-L2 Sweep**: `verify_hier_v9_ext.py` and `verify_v060_ttft_indexer.py` (`116/116`) now pass directly against `overlays/`; `verify_dense_wide_m192.py` (`4,981` CPU checks) queues async Cold-L2 flushes before CUDA events and gates table export with `--min-speedup 1.03`.

### Retained `v0.7.0` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.7.1` builds seamlessly on top of:

- **`v0.7.0` Operator Tracks**: Bit-exact vectorized `BF16x2` Indexer `MqaLogits` (`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`, `1.20–1.29×` decode & `1.07–1.08×` prefill) + Mid-M (`M=80..127`) Hybrid TP=4 MoE (`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`), with four negative tracks (`HierNv12 v9 FD`, `FUSED_BLKMAX`, `S=1` Wide Dense MXFP8, and `w2_reduce`) verified zero-spill and gated OFF.
- **`v0.6.0 / v0.6.1` Hybrid MoE, Dense Sweep, LMCache SC & HostKV Hardening**: Hybrid TP=4 MoE (`sm80_align_hybrid_tp4`), 170HX-swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`3.67×–6.10×`), zero-VRAM `hier_ag_h1_4` (`1.81×–1.92×`), varlen grouped `paged_mqa_logits` (`2.48×`), LMCache local-covered lookup & `end_session` short-circuit (`-14% to -34%` warm TTFT), `17.6 µs` `nv12_island_barrier`, `-200 MiB/GPU` `model.py` Engram early-free, explicit `VLLM_DSV41_COST_MS_FUSED=tp4`, and `v0.6.1`'s `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` hotfix (local NUMA-mirrored `hisparse_gather_compact` eliminating upstream `hisparse_resolve_residency` cross-GPU LRU non-determinism).
- **`v0.5.0` Prefill & Zero-Sync Foundation**: `HierNv12 H2_INT6` 6-bit packed prefill AllReduce (`-23.5%` cross-socket DMA, `1.16–1.18×` vs `H2_INT8`, `bd == 0`), HostKV 1-warp zero-miss early-exit + zero-sync prefill `sm80_prefill_gather_nv12_split_dev`, hybrid-occupancy `BM=64 w2` (`4 CTAs/SM`, `0 B spill`), and `VLLM_OPT_DENSE_HDLAB_SEL=0` / `VLLM_DSV41_SPARSE_MLA_HEAD32=0`.
- **`v0.4.0` & `v0.3.0` Core**: Dual-NV12 NUMA-mirrored HostKV offload (`5.28 GiB/island`, **`3,459,085–7,643,462` active KV**), 5-kernel certified IEEE-754 TP-local `top_p/top_k` async sampling + Track E `T > 0` prob-sample & chunked AG, `HierNv12 v9` packed `INT6` decode AR, dynamic YOCO skip-tail, in-place Engram (`-160 MiB/GPU`), shared `INT8-g128` Marlin `lm_head`, piecewise prefill CUDA graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.7.1 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.7.1` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.7.1 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`3.46M–7.64M` active KV, `HOST_KV_NVLINK_DECODE=0` safe local decode), `MQA_FAST_DECODE=1`, 40-layer deferred-finalize `HYBRID_MOE=1` (`MIN_M=128`, `MID_MIN_M=80`), `ar_dtype=int6`, `H2_INT6=1`, `TP4_KSPLIT_NOBAR=1`, `AG_H1=1`, `LMCACHE_SKIP_LOCAL=1`, `COST_MS_FUSED=tp4`, `running=0->0, ext_fin=0` zero-interference runs. All `v0.7.1` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v071-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v071-track-e-steady.jsonl), [`benchmarks/results/tp4-270w-1214-v071-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v071-longctx-120k.jsonl), and [`benchmarks/results/tp4-270w-1214-v071-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v071-prefill-exact.json).

### 1. Short-Context Decode (`v0.7.1`, `NVLINK_DECODE=0`, `max_tokens=256`, `r0=0, r1=0, ext_fin=0`) — `9/9` `C=32` All-Time Highs

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`T=1.0, p=0.95`) | Key Highlights vs `v0.7.0` (`max_tok=500`)* |
|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `605.3` (`9.60 ms`) | `589.6` (`9.86 ms`) | 5.82 | Step flat (`+0.01 ms`); `T=1,p=1`: `596.7 (9.74 ms)` |
| **`counting`** | 8 | **`2,624.9` (`17.36 ms`)** | `2,484.6` (`18.33 ms`) | 5.82 | **`+2.96%` (`-0.91 ms`)** @ `T=0`; `T=1,p=1`: `2,543.8 (17.93 ms)` |
| **`counting`** | **32** | **`4,657.6` (`40.59 / med 38.22 ms`)** | **`4,606.5` (`39.19 / med 39.26 ms`)** | 5.72 | **`+8.76%` (`T=0`) / `+7.99%` (`-4.34 ms`, sub-40 ms!) @ `p=0.95`**; `T=1,p=1`: **`4,637.3 (+7.13%)`** |
| **`code`** | 1 | `427.6` (`9.98 ms`) | **`418.0` (`10.21 ms`)** | 4.27 | **`+3.75%`** @ `p=0.95`; `T=1,p=1`: `376.1 (10.16 ms)` |
| **`code`** | 8 | `1,566.6` (**`20.81 ms`**) | `1,281.3` (`22.96 ms`) | 3.70 | Step latency **`-0.43 ms`** @ `T=0`, **`-0.58 ms`** @ `T=1,p=1` (`1,268.5 / 23.01 ms`)* |
| **`code`** | **32** | **`3,086.5` (`42.62 ms`)** | **`2,637.7` (`47.16 ms`)** | 3.90 | **`+3.15%` (`-6.33 ms`)** @ `T=0`, **`+4.15%` (`-6.13 ms`)** @ `p=0.95`; `T=1,p=1`: **`2,524.5 (-4.08 ms)`** |
| **`prose`** | 1 | `264.1` (`10.31 / med 9.61 ms`) | **`272.6` (`9.77 ms`)** | 2.67 | **`+9.30%`** @ `p=0.95`; `T=1,p=1`: **`255.7 (+1.67%, 9.62 ms)`** |
| **`prose`** | 8 | **`1,043.4` (`20.23 ms`)** | **`984.8` (`20.12 ms`)** | 2.49 | **`+3.32%`** @ `T=0`, **`+7.65%` (`-1.37 ms`)** @ `p=0.95`; `T=1,p=1`: **`986.9 (+8.83% / -1.75 ms)`** |
| **`prose`** | **32** | **`2,215.1` (`35.35 / med 32.46 ms`)** | **`2,033.3` (`36.80 / med 35.19 ms`)** | 2.34 | **`+13.36%`** @ `T=0`, **`+12.36%` (`-3.23 ms`)** @ `p=0.95`; `T=1,p=1`: **`1,938.8 (+7.61% / -2.14 ms)`** |

*\*Note: `v0.7.1` short-decode ran `max_tokens=256` (vs `v0.7.0` `max_tokens=500`), so `code` `C=1/C=8` spent a higher share in the lower-acceptance opening (`est_acc 3.66–4.11` vs `4.01–4.52`); `C=8` step latency improved across all 3 modes (`-0.08 to -0.58 ms`), and `C=32` swept **`9/9`** in both tok/s and step latency.*

### 2. 120K Pure Concurrent Decode (`32 × 119.2K = 3.81M` Unique Prefixes, `99.7–99.8%` Hit, `max_tokens=500`, `run0=0.0`, `0` Preemptions) — `6/6` `C=32` All-Time Highs

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | **Warm TTFT (s)** | `est_acc` | **Δ vs `v0.7.0` / `v0.6.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | 520.3 | 520.3 | `11.29 / 11.00` | `0.85` | 5.88 | `-2.25%` / `-0.71%` |
| **`code`** | 1 | `T=1.0, p=0.95` | 296.5 | 296.5 | **`10.47 / 10.44`** | `0.71` | 3.11 | `-7.52%` (**`-0.21 ms`**) / **`+8.41%`** |
| **`prose`** | 1 | `T=1.0, p=0.95` | 248.2 | 248.2 | `10.83 / 10.89` | `0.78` | 2.69 | `-6.34%` (`-0.08 ms`) / **`+11.10%`** |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,175.0** | **271.9** | **`21.40 / 21.37`** | `1.75` | 5.88 | **`+1.73%` (`-0.37 ms`)** / **`+0.84%`** |
| **`code`** | 8 | `T=1.0, p=0.95` | 1,034.2 | 129.3 | `24.12 / 22.57` | `1.82` | 3.13 | `-3.02%` (**`-0.66 ms`**) / `-3.08%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | 822.1 | 102.8 | `23.77 / 23.33` | `1.75` | 2.45 | `-2.87%` (`-0.25 ms`) / **`+1.54%`** |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **3,746.3** | **117.1** | **`50.14 / 48.93`** | `5.56` | 5.95 | **`+5.93%` (`-2.39 ms`)** / **`+4.74%`** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,747.4** | **117.1** | **`49.54 / 49.54`** | `5.50` | 5.90 | **`+6.83%` (`-3.42 ms`, sub-50 ms!)** / **`+5.82%`** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | **2,179.1** | **68.1** | **`46.11 / 39.13`** | `5.37` | 3.16 | **`+6.87%` (`-5.86 ms`)** / **`+5.98%`** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **2,042.8** | **63.8** | `50.23 / 57.03` | `5.32` | 3.22 | **`+4.68%` (`-0.64 ms`)** / **`+6.72%`** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,728.5** | **54.0** | `51.13 / 56.34` | `5.84` | 2.77 | **`+4.12%`** / **`+8.41%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,713.5** | **53.5** | **`43.15 / 39.93`** | `5.50` | 2.33 | **`+6.30%`** / **`+6.67%`** |

### 3. Cold Prefill (`cached_tokens=0`, `running=0->0`, `HostKV=1`)

Prefill kernels (`M >= 193`) are unchanged between `v0.7.0` and `v0.7.1` (only P0-3 `.contiguous()` local binding in `mqa_logits.py`). Cool post-boot `v0.7.x` peak holds at **`14,980.2 / 14,540.0 / 13,802.1 / 12,432.3 tok/s`** (`32K–256K`); the `v0.7.1` post-decode warm zero-interference pass (`tp4-270w-1214-v071-prefill-exact.json`) is also listed honestly below:

| Workload | Prompt Tokens | `v0.5.0` | `v0.6.0` (`hyb1`, warm) | **`v0.7.0` Cool Peak** | **`v0.7.1` Post-Decode Warm** | **Cool Peak vs `v0.6.0 hyb1`** |
|---|---:|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,424 | 14,925.9 | 14,811.8 | **14,980.2 (`2.965 s`)** | `14,092.0` (`3.152 s`) | **+1.14%** |
| **64K Cold** (`c=1`) | 86,280 | 14,260.6 | 14,122.5 | **14,540.0 (`5.934 s`)** | `13,726.5` (`6.286 s`) | **+2.96%** |
| **128K Cold** (`c=1`) | 172,521 | 13,396.3 | 13,496.5 | **13,802.1 (`12.499 s`)** | `13,273.1` (`12.998 s`) | **+2.26%** |
| **256K Cold** (`c=1`) | 332,539 | 11,858.2 | 12,135.9 | **12,432.3 (`26.748 s`)** | `12,131.7` (`27.411 s`) | **+2.44%** (`+4.84%` vs `v0.5.0`) |
| **32 × 120K Prime** (`wave=4`) | 3,842,528 | 14,069.2 | 13,928.0 | **14,023.1 (`274.0 s`)** | *(same prefill stack)* | **+0.68%** (`0` preempts) |

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All **64/64** compiled custom SM80 stack kernels (**50 active** + **14 env-gated off**: HostKV `hisparse_gather_nv12_split` 1 + `C fp4` 2 + `Track #5a flat_int6` 2 + `Track 4A w2_reduce` 9; HostKV = `10 __global__ / 11 ptxas instantiations`) PLUS **10** standalone verified negative-track kernels (`coalesced Track 1 v9 FD` 2 + `Track 3 dense wide` 8) = **`74/74` verified `0 bytes stack frame / 0 bytes spill`** via `ptxas -v`.
- **Automated Verification Suites**: All **15 standalone host CPU selftests** PASS out of the box (`verify_indexer_v070.py` **`152/152`**, `bench_bf16tc_occ.py` **`243/243`**, `patch_tp4_hybrid_moe.py` **`157/157`**, `verify_dense_wide_m192.py` **`4,981`**, `verify_hier_v9_fd.py` **`78 static + 10 patcher + 12 tile`**, `verify_hier_v9_ext.py` **`65 static + 10 patcher + 36 ag_h1 + 4 flat_int6`**, `verify_v060_ttft_indexer.py` **`116/116`**, `verify_host_kv_overlay.py` **`59/59`**, `verify_hostkv_sm80.py` **`13/13`**, `verify_h2_int6.py`, `sweep_dense_ksplit.py` **`16/16`**, `patch_dense_tp4_ksplit.py` **`28/28`**, `verify_track_e_topp.py` **`32/32`**, `verify_track_e_prob_sample.py` **`119/119`**, `stress_32way_longctx.py` **`4/4`**) + `test_yoco_skip_tail.py` **`6/6`** *(runs inside container `vllm` runtime)* + GPU-0 deferred-finalize hybrid, overlap-guard, cold-L2 mid-M, mixed-req/extreme-UE8M0 indexer, and 4-GPU coalesced FD suites PASS.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS** (Think+Math `T=1.0`, Parallel 3-Tool Calling & Multi-Turn Synthesis, Structured JSON, Native Vision `carrots.jpeg` w/ ViT offload, 147K Cold Needle, 147K Warm Reuse **`1.00 s / 99.6%`**, Seeded `T=1.0` `exact_match=True`).
- **Hardware Health**: Post-boot idle free VRAM **`1,085–1,157 MiB/GPU`** (`Graph capturing`: `1.34–1.36 GiB`, `+40 MiB` for 40-layer deferred hybrid graphs), post-`333K + 2×(32×120K)` stress free VRAM **`465–537 MiB/GPU`** (**`+92 MiB/GPU`** vs `v0.7.0`), **`0` OOM**, **`0` `expandable_segments` warnings**, **`0` sticky NV12 flags**, **`0` LMCache `Session not found` warnings**, **`0` Xid**, **`0` preemptions**, **`48/48` NVLink active** (`+2` link-0 recovery increments over a 1.3h multi-restart + stress maintenance window, `0` drops), `270.00 W` PL unchanged.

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

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.7.1 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run all 15 standalone host CPU selftests (zero GPU required)
python3 verification/verify_indexer_v070.py --cpu-selftest
python3 verification/verify_hier_v9_fd.py --cpu-selftest
python3 verification/verify_dense_wide_m192.py --cpu-selftest
python3 verification/bench_bf16tc_occ.py --cpu-selftest
python3 verification/patch_tp4_hybrid_moe.py --cpu-selftest
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_h2_int6.py --cpu-selftest
python3 verification/verify_hier_v9_ext.py --cpu-selftest
python3 verification/verify_v060_ttft_indexer.py --cpu-selftest
python3 verification/sweep_dense_ksplit.py --cpu-selftest
python3 verification/patch_dense_tp4_ksplit.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.7.1 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.7.1)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs (v0.7.1)
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev/island_barrier (10 __global__ / 11 ptxas)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy BF16-TC MoE + sm80_align_hybrid_tp4 + guarded w2 reduce (22 zero-spill kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 24 read-only Python overlays
│   ├── dsv4_mxfp4_decode.py               # 40L deferred-finalize + Mid-M Hybrid TP=4 MoE (M=80..192, skip-align + fail-closed dec2)
│   ├── dsv41_dense_mxfp8.py               # Track #2 170HX-swept TP=4 KSPLIT_NOBAR & ksplit_nobarrier_split tables
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 prefill split + local decode + zero-sync gather_dev + island barrier
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 (int8/int6/fp4) + H2_INT6 + Track #3 ag_h1 + RS/AG-INT8
│   ├── ampere_indexer.py / mqa_logits.py  # Bit-exact BF16x2 MXFP4 decode + UAF-safe contiguous locals + varlen group + C=1 shard + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache local-covered lookup & end_session short-circuit + L2 cap
│   ├── model.py                           # Early free of dead mhc_post_tilelang tensors before engram (-200 MiB/GPU peak) + shared INT8 head
│   ├── model_runner.py / model_state.py   # Certified TP-local top_p/top_k async + prob_sample + dynamic YOCO skip-tail
│   ├── engram.py / dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.7.1 production .env template
│   ├── start-tp4.sh                       # One-command launcher (24 overlays + 4 built .so + 120 GiB L2 cap)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # v0.7.1 hardened Indexer/HybridMoE/HierFD/DenseWide + HostKV/top_p/YOCO/H2_INT6/Track A-E suites
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode + warm TTFT benchmark
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark
│   └── results/                           # summary.json + committed v0.3.0 – v0.7.1 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.7.1 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Engineering Notes & Physical 270 W Ceilings

Full details, VRAM ledgers, and negative experiments are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **Why Unlocking Deferred-Finalize Backbone Hybrid MoE (`mul_topk_weights_in_gemm2=False`) Jumped `C=32` by `+4.1%–+13.4%`**: In `v0.6.0–v0.7.0`, `DeferringMarlinExperts.apply()` passed `mul_topk_weights_in_gemm2=False` across all 40 backbone `E=384` layers at `M <= 192` so `HierNv12 v9` fuses router-weight scaling + `moe_sum` + `shared_add`, unintentionally bypassing the Hybrid TP=4 MoE gate on all 40 backbone layers. Wiring unweighted W2 support + `will_use_hybrid()` skip-align inside CUDA Graph pushes short `C=32` sub-40 ms (`39.19 ms` counting @ `p=0.95`) and 120K `C=32` sub-50 ms (`49.54 ms` counting @ `p=0.95`).
- **Why `VLLM_DSV41_COST_MS_FUSED=tp4` Must Stay Explicit (Neither `tp4_nv12` Nor `0`)**: Setting `VLLM_DSV41_COST_MS_FUSED=0` overrides `VLLM_DSV41_OPT_PROFILE=auto` down to single-GPU `COST_MS_BASE` (`-11.6%` on `prose C=32`), while flatter `tp4_nv12` over-drafts `prose C=32` (`-4.5%`). Explicit `tp4` keeps `prose C=32` locked to uniform `k=2` full graphs (`35.35–36.97 ms` in `v0.7.1`).
- **Physical `270 W` Ceilings**: At `4096`-token chunks on 4× Broadwell-EP PCIe Gen3 CMP 170HX, cold prefill saturates `270 W` TDP (`14.5–15.0K tok/s` @ `32K–64K`, `12.4K tok/s` @ `256K` cool), while `C=32` decode reaches **`4,658 tok/s` (`39.19 ms` @ `p=0.95`)** short and **`3,747 tok/s` (`49.54 ms`)** at 120K within the 384-expert MXFP4 HBM2e + 80× cross-island `INT6` AR roofline.

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
