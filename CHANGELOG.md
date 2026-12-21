# Changelog

All notable changes to this project are documented in this file.

## [v0.8.0] — 2026-12-21

### Added — Four Source-Verified Tracks (Break-5K `C=32` Decode & `15K` Cold Prefill)
- **Track 1 — `defer_coeff` Anti-Overlap Bug Fix (`VLLM_OPT_DEFER_COEFF_FIX=1`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - Fires `fire_pending_mhc_coeff(hidden_states.device)` at the top of `try_run()` (idempotent with `fgta`, CUDA-graph safe), fixing a latent serialization bug where `CoefficientsMmaBf16` (`mhc_stream`) never overlapped MoE on all 40 backbone layers (`M = 49..192`) and 3 DSpark layers (`M = 9..192`).
  - GPU-0 verified **`1.97×` concurrent overlap** (`7.207 vs 14.163 ms`, `order_fired_before_moe=True`, `coeff_runs=1`).
- **Track 2 — Dual-NV12 Engram Lossless 5× BW Cut + 2D `embed` AG (`VLLM_DSV41_ENGRAM_HIER_SHARDED=1`, `MIN_M=48`, `V_BCAST_MODE=hier_bf16`, `V_EXACT_BF16=1`, [`overlays/model.py`](overlays/model.py), [`overlays/engram.py`](overlays/engram.py), [`verification/patch_v080_engram_nv12.py`](verification/patch_v080_engram_nv12.py), [`verification/verify_v080_engram_nv12.py`](verification/verify_v080_engram_nv12.py))**:
  - Unlocks upstream's lossless `_post_wkv_sharded` path on Dual-NV12 TP=4 without requiring full-mesh Lamport P2P: flattens 3D `[M, 6, 256]` `embed` → 2D `[M, 1536]` to hit `HierNv12` AG (`1.26×–1.37×`, `M=4096: 3,617.3 → 2,638.6 µs`), reduces only `[M, 8]` FP32 `stats` via exact FP32 AR, and distributes only `V` (`[M, 5120]` BF16, `1/5` of `wkv`) via exact-BF16 `HierNv12` (`use_int8=False`), cutting `wkv` collective bytes **5×** (`400 → 80 MiB/chunk` prefill, `18.75 → 3.75 MiB/step` `C=32` decode) and eliminating the **`200 MiB/GPU`** full-`wkv` AG buffer (on top of `160 MiB/GPU` in-place `_post_wkv_sharded`).
  - 4-GPU verified bit-exact (**`max_abs = 0.0`, `bd = 0`**, CUDA Graph `10×` replay `max_abs = 0.0`): **`3.21×–5.06×`** on `wkv` (`M=48: 224.7 → 70.1 µs`, `M=96: 405.9 → 110.2 µs`, `M=192: 746.2 → 181.3 µs` [`-1.13 ms/step` across 2L], `M=4096: 14,419.3 → 2,851.9 µs` [**`-23.13 ms/chunk`** across 2L]), strictly beating `nccl_bcast` (`1.54×–3.32×`) at every `M`.
- **Track 3 — Zero-Spill Coalesced `13×uint4` `HierNv12 v9` INT6 Collective (`VLLM_HIER_V9_INT6_COALESCED=1`, `T2=0`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_v080_hier_v9_coalesced.py`](verification/patch_v080_hier_v9_coalesced.py), [`verification/verify_v080_hier_v9_coalesced.py`](verification/verify_v080_hier_v9_coalesced.py))**:
  - Adds 4 zero-spill SM80 entry kernels (`hier_v9_h1_int6_coal_post_collapse<0/1>` [2 active] + `hier_v9_h1_int6_t2_post_collapse<0/1>` [2 env-gated off], all `96` regs, **`0 B stack / 0 B spill`** via `ptxas -v`, `coal`: `4,256 B` SMEM, `t2`: `19,624 B` SMEM via bank-conflict-free `s_qsave[3][640]`), replacing fragmented `st_cg_4`/`st_cg_8` TX and `uint2`+`__half` RX in the `80×/step` decode AR with SMEM-staged 13-lane `st_cg_16` TX and L1-cached `uint4` RX.
  - 4-GPU verified bit-exact vs legacy (`max_diff = 0.0`, `bd = 0`, `M ∈ {7..192}` + `|v|=1e8` finite + `40×` stagger + `40×` CUDA Graph replay). 3-way A/B confirms **`int6_coal` beats legacy at every `M=16..192`** (`1.015×–1.065×`, `M=160: 102.74 → 96.49 µs`, `M=192: 117.20 → 111.71 µs`), while `int6_t2` trails `coal` (`101.71 / 116.73 µs`) due to the extra host-flag roundtrip → enabled `COALESCED=1`, kept `T2=0`.
- **Track 4 — Cold-L2 Hybrid MoE `THRESH=6` + `COLD_W13_CFG=c11`, Prefill Asymmetric `M0=2560` + `SPLIT_MOE=0`, & `+3` Mixed-Spec Buckets ([`verification/patch_v080_prefill_m0.py`](verification/patch_v080_prefill_m0.py), [`verification/verify_v080_overlap_moe.py`](verification/verify_v080_overlap_moe.py))**:
  - Cold-L2 GPU-0 Hybrid MoE sweep (`BM=32, mul_tw=False`): sharp global optimum at **`THRESH=5..6` + `COLD_W13_CFG=c11`** (`E=384, M=192`: `0.863 ms` @ `th=6 c11` vs `0.959 ms` @ `v0.7.1 th=16 c13`, **`-96 µs/layer`**; `E=128` `c11` won `6/6` `M` points). Enabled `THRESH=6, MID_THRESH=6, E128_THRESH=6, COLD_W13_CFG=c11`.
  - Live Candidate A vs Candidate B A/B promoted **`VLLM_DSV41_PREFILL_AR_SPLIT_MOE=0` + `VLLM_DSV41_PREFILL_AR_M0=2560`** + 3 extra mixed-spec buckets (`112, 144, 176`, `+40 MiB` graph pool absorbed with `1,057–1,129 MiB/GPU` idle VRAM), winning all 4 cold prefill lengths and short/120K decode (slashing `120K code C=32 p=0.95` median step `57.03 → 39.24 ms`).

### Fixed — Independent Deep-Audit Hardening
- **Stacked `FD + coal` Safety (`patch_v080_hier_v9_coalesced.py`)**: Guarded `v9_coal_gate` with `not locals().get("_fd_active", False)` so stacking with `patch_hier_v9_fd.py` + `FD=1` never causes a 22/24-arg `TypeError`, and routed `fp4_moe` attention (`not finalize`) calls through coalesced INT6.
- **Engram Mode Authority & Graph Guard (`patch_v080_engram_nv12.py`, `verify_v080_engram_nv12.py`)**: Made `V_BCAST_MODE` authoritative over `V_EXACT_BF16` at `M <= 192`, guarded `nccl_bcast` against CUDA Graph capture (`not (v_buf.is_cuda and torch.cuda.is_current_stream_capturing())`), and extended Section 3 GPU Graph verification to capture `embed` `cc_all_gather` alongside `stats AR + V_exact`.
- **Log Hygiene & Patcher Hardening (`patch_v080_prefill_m0.py`, `patch_v080_hier_v9_coalesced.py`)**: Deduplicated `VLLM_DSV41_PREFILL_AR_M0` `info_once` on `m0` alone (eliminating per-tail-length log spam), fixed `--dry-run` on protected overlays, marker arrow validation, stale-marker `.replace()` no-ops, `H1_INT8_FD` stagger, and post-patch revert-before-test across all standalone CPU selftests.

### Benchmarks (`v0.8.0`, `DeepSeek-V4.1-Flash-1214`, `270W`, `NVLINK_DECODE=0`, `running=0->0, ext_fin=0`, `max_tokens=500`)
- **Short-Context Decode (`27` points, `v0.7.1` ran `max_tokens=256` vs matched `max_tokens=500` in `v0.7.0`/`v0.8.0` — Break-5K Milestone on `C=32`!)**:
  - `counting C=32`: **`5,039.4 (36.60 ms, +8.20% vs v0.7.1 / +17.68% vs v0.7.0)`** @ `T=0`, **`5,092.5 (36.60 ms, +9.82% / +17.65%)`** @ `T=1,p=1`, **`4,941.1 (37.38 ms, +7.26% / +15.83%)`** @ `T=1,p=0.95`.
  - `code C=32`: **`3,387.9 (42.33 ms, +9.77% / +13.22%)`** @ `T=0`, **`2,905.8 (46.77 ms, +15.10% / +17.72%)`** @ `T=1,p=1`, **`2,802.2 (47.79 ms, +6.24% / +10.65%)`** @ `T=1,p=0.95`.
  - `prose C=32`: **`2,135.9 (34.17 ms, -1.18 ms vs v0.7.1 / +9.30% vs v0.7.0)`** @ `T=0`, **`1,973.8 (35.70 ms, +1.81% / +9.55%)`** @ `T=1,p=1`, **`1,994.6 (36.83 ms, +10.22% vs v0.7.0)`** @ `T=1,p=0.95`.
  - `C=1/C=8`: `counting C=1 T=0` **`615.1 (9.55 ms)`**, `counting C=8 T=1,p=1` **`2,672.9 (17.43 ms, +5.08%)`**, `code C=8` **`1,707.0 / 1,468.3 / 1,454.4`** (`+8.96% to +15.75%` vs `v0.7.1`).
- **120K Pure Concurrent Decode (`32 × 119.9K = 3.84M` unique KV, `99.74–99.93%` hit, `max_tokens=500`, `0` preempts — Sub-47 ms `C=32`!)**:
  - `counting C=32`: **`3,960.5 (46.86 ms, +5.72% vs v0.7.1 / +11.99% vs v0.7.0)`** @ `T=0` *(peaked `4,020.4 tok/s` on initial post-prime pass)*, **`3,923.5 (47.23 ms, +4.70% / +11.85%)`** @ `T=1,p=0.95`.
  - `code C=32`: **`2,245.7 (46.16 / med 39.98 ms, +3.06% vs v0.7.1 / +10.13% vs v0.7.0)`** @ `T=0`, **`2,089.5 (45.53 / med 39.24 ms, +2.29% vs v0.7.1 [-4.70 ms] / +7.08% vs v0.7.0)`** @ `T=1,p=0.95`.
  - `prose C=32`: **`1,749.5 (50.03 ms, +1.21% / +5.39%)`** @ `T=0`, **`1,683.6 (42.12 / med 39.36 ms, -1.03 ms vs v0.7.1 / +4.45% vs v0.7.0)`** @ `T=1,p=0.95`.
  - `C=1/C=8`: `counting C=8` **`2,189.7 (21.21 ms)`**, `code C=8` **`1,086.1 (24.06 ms, +5.02%)`**, `counting C=1` **`529.1 (11.10 ms)`**, `code C=1` **`320.1 (10.62 ms, +7.96%)`**.
- **Exact Cold Prefill (`cached=0`, `running=0->0`, `ext_fin=0`, `v0.7.1` measured post-decode warm vs `v0.7.0` cool post-boot — Break-15K Milestone!)**:
  - `32K` (`44.4K`): **`15,090.35 tok/s`** (`2.9434 s`, **`+7.08%`** vs `v0.7.1` warm, **`+0.74%`** vs `v0.7.0` cool)
  - `64K` (`86.3K`): **`14,444.10 tok/s`** (`5.9736 s`, **`+5.23%`** vs `v0.7.1` warm, `-0.66%` vs `v0.7.0` cool)
  - `128K` (`172.5K`): **`13,866.13 tok/s`** (`12.4418 s`, **`+4.47%`** vs `v0.7.1` warm, **`+0.46%`** vs `v0.7.0` cool)
  - `256K` (`332.5K`): **`12,353.52 tok/s`** (`26.9186 s`, **`+1.83%`** vs `v0.7.1` warm, `-0.63%` vs `v0.7.0` cool)
- **Quality & Hardware Health**: **`8/8` live gates PASS on first run** (`147K` cold needle `10.93 s / 13,452 tok/s`, `147K` warm reuse `0.85 s / 99.6%`, seeded `T=1.0` `exact_match=True len=248`), **`68/68` compiled stack kernels (`50` active + `18` env-gated off) + `10` standalone verified = `78/78` `0 B stack / 0 B spill`**, post-boot idle free VRAM `1,057–1,129 MiB/GPU` (`Graph capturing`: `1.38–1.40 GiB`), post-3.84M-stress free VRAM `359–429 MiB/GPU`, `0` OOM, `0` sticky NV12, `0` Xids, `0` preemptions, `48/48` NVLink active (`270.00 W` PL unchanged).

## [v0.7.1] — 2026-12-21

### Unlocked — 40-Layer Deferred-Finalize Backbone Hybrid MoE (`+4.1% to +13.4%` Live `C=32`)
- **Deferred-Finalize Backbone Hybrid MoE Unlock ([`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - Root-caused why `v0.6.0–v0.7.0` Hybrid TP=4 MoE had never activated on the 40 backbone `E=384` layers at `M <= 192`: `DeferringMarlinExperts.apply()` invokes `fused_marlin_moe(..., mul_topk_weights_in_gemm2=False)` so `AllReduceMHC.finalize` (`HierNv12 v9`) fuses router-weight scaling + `moe_sum` + `shared_add` + `INT6` pack, while `OPT_TP4_HYBRID_MOE` previously required `mul_topk_weights_in_gemm2=True`.
  - Wired unweighted route-major support (`_h_tw_w2 = empty(0)`, `_h_mul_tw = 0, _h_tw_ptr = 0`) into `ops2.gemm` W2 and `opt_mxfp4_bf16tc_w2`, enabled `will_use_hybrid()` skip-align across all 40 backbone layers (`M=80..192`), logged per-`(E, mul_tw)` `ACTIVE` lines (`E=128 mul_tw=True`, `E=384 mul_tw=True`, `E=384 mul_tw=False` confirmed live on all 4 ranks), and added a fail-closed `_h_fallback_align` guard so declined hybrid calls always fall back to native `dec2` (never slow Marlin).
  - Verified on GPU-0 across `M=80..192` × `zipf/hot/cold/padded(-1)` × `mul_tw ∈ {False, True}` (`cos = 0.999996–0.999997`), fail-closed fallback PASS, and CUDA Graph capture + 10× replay PASS (`cos = 0.999998`).

### Fixed — Deep-Review P0 / P1 / P2 Hardening
- **P0-1 (`patch_tp4_hybrid_moe.py`, `overlays/dsv4_mxfp4_decode.py`)**: Safe `_h_env_int` parsing (`VLLM_OPT_TP4_HYBRID_MID_MIN_M <= 0` cleanly disables Mid-M instead of clamping to `0`), `fsum` calls `_custom_ops.moe_sum` (3-arg), capture-time no-poison on `_opt_tp4_hybrid_lib`, `with torch.cuda.device(dev):`, `_h_part = torch.empty(1)` for `ks <= 1`, `OPT_BF16TC_MOE_LIB` fallback env (`157/157` CPU selftest PASS).
- **P0-2 (`kernels/mxfp4_bf16tc_sm80.cu`, `overlays/marlin_moe.py`, `verification/patch_track_b_v2.py`)**: Added pre-`cudaMemsetAsync` `uintptr_t` byte-range `ranges_overlap` guards in `REDUCE_MODE=1/2` (GPU-0 verified `rc1=-1`, `Mid` untouched, `rc2=-1`) + Python `_ob_overlaps`; added SM80 capability check, `_dir_failed` init caching, `moe_sum is ops.moe_sum` 2-arg branch, and removed 4 KiB unused `s_off_sm`/`s_off_lg` from `sm80_align_hybrid_tp4_kernel` (`8208 → 4112 B` smem; **22/22 `0 B stack / 0 B spill`**).
- **P0-3 & P0-4 (`overlays/mqa_logits.py`, `overlays/ampere_indexer.py`, `verification/patch_indexer_v070.py`)**: Bound `row_starts_c`/`row_ends_c`/`lens_c` locals across all 3 `mqa_logits` wrappers to eliminate CUDA UAF dangling `.contiguous().data_ptr()` temporaries; flipped `VLLM_DSV41_INDEXER_FUSED_BLKMAX` code default `"1" → "0"` and idempotently stripped the orphaned `V060 END` marker; changed `block_max_out` CuTe alignment `16 → 4` and guarded `block_size > 0`. Expanded `verify_indexer_v070.py` (`152/152` CPU PASS) with GPU-0 mixed-request `group=6` (`same_req=0` + `req=-1`, `max_abs=0.0`) & extreme UE8M0 `[0,1,127,128,253,254]` bit-exact tests (`1.25×` @ 120K / `1.29×` @ 256K decode, `1.08×` @ 256K prefill).
- **P0-5 & P1-3/P1-4 (`verify_hier_v9_ext.py`, `verify_v060_ttft_indexer.py`, `verify_dense_wide_m192.py`, `bench_bf16tc_occ.py`, `stress_32way_longctx.py`)**: All 15 standalone host CPU selftests now PASS out of the box against `overlays/` (`verify_v060_ttft_indexer.py` `116/116`, `verify_dense_wide_m192.py` `4,981` with async Cold-L2 flush + `--min-speedup 1.03` gate, `bench_bf16tc_occ.py` `243/243` with true Cold-L2 `--mid-m-bench` including native align confirming `M=80: 1.09×`, `M=96: 1.05×`, `M=112: 1.09×`, `stress_32way_longctx.py` portable tempdir).
- **P1-2 Coalesced Track 1 (`VLLM_HIER_V9_INT6_FD=0`, `verification/patch_hier_v9_fd.py`, `verification/verify_hier_v9_fd.py`)**: Staged each 208B superblock in `__shared__ uint4 s_tx_pk[10][13]` for 13-lane coalesced `st_cg_16` + `spin_eq` backoff (`0 B spill`, `96/95` regs, `2,192 B` smem), cutting 4-GPU `M=192` latency **1.90×** (`221.32 → 116.78 µs`, Tier-1/Tier-2/40× stagger/40× Graph PASS, `bd=0`, `cos >= 0.99986`). Still edges half-duplex only `1.004× / 1.013×` (`-1.51 µs`) at `M=160/192` while trailing `0.944×–0.976×` at `M=48..128` — honestly kept OFF.
- **P2 Accounting & Ops Hygiene**: Corrected kernel accounting to **`64/64` stack kernels (`50` active + `14` env-gated off** — including `v0.6.1`-disabled HostKV `hisparse_gather_nv12_split` — HostKV = `10 __global__ / 11 ptxas instantiations`) + `10` standalone verified = **`74/74` `0 B stack / 0 B spill`**; updated `ops/start-tp4.sh` banner, `ops/env.example`, and all 4 SVGs to `v0.7.1`.

### Benchmarks (`v0.7.1`, `DeepSeek-V4.1-Flash-1214`, `270W`, `NVLINK_DECODE=0`, `running=0->0, ext_fin=0`)
- **Short-Context Decode (`max_tokens=256`, `9/9` `C=32` all-time highs vs `v0.7.0`)**:
  - `counting C=32`: **`4,657.6 (40.59 / med 38.22 ms, +8.76%)`** @ `T=0`, **`4,637.3 (+7.13%)`** @ `T=1,p=1`, **`4,606.5 (39.19 / med 39.26 ms, +7.99% / -4.34 ms — sub-40 ms!)`** @ `T=1,p=0.95`.
  - `code C=32`: **`3,086.5 (42.62 ms, +3.15% / -6.33 ms)`** @ `T=0`, **`2,524.5 (49.39 ms, -4.08 ms)`** @ `T=1,p=1`, **`2,637.7 (47.16 ms, +4.15% / -6.13 ms)`** @ `T=1,p=0.95`.
  - `prose C=32`: **`2,215.1 (35.35 / med 32.46 ms, +13.36%)`** @ `T=0`, **`1,938.8 (36.97 ms, +7.61% / -2.14 ms)`** @ `T=1,p=1`, **`2,033.3 (36.80 / med 35.19 ms, +12.36% / -3.23 ms)`** @ `T=1,p=0.95`.
  - `C=8`: `counting T=0` **`2,624.9 (17.36 ms, +2.96% / -0.91 ms)`**, `prose` **`1,043.4 / 986.9 / 984.8 tok/s`** (`+3.32% to +8.83%`).
- **120K Pure Concurrent Decode (`32 × 119.2K = 3.81M` unique KV, `99.7–99.8%` hit, `max_tokens=500`, `0` preempts — `6/6` `C=32` all-time highs)**:
  - `counting C=32`: **`3,746.3 (50.14 / med 48.93 ms, +5.93%)`** @ `T=0`, **`3,747.4 (49.54 ms, +6.83% / -3.42 ms — sub-50 ms!)`** @ `T=1,p=0.95`.
  - `code C=32`: **`2,179.1 (46.11 / med 39.13 ms, +6.87% / -5.86 ms)`** @ `T=0`, **`2,042.8 (50.23 ms, +4.68%)`** @ `T=1,p=0.95`.
  - `prose C=32`: **`1,728.5 (51.13 ms, +4.12%)`** @ `T=0`, **`1,713.5 (43.15 / med 39.93 ms, +6.30%)`** @ `T=1,p=0.95`.
  - `counting C=8`: **`2,175.0 (21.40 ms, +1.73%)`**; `code C=1`: **`10.47 ms`** (sub-10.5 ms step record).
- **Cold Prefill (`M >= 193` unchanged from `v0.7.0`)**: Cool post-boot peak holds **`14,980.2 / 14,540.0 / 13,802.1 / 12,432.3 tok/s`**; post-decode warm zero-interference `v0.7.1` pass measured `14,092.0 / 13,726.5 / 13,273.1 / 12,131.7 tok/s`.
- **Quality & Hardware Health**: **`8/8` live gates PASS** (147K warm reuse `1.00 s / 99.6%`, seeded `T=1.0` `exact_match=True`), idle free VRAM `1,085–1,157 MiB/GPU`, post-`333K + 2×(32×120K)` stress free VRAM **`465–537 MiB/GPU`** (`+92 MiB/GPU` vs `v0.7.0`), `0` OOM, `0` sticky NV12, `0` LMCache warnings, `0` Xids, `0` preemptions, `48/48` NVLink active (`+2` link-0 recovery increments over 1.3h multi-restart + stress maintenance window, `0` drops).

## [v0.7.0] — 2026-12-21

### Added (Strictly Positive Tracks Deployed Live)
- **Track 2A — Bit-Exact Vectorized `BF16x2` Indexer `MqaLogits` (`VLLM_DSV41_MQA_FAST_DECODE=1`, [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/patch_indexer_v070.py`](verification/patch_indexer_v070.py), [`verification/verify_indexer_v070.py`](verification/verify_indexer_v070.py))**:
  - Replaces scalar MXFP4 key decode and per-key page table lookup in `mqa_logits.py` with exact vectorized `BF16x2` conversion (`e2m1x2_bf16`, `ue8m0_bf16x2`), batched `issue_u32`/`issue_s32` prefetch, and hoisted single-page tile lookup for `block_size % 64 == 0`.
  - Verified **`137/137` CPU selftest PASS** and **100% GPU-0 bit-exact (`max_abs = 0.0`)** across `bs=32/64/128`, `group=1/6`, `120K/256K`, ragged prefill, `candidate_mqa_logits`, and CUDA Graph capture/replay.
  - GPU-0 2×2 ablation: Decode `120K` (`rows=48, group=6`) `0.682 → 0.569 ms/L` (**`-16.6%` / `1.20×`**), Decode `256K` `1.411 → 1.114 ms/L` (**`-21.0%` / `1.27×`**), Prefill `120K` (`rows=64`) `1.073 → 0.996 ms` (**`-7.2%` / `1.08×`**), Prefill `256K` `2.118 → 1.977 ms` (**`-6.7%` / `1.07×`**).
- **Track 4B — Mid-M (`M=80..127`) Hybrid TP=4 Split-Hot/Cold MoE (`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`, `MID_BM=32`, `MID_THRESH=8`, `VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M=128`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - Extends Hybrid TP=4 MoE (`dec2` cold + concurrent zero-spill `BF16-TC BM=32` hot) into `M=80..127` (`prose C=32` runs at `M=96`, mixed `code C=32` hits `M=80..112`).
  - GPU-0 cold-L2 sweep (`bench_bf16tc_occ.py --mid-m-bench`): `M=48` (`0.97×`) / `M=64` (`0.96×`) stay native `c1`; **`M=80`** wins `0.516 → 0.498 ms` (`1.04×`, `-0.38 ms/step`), **`M=96`** wins `0.572 → 0.563 ms` (`1.02×`, `-0.19 ms/step`), **`M=112`** wins `0.692 → 0.593 ms` (**`1.17×`**, `-2.08 ms/step`). Confirmed native `c1` beats `c13` for all `M <= 112` (`W13_C13_MIN_M=128`).

### Honest Negatives Tested, Verified Zero-Spill & Kept OFF (Env-Gated, 0 Live Overhead)
- **Track 1 — `HierNv12 v9` Warp-Specialized Full-Duplex PCIe `INT6` (`VLLM_HIER_V9_INT6_FD=0`, [`verification/patch_hier_v9_fd.py`](verification/patch_hier_v9_fd.py), [`verification/verify_hier_v9_fd.py`](verification/verify_hier_v9_fd.py))**: 2 zero-spill SM80 kernels (`96/95` regs, `3` barriers, `100 B` smem, `0 B spill`); 4-GPU Tier-1/Tier-2/CUDA-Graph PASS (`bd=0`, `cos >= 0.99986`). Lost `0.548×–0.950×` (`M=48: 73.02 → 76.90 µs`, `M=192: 121.34 → 221.32 µs`) vs register-resident half-duplex because halving active warps (10 TX + 10 RX) + HBM `local_q_scratch` roundtrip outweighs overlapping `<= 33 µs` PCIe transfers. Left out of live `overlays/host_shm_all_reduce.py`.
- **Track 2B — Fused Indexer `emit_block_max` (`VLLM_DSV41_INDEXER_FUSED_BLKMAX=0`)**: Bit-exact (`max_abs=0.0`), won `120K` prefill slightly (`1.198 → 1.112 ms`, `1.08×`), tied `256K` prefill, but regressed decode `120K` (`0.762 → 0.797 ms`, `0.96×`) and `256K` (`1.344 → 1.612 ms`, `0.83×`) due to inner-loop occupancy loss inside `mqa_logits`. Kept OFF by default.
- **Track 3 — Lock-Free `S=1` Wide Dense MXFP8 `M=65..192` (`VLLM_OPT_DENSE_WIDE_M192=0`, [`verification/dense_mxfp8_wide_sm80.cu`](verification/dense_mxfp8_wide_sm80.cu), [`verification/verify_dense_wide_m192.py`](verification/verify_dense_wide_m192.py))**: 8 zero-spill SM80 kernels (`69–110` regs, `0 B spill`), `4,976` CPU + `1,152/1,152` GPU accuracy PASS (`worst cos=0.999998`), `9/9` CUDA Graph PASS. Cold-L2 sweep (`benchmarks/results/tp4-270w-1214-v070-dense-wide-sweep.json`) scored **`0/108` wins (`0.42×–0.98×`)** vs stock `splitk_wide (S=2..10)` due to 122-SM wave starvation (`27–84` CTAs). Left out of live `overlays/dsv41_dense_mxfp8.py`.
- **Track 4A — Prefill `w2` Fused Direct Reduction (`VLLM_OPT_BF16TC_W2_FUSED_SUM=0`, [`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`overlays/marlin_moe.py`](overlays/marlin_moe.py))**: 9 new zero-spill SM80 kernels (`REDUCE_MODE=1` SM80 `bf16x2` CAS + `REDUCE_MODE=2` SMEM-staged coalesced `RED.E.ADD.F32` + `f32_to_bf16_vec`, `27–133` regs, **22/22 `0 B spill`** in `libmxfp4_bf16tc.so`), `12/12` GPU accuracy PASS (`cos=0.999994–0.999997`). Cold-L2 A/B (`M=1344/2752/4096`): `bf16 CAS` `0.855–0.889×`, `fp32 RED` `0.923–0.951×` vs `STG.128` + `1.6 TB/s` `ops.moe_sum`. Kept OFF by default.

### Benchmarks (`v0.7.0` — First Full Suite Combining Track 2A + Track 4B + `v0.6.1` Safe `HOST_KV_NVLINK_DECODE=0`, `270W`, `running=0->0`)
- **Cold Prefill (`cached_tokens=0`, `running=0->0`) — All-Time Highs on `64K–256K`**:
  - `32K` (`44.4K`): **`14,980.2 tok/s`** (`2.965 s`, **`+1.14%`** vs `v0.6.0 hyb1`)
  - `64K` (`86.3K`): **`14,540.0 tok/s`** (`5.934 s`, **`+2.96%`** vs `hyb1`, **`+0.87%`** vs cool `hyb0`)
  - `128K` (`172.5K`): **`13,802.1 tok/s`** (`12.499 s`, **`+2.26%`** vs `hyb1`, **`+1.29%`** vs cool `hyb0`)
  - `256K` (`332.5K`): **`12,432.3 tok/s`** (`26.748 s`, **`+2.44%`** vs `hyb1`, **`+1.26%`** vs cool `hyb0`, **`+4.84%`** vs `v0.5.0`)
  - `32 × 120K` prime (`3,842,528` unique tokens, `wave=4`): **`14,023.1 tok/s`** (`274.0 s`, `+0.68%` vs `hyb1`, `0` preemptions)
- **120K Pure Concurrent Decode (`3.84M` unique KV, `99.7–99.8%` hit, `run0=0.0`, `0` preempts — `7/12` tok/s wins vs `v0.6.0` even with safer `NVLINK_DECODE=0`)**:
  - `C=1` (`T=1.0, p=0.95`, **3/3 all-time highs**): `counting` **`532.3 (11.04 ms, +1.58% / -0.18 ms)`**, `code` **`320.6 (10.68 ms, +17.22% / -0.26 ms)`**, `prose` **`265.0 (10.91 ms, +18.62%)`**.
  - `C=8` (`T=1.0, p=0.95`): `prose` **`846.4 (+4.55%)`**, `code` `1,066.4`, `counting` `2,138.1 (21.77 ms)`.
  - `C=32`: `prose T=0.0` **`1,660.1 (49.05 ms / med 41.84 ms, +4.12% / -3.19 ms)`**, `prose T=1.0, p=0.95` **`1,611.9 (43.05 ms / med 41.28 ms, +0.34% / -1.86 ms)`**, `code T=1.0, p=0.95` **`1,951.4 (50.87 ms / med 41.73 ms, +1.95% / -0.53 ms)`**, `counting` `3,536.6 (52.53 ms, TTFT 4.97 s)` @ `T=0.0` / `3,507.7 (52.96 ms)` @ `T=1.0, p=0.95`.
- **Short-Context Decode (post-333K warm, `NVLINK_DECODE=0`)**: New highs on `counting C=1 T=0.0` **`612.7 (9.59 ms, -0.20 ms)`**, `prose C=1 T=0.0` **`290.3 (+5.91%)`**, `prose C=8 T=0.0` **`1,009.9 (19.92 ms, -1.28 ms)`**, `prose C=32 T=0.0` **`1,954.1 (36.76 ms, -3.01 ms)`** (Track 4B `M=96`), `code C=32 T=0.0` **`2,992.3`**, `code C=32 T=1.0 p=0.95` **`2,532.5 (+0.80%)`**.
- **Quality & Hardware Health**: **`8/8` live gates PASS** (147K cold needle **`14,205 tok/s`**, 147K warm reuse `0.65 s / 99.6%`, seeded `T=1.0` `exact_match=True`), **`64/64` stack kernels (`51` active + `13` env-gated off) + `10` standalone verification kernels = `74/74` verified `0 B stack / 0 B spill`**, idle free VRAM `1,117–1,189 MiB/GPU`, post-`333K + 2×(32×120K)` stress free VRAM **`373–445 MiB/GPU`**, `0` OOM, `0` sticky NV12 flags, `0` LMCache warnings, `0` Xids, `48/48` NVLink active (`+0` recovery errors).

## [v0.6.1] — 2026-12-19

### Fixed (Critical Production Hotfix — HostKV Cross-Rank Decode Non-Determinism)
- **Root Cause**: `v0.6.0`'s new `_check_nv12_sync_errors()` fail-closed guard caught a real cross-rank deadlock (`HostKV NV12 sync error flag sticky`) under a live `~410K` mixed prefill + decode workload with heavy Hot-Buffer LRU churn. Direct 2-GPU reproduction on two identical 128-SM CMP 170HX GPUs proved upstream `torch.ops._C_cache_ops.hisparse_resolve_residency` is **non-deterministic across GPUs** due to multi-warp parallel LRU atomics (`T=1`: `diffs_dgi=28/40, diffs_swap_c=2/40`; `T=6`: `diffs_swap_c=10/40, diffs_swap_h=23/40`; `T=192`: `diffs_swap_c=19/20, diffs_swap_h=19/20, diffs_swap_d=19/20`). Any cross-rank NV12 decode gather assuming identical `(swap_h, swap_d, swap_c)` on island partners can both cross-write wrong KV rows into peer `gpu_slab` slots and deadlock when one partner early-exits (`swap_c == 0`) while the other enters `_nv12_sync_dec`.
- **Source-Level Fix ([`overlays/host_kv_offload.py`](overlays/host_kv_offload.py), [`verification/patch_host_kv_offload.py`](verification/patch_host_kv_offload.py), [`ops/env.example`](ops/env.example), [`ops/start-tp4.sh`](ops/start-tp4.sh))**:
  - Defaulted **`VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`** in code, `.env`, and `start-tp4.sh`, and skipped exporting/opening unused peer `gpu_slab` CUDA IPC handles when disabled (`HostKV NV12 IPC initialized: decode=False prefill=True (slabs=0, unique_ipc=2, fast_unique=True, numa_mirror=True)`).
  - Decode now executes local `hisparse_gather_compact` directly against each island's **NUMA-local `5.28 GiB` HostKV mirror** (`mbind=True`, zero cross-QPI traffic, `8.6–9.0 µs` on 0 misses / `13.2 µs` at 32 misses/tok, zero NV12 barriers, zero cross-rank `gpu_slab` corruption or deadlock).
  - Prefill keeps the **100%-deterministic single-owner** Dual-NV12 path (`sm80_prefill_dedup_nv12_split` where `local_idx == 0` owns dedup and broadcasts bit-identical `(unique_out, cnt, ov)` + zero-sync `gather_dev` + `17.6 µs` `nv12_island_barrier`).
- **Verification**: `verify_host_kv_overlay.py --cpu-selftest` **`59/59` PASS**; live **`8/8` quality gates PASS** (`147K` warm reuse `0.66 s`); live **`807K` concurrent mixed prefill + decode (`357K + 237K + 213K`)** + **`540K` mixed passkey regression (`300K + 240K`, `2/2` exact passkeys)** with **`0` errors, `0` sticky NV12 flags, `0` OOM, `0` Xids, `0` NVLink delta**.

## [v0.6.0] — 2026-12-19

### Added
- **Hybrid TP=4 Split-Hot/Cold MoE (`VLLM_OPT_TP4_HYBRID_MOE=1`, [`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - Adds the 13th kernel `sm80_align_hybrid_tp4_kernel` (`22` regs, `0 B stack / 0 B spill`), partitioning decode experts into cold (`count < 16` → `dsv4_mxfp4_decode` `dec2`) and hot (`count >= 16` → zero-spill `BF16-TC BM=32`) dispatched concurrently across auxiliary CUDA streams (`MIN_M=128, THRESH=16, BM=32, CONCURRENT=1`, `+20 MiB` CUDA graph pool).
  - Verified on GPU-0 (`verification/bench_bf16tc_occ.py --hybrid-bench`): **`6/6` wins** (`1.08–1.185×` @ `M=128`, `1.001–1.054×` @ `M=192`, `cos >= 0.999994`). Live 1-variable A/B (`hyb0 → hyb1`) slashes `C=32` step time by **`-1.30 to -2.45 ms`**: `counting C=32` jumps to **`4,433.1 tok/s (41.89 ms, +5.6%)`** @ `T=0.0` and **`4,334.0 tok/s (42.72 ms, +5.3%)`** @ `T=1.0, p=0.95`.
- **170HX-Swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` Dispatch (`VLLM_OPT_TP4_KSPLIT_NOBAR=1`, [`overlays/dsv41_dense_mxfp8.py`](overlays/dsv41_dense_mxfp8.py), [`verification/sweep_dense_ksplit.py`](verification/sweep_dense_ksplit.py), [`verification/patch_dense_tp4_ksplit.py`](verification/patch_dense_tp4_ksplit.py))**:
  - Empirical GPU-0 sweep on CMP 170HX (`benchmarks/results/tp4-270w-1214-v060-dense-ksplit.json`) unlocks lock-free `ksplit_nobarrier_split` (`cfg ∈ {32, 42, 62, 82}`) for `(1280, 12288)` (**`3.67×–6.10×`**, `M=24: 101.48 → 16.62 µs`) plus tuned `ksplit_nobar` for `(2048, 5120)`, `(1280, 8192)`, `(576, 5120)`, and `swiglu` (`1.04×–1.38×`, all `cos = 1.0`, exhaustive `M=1..64` PASS), lifting `counting C=8` **`+4.5% to +6.5%`** (`2,613.7 / 2,618.6 tok/s`, `17.82 / 17.78 ms`).
- **Zero-VRAM `HierNv12` `hier_ag_h1_4` Indexer AllGather (`VLLM_HIER_AG_H1=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/patch_hier_v9_ext.py`](verification/patch_hier_v9_ext.py))**:
  - Adds 3 zero-spill `hier_ag_h1_4` instantiations (`48` regs, `4 B` smem, `0 B spill`) with dedicated `4 × 128 KiB` isolated ping-pong IPC/host slots (`0.5 MiB/GPU`), accelerating indexer top-k AllGather by **`1.81×–1.92×`** on 4-GPU A/B (`96 KB: 70.59 → 36.77 µs`, `122.9 KB: 73.49 → 40.58 µs`, exact `bd == 0`).
- **Varlen Grouped `paged_mqa_logits`, `C=1` TP=4 Indexer Row Sharding, & Multi-Request Compact Reader ([`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`verification/patch_indexer_v060.py`](verification/patch_indexer_v060.py))**:
  - `VLLM_DSV41_INDEXER_VARLEN_GROUP=1`, `VLLM_DSV41_INDEXER_C1_SHARD=1`, `VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ=1`: deduplicates varlen shared-memory query decode (`group=6`), shards `C=1` indexer across TP=4, and supports multi-request `row_req_ids` in compact candidate prefill reader (**`2.48×`** @ 120K `rows=48`, `1.172 → 0.473 ms`, `6/6` GPU bit-exact `max_abs = 0.0`).
- **LMCache Local-Covered Lookup Short-Circuit + `end_session` Bypass (`VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP=1`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py), [`verification/patch_lmcache_shortcircuit.py`](verification/patch_lmcache_shortcircuit.py))**:
  - Skips synchronous LMCache ZMQ `lookup` AND `end_session` RPCs when all prefix blocks are already covered in local GPU + HostKV tiers (`0` `Session ... not found` warnings), slashing 120K warm TTFT by **`-14.4% to -33.8%`** (`C=1: 0.65 → 0.56 s`, `C=8: 1.87–2.05 → 1.48–1.59 s`, `C=32: 5.83–6.34 → 4.20–4.65 s`).
- **HostKV Intra-Island NV12 Publish Barrier (`VLLM_DSV41_HOST_KV_NV12_PUBLISH_BARRIER=1`, [`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py))**:
  - Adds the 10th HostKV kernel `nv12_island_barrier_kernel` (`14` regs, `4 B` smem, `0 B spill`, **`17.56 µs/call`** on 4-GPU test) to synchronize island partners inside `publish_compressed_records` without cross-socket barriers, boosting `256K` (`333K` tok) cold prefill **`+2.34% to +3.54%`** (`11,858.2 → 12,135.9` warm / **`12,277.8 tok/s`** cool).

### Hardening & Bug Fixes (`v0.5.0` Deep-Review + Peak-VRAM Fix)
- **`C=32` 120K Peak-VRAM OOM Fix (`overlays/model.py`, `L3559–L3571`)**: Moving `del hidden_states, residual, post_mix, res_mix` immediately after `mhc_post_tilelang` and **before** `layer.engram(...)` reclaims **`~200 MiB/GPU`** before `engram.wkv` allocates its `200 MiB` AllGather output during simultaneous LMCache-short-circuited `M=4096` warm-admission bursts — achieving **`0` OOM / `0` `expandable_segments` warnings** while preserving `VLLM_KV_CACHE_MEMORY=1600000000` (`3.46M–7.64M` active KV).
- **HostKV P0/P1 Hardening ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py))**:
  - `prefill_gather_nv12_split_dev_kernel` bounds-checks OOB indices and symmetrically remaps overflow rows to `-1` across all 4 ranks (verified `33/33` 4-GPU PASS).
  - Fixed `exit_barrier` last-CTA release ordering + transfer race and added top-of-`entry_barrier` fast-abort on sticky `kSyncErrFlag`; overlay checks sticky errors periodically outside graph capture (`VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY=256`) and raises `RuntimeError` fail-closed instead of rank-local disable deadlocks.
  - Added L20 `math.lcm` staging alignment, `force_oneshot=True` on decode tier-B overflow, 64 MiB staging uncap with `N==0` IPC pointer preservation, and `2x NUMA-mirrored` startup logging (`59/59` CPU selftest PASS).
- **BF16-TC & `H2_INT6` Cleanup**: Unified `kSqueezeAPtrs` / `Bf16Tile<BM, FUSE_SWIGLU>` / `[[maybe_unused]]` in `mxfp4_bf16tc_sm80.cu`; accepted `None/False/True/0/1/2` for `use_int8` and logged `quant=int6` on startup in `host_shm_all_reduce.py`.

### Honest Negatives Kept OFF (Env-Gated, Documented)
- **`VLLM_HIER_V9_FLAT_INT6=0`** (`hier_v9_flat_int6_post_collapse<0/1>`, `94/95` regs, `0 B spill`): 4-GPU A/B measured `70.75 → 76.06 µs` (`0.930×`) at `M <= 6` because `M <= 6` is 2-barrier latency-bound, not bandwidth-bound. Kept OFF by default.
- **`VLLM_DSV41_COST_MS_FUSED=tp4`** (stock `tp4_fused` policy, **NOT** `tp4_nv12` and **NOT** `0`): Live A/B proved `tp4_nv12` (`k=2→3` slope `1.211→1.375`) over-drafted `prose C=32` (`-4.5%`), while explicit `0` overrode `VLLM_DSV41_OPT_PROFILE=auto` down to single-GPU `COST_MS_BASE` (`-11.6%`). Setting explicit `tp4` locks `prose C=32` into uniform `k=2` full graphs (`37.57–39.77 ms`).

### Benchmarks (`v0.6.0` vs `v0.5.0`, `DeepSeek-V4.1-Flash-1214`, `270W`, `HostKV=1`, `running=0->0`)
- **Short-Context Decode (`max_tokens=500`, `25/27` tok/s wins vs `v0.5.0`, `9/9` on `C=32`, `9/9` code, `9/9` prose)**:
  - `C=32`: `counting` **`4,433.1 tok/s (41.89 ms, +5.6% / -2.34 ms)`** @ `T=0.0`, **`4,357.4 (42.67 ms, +5.2%)`** @ `T=1.0, p=1.0`, **`4,334.0 (42.72 ms, +5.3% / -2.05 ms)`** @ `T=1.0, p=0.95`; `code` **`2,989.9 (45.88 ms, -2.23 ms)`** @ `T=0.0`, **`2,512.3 (53.03 ms, +4.4% / -2.45 ms)`** @ `T=1.0, p=0.95`; `prose` **`1,935.9 (39.77 ms)`** @ `T=0.0`, **`1,839.8 (39.68 ms, +1.9% / -1.30 ms)`** @ `T=1.0, p=0.95`, **`1,833.7 (37.57 ms, +2.4% / -1.91 ms)`** @ `T=1.0, p=1.0`.
  - `C=8`: `counting` **`2,613.7 (17.82 ms, +4.5%)`** @ `T=0.0` & **`2,618.6 (17.78 ms, +6.5% / -1.16 ms)`** @ `T=1.0, p=0.95`; `code` **`1,693.1 (21.74 ms, +2.9%)`** @ `T=0.0` & **`1,405.8 (22.88 ms, +2.0% / -0.86 ms)`** @ `T=1.0, p=0.95`; `prose` **`1,004.7`** @ `T=0.0` & **`924.3 (19.85 ms, -0.98 ms)`** @ `T=1.0, p=0.95`.
  - `C=1`: `counting` **`607.1 (9.68 ms)`** @ `T=1.0, p=1.0` & **`600.1 (9.79 ms)`** @ `T=1.0, p=0.95`; `code` breaks sub-10 ms at **`463.5 (9.89 ms)`** @ `T=0.0` & **`434.5 (9.92 ms)`** @ `T=1.0, p=1.0`; `prose` hits **`274.1 (9.30 ms, +4.6%)`** @ `T=0.0` & **`275.7 (9.54 ms, +4.5%)`** @ `T=1.0, p=0.95`.
- **120K Pure Concurrent Decode + Warm TTFT (`32 × 119K = 3,817,433` unique active KV, `99.5–99.6%` hit, `0` preemptions)**:
  - `C=32`: `counting` **`3,576.6 (51.96 ms, +2.7%)`** @ `T=0.0` & **`3,541.4 (52.43 ms, +2.0%, TTFT 4.50 s / -25.0%)`** @ `T=1.0, p=0.95`; `code` **`2,056.2 (48.92 ms / med 40.78, TTFT 4.20 s / -33.8%)`** @ `T=0.0` & **`1,914.1 (med 42.12, TTFT 4.34 s / -25.6%)`** @ `T=1.0, p=0.95`; `prose` **`1,606.4 (44.91 ms / med 41.59, TTFT 4.65 s / -20.9%)`** @ `T=1.0, p=0.95`.
  - `C=8` (`T=1.0, p=0.95`): `counting` **`2,156.9 (21.57 ms, +2.9%, TTFT 1.54 s / -25.0%)`**, `code` **`1,067.1 (+1.6%, TTFT 1.59 s / -20.9%)`**, `prose` **`809.6 (+0.6%, TTFT 1.48 s / -20.9%)`**.
  - `C=1` (`T=1.0, p=0.95`): `counting` **`524.0 (11.22 ms, +2.2%, TTFT 0.56 s / -14.4%)`**, `code` **`273.5 (10.94 ms, TTFT 0.56 s)`**, `prose` **`223.4 (10.76 ms, TTFT 0.60 s)`**.
- **Cold Prefill (`cached_tokens=0`, `running=0->0`, `HYBRID_MOE` is decode-only `M <= 192`)**:
  - Final `v0.6.0` (post-decode warm): `32K` `14,811.8`, `64K` `14,122.5`, `128K` **`13,496.5`** (`+0.8%`), `256K` **`12,135.9`** (**`+2.3%`**), `32×119K` prime `13,928.0 tok/s` (`3.82M` tok, `0` preemptions).
  - Pre-decode cool ablation (`hyb0`, identical prefill path): `32K` **`15,100.3`** (`+1.2%`), `64K` **`14,415.3`** (`+1.1%`), `128K` **`13,625.7`** (`+1.7%`), `256K` **`12,277.8 tok/s`** (**`+3.5%`**), `32×118K` prime `14,026.7 tok/s`.
- **Quality & Hardware Health**: **`8/8` live gates PASS** (147K cold needle `13,804–14,182 tok/s`, 147K warm reuse `0.64–0.66 s / 99.6%`, native vision, 3-tool parallel calling, structured JSON, seeded `T=1.0` determinism), **`55/55`** compiled custom SM80 kernels (`51` active) at **`0 B stack / 0 B spill`**, idle free VRAM `1,119–1,171 MiB/GPU`, `0` LMCache `Session not found` warnings, `48/48` NVLink active (`replay=0, recovery=0` delta), `0` OOM, `0` Xids, `0` preemptions.

## [v0.5.0] — 2026-12-18

### Added
- **HierNv12 `H2_INT6` 6-Bit Packed Prefill AllReduce (`VLLM_HIER_AR_H2_INT6=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_h2_int6.py`](verification/patch_h2_int6.py))**:
  - Adds two zero-spill SM80 prefill AllReduce kernels (`hier_nv12_rs_int6` 37 regs, `hier_nv12_add_ag_int6` 40 regs, `0 B stack / 0 B spill`), compressing each 32-unit (256 BF16) superblock from `272 B` (INT8) to **`208 B`** (`192 B` 4-lane shuffle-packed 6-bit offset-binary + `16 B` FP16 scales, exact 16B aligned, **`-23.5%` cross-socket PCIe/QPI DMA bytes**, `0 B` extra VRAM/SHM).
  - Enforces rank-symmetric `max_len_u` capacity gating, `65504 * 31` outlier clamping (`|v|=1e8` finite), and symmetric local dequantized half-sum for **exact 4-rank `bd == 0` bit-parity**.
  - Verified on 4× CMP 170HX (`verification/verify_h2_int6.py --gpu-test`): **`bd == 0`**, `cos = 0.999758`, 20-round interleaving race-free, and **`1.161×–1.174×` faster than `H2_INT8`** (`M=4096`: `1,637.7 → 1,395.5 µs`; `1.92×` faster than `H2_BF16`).
- **HostKV Zero-Miss Decode Early-Exit + Zero-Sync Device-Driven Prefill Gather ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py))**:
  - **Rank-symmetric 1-warp zero-miss early-exit** in `hisparse_gather_nv12_split_kernel` (`48` regs, `0 B spill`): skips all 8 cross-GPU NV12 system barriers per decode step whenever `swap_c[0..T-1]` is all `<= 0` (100% of short-context steps and warm Hot-Buffer hit steps) without incrementing `seq`, staying 100% CUDA-Graph replay safe.
  - **Device-driven zero-sync prefill gather** (`sm80_prefill_gather_nv12_split_dev`, 9th HostKV kernel, `24` regs, `0 B spill`, gated by `VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL=1`): reads dedup counters directly on GPU, achieving **0 CPU-GPU syncs** for all chunks `N <= _dedup_cap` (`T <= 341`, 100% of warm-reuse tail chunks) and eliminating the dedup→gather GPU bubble on `T = 4096` chunks while remaining 100% fail-closed on overflow.
  - Verified `13/13` CPU + `29/29` 4-GPU checks PASS (incl. 50× alternating active/zero-miss CUDA Graph replay and `HOSTKV_HOST_LD_CG=1 vs 0` A/B confirming `LD_CG=1` wins on decode throughput & register count).
- **Hybrid-Occupancy `BM=64` SM80 BF16-TC MoE ([`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`verification/bench_bf16tc_occ.py`](verification/bench_bf16tc_occ.py))**:
  - Eliminates redundant `s_A_dst[4]`, `a_bytes[4]`, and `s_off1` register arrays across all 12 kernels; for `BM=64 w2` (`FUSE_SWIGLU=false`, short 8-tile K-loop), replaces `a_ptrs[4]` with base-pointer `A_k` + SMEM `s_a_row` reload to hit **`127–128` regs (`4 CTAs/SM`, `150.5 KiB <= 164 KiB` SMEM, `0 B spill`)**, while keeping in-register `a_ptrs` + `3 CTAs/SM` (`136` regs, `48 KiB` L1) for the 80-tile `w13` K-loop.
  - Verified 42/42 GPU accuracy checks (`cos >= 0.999986`, bitwise `max_diff = 0.0`) and **`+3.1%` speedup at production `M=2048` split-MoE chunk** (`+5.8%` at `M=512`).
- **A/B-Verified Dense Dispatch & Sparse MLA Findings (`VLLM_OPT_DENSE_HDLAB_SEL=0`, `VLLM_DSV41_SPARSE_MLA_HEAD32=0`)**:
  - Single-GPU microbenchmark on real TP=4 shapes proved upstream `ksplit_nobar` (`VLLM_OPT_DENSE_HDLAB_SEL=0`) beats HDLAB dense GEMM by **`+8.0%–10.7%`** on `o_proj (2048×5120)` and `shared_down (576×5120)` at `M=48..192` (~0.75 ms/step saved) while freeing **`34 MiB/GPU`** workspace VRAM.
  - Controlled 1-variable live A/B proved `VLLM_DSV41_SPARSE_MLA_HEAD32=0` outperforms `HEAD32=1` across cold prefill (`+1.2%–8.0%`), short `C=32` decode (`-1.47 ms/step`), and 120K `C=32` decode.

### Benchmarks (`v0.5.0` vs `v0.4.0`, `DeepSeek-V4.1-Flash-1214`, `270W`, `HostKV=1`, `running=0->0`)
- **Cold Prefill (`cached_tokens=0`, exact token-matched vs `v0.4.0`)**:
  - `32K` (`44.5K`): `14,525.1 →` **`14,925.9 tok/s`** (`2.981 s`, **`+2.8%`**)
  - `64K` (`86.4K`): `14,096.0 →` **`14,260.6 tok/s`** (`6.059 s`, **`+1.2%`**)
  - `128K` (`172.7K`): `13,167.4 →` **`13,396.3 tok/s`** (`12.893 s`, **`+1.7%`**)
  - `256K` (`332.9K`): `11,502.4 →` **`11,858.2 tok/s`** (`28.073 s`, **`+3.1%`**)
  - `32 × 118K` concurrent priming (`3.76M` unique tokens, `wave=4`): `13,575.0 →` **`14,069.2 tok/s`** (`267.6 s`, **`+3.6%`**, `0` preemptions)
- **Short-Context Decode (`max_tokens=500`)**:
  - `C=1` **breaks sub-10 ms across all `counting` & `prose` modes with `HostKV=1`**: `counting` **`607.4 tok/s (9.68 ms)`** @ `T=0.0` (`-0.32 ms`) & **`591.2 tok/s (9.94 ms)`** @ `T=1.0, p=0.95` (`-0.33 ms`, **`+3.3%`**); `code` **`458.0 tok/s (10.11 ms)`** @ `T=0.0` (`+4.3%`); `prose` **`263.9 tok/s (9.76 ms)`** @ `T=1.0, p=0.95` (`-0.41 ms`, **`+5.2%`**).
  - `C=8`: `code` **`1,645.3 tok/s (21.77 ms)`** @ `T=0.0` (`+4.9%`, `-1.08 ms`) & **`1,378.2 tok/s (23.74 ms)`** @ `T=1.0, p=0.95` (`+3.6%`); `prose` **`1,003.6 tok/s (20.18 ms)`** @ `T=0.0` (`+5.1%`, `-1.74 ms`).
  - `C=32`: `counting` **`4,197.6 tok/s (44.23 ms)`** @ `T=0.0` (`+0.7%`); `code` **`2,946.1 tok/s (48.11 ms)`** @ `T=0.0` (`-1.05 ms`); `prose` **`1,935.2 tok/s (39.03 ms)`** @ `T=0.0` (`+1.9%`, `-1.79 ms`) & **`1,805.3 tok/s`** @ `T=1.0, p=0.95`.
- **120K Pure Concurrent Decode (`3.76M` unique HostKV, `99.2–99.4%` hit, `0` preemptions)**:
  - `C=1` (`T=1.0, p=0.95`): `counting` **`512.8`** (`11.46 ms`, `-0.23 ms`), `code` **`316.2`** (`11.21 ms`, **`+5.3%`**), `prose` **`225.0`** (`11.00 ms`, `-0.46 ms` step).
  - `C=8` (`T=1.0, p=0.95`): `counting` **`2,095.9`** (`22.13 ms`), `code` **`1,050.4`** (**`+7.5%`**), `prose` **`804.4`** (`23.38 ms`, `-0.50 ms` step).
  - `C=32`: `counting` **`3,483.3`** (`T=0.0`, `53.11 ms`) / **`3,470.9`** (`T=1.0, p=0.95`, `53.49 ms`); `code` **`2,080.7`** (`T=0.0`, **`+2.8%`**) / **`1,982.2`** (`T=1.0, p=0.95`, **`+3.3%`**, `49.73 ms`, `-0.91 ms`); `prose` **`1,590.9`** (`T=1.0, p=0.95`, med `42.12 ms`).
- **Quality & Hardware Health**: `8/8` live gates PASS (incl. 147K cold needle **`14,159 tok/s`**, 147K warm reuse **`0.68 s / 99.6%`**, native vision, 3-tool parallel calling, structured JSON, seeded determinism), **46/46** deployed zero-spill SM80 kernels, `1,131–1,181 MiB/GPU` post-boot free VRAM, `48/48` NVLink active, `0` OOM, `0` Xids, `0` preemptions.

## [v0.4.0] — 2026-12-18

### Added
- **Official `DeepSeek-V4.1-Flash-1214` Support + Dual-NV12 Host-RAM Sparse KV Offload (`3.46M–7.64M` Active KV, `0` Preemptions)**:
  - **Zero-Spill HostKV SM80 Kernels ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), 8 kernels, `0 B stack / 0 B spill`)**: CUDA IPC handle management, full CUDA-Graph safe `sm80_hisparse_gather_nv12_split` (1/2-split intra-island decode gather), `sm80_prefill_gather_nv12_split` (1/2-split prefill gather), `sm80_prefill_dedup_remap` ($O(N)$ zero-sort dedup), and `sm80_prefill_dedup_nv12_split` (`kMaxGrid=96`).
  - **NUMA-Local 2× Island Mirrors + Hardened Overlay ([`overlays/host_kv_offload.py`](overlays/host_kv_offload.py), [`verification/patch_host_kv_offload.py`](verification/patch_host_kv_offload.py))**: allocates two `5.28 GiB` NUMA-local HostKV mirrors (`mbind=True` on NUMA 0 & NUMA 1), eliminates cross-QPI PCIe reads during both decode and prefill, adds `VLLM_DSV41_HOST_KV_NV12_STAGING_MB=48` (clamped `[16, 64]`), enforces `numa_mirror_active` + 16B alignment preconditions, and hardens `sm80_prefill_dedup_nv12_split` fallback to rank-local `hisparse_gather_compact` so independent island `atomicCAS` permutations can never be mixed across islands.
  - Expands active KV capacity from `1.06M–1.32M` to **`3,459,085–7,643,462` tokens (`3.30×–7.29×` @ 1M)**, enabling true **32-way × 120K (`3.81M` unique prefixes)** zero-queue, zero-preemption concurrent serving.
- **Certified Exact TP-Local `top_p` / `top_k` Async Sampling ([`kernels/tp_local_topp_sm80.cu`](kernels/tp_local_topp_sm80.cu), 5 kernels, `0 B stack / 0 B spill`)**:
  - `sm80_tp_local_topk64_lse` reduces each rank's vocab shard to an exact local top-64 + log-sum-exp + fail-closed `cut_val` certificate (`528 B/row`, 1-ULP `nextafterf` safety margin, no `--use_fast_math`), followed by `sm80_tp_topk_topp_sample[_async]` and `sm80_tp_topk_topp_verify_spec[_async]` (`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`).
  - Eliminates the `T=1.0, top_p=0.95` logits AllGather tax at `C=32` (`43.89 ms` vs `T=0.0` `44.42 ms` on counting; `40.78 ms` vs `40.82 ms` on prose) with zero host-sync stall in steady state.
- **`HierNv12 v9` Packed `INT6` Fused Decode Collectives (`VLLM_HIER_V9_AR_DTYPE=int6`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py))**:
  - Adds 6-bit packed `INT6` (`hier_v9_h1_int6_post_collapse<false/true>`, `0 B spill`, `96` regs, `84 B` smem) alongside `int8`/`fp4` variants, cutting cross-socket decode AR payload by `25%` vs INT8 while preserving full accuracy (8/8 live quality gates PASS) and outperforming `fp4_moe` on 27-point `C=32` counting/prose.
- **Dynamic YOCO Skip-Tail (`overlays/model_state.py`), In-Place Engram (`overlays/engram.py`), & DSpark Mixed-Trim (`overlays/dflash_speculator.py`, `overlays/ampere_indexer.py`)**:
  - `VLLM_DSV41_YOCO_DYNAMIC_SKIP=1`: dynamically skips redundant early-chunk decoder SWA replay layers (`min_remaining=448`, `window=128`, priority & multimodal guarded), hardened against partial-trim (`kept_lens < window`) and `PIECEWISE + graph_uses_replay_batch` premature state clearing (verified 6/6 in [`verification/test_yoco_skip_tail.py`](verification/test_yoco_skip_tail.py)).
  - `VLLM_DSV41_ENGRAM_INPLACE=1`: performs `_post_wkv` in-place for `M >= 256` outside CUDA graph capture, reclaiming **`160.0 MiB/GPU`** peak prefill VRAM.
  - `VLLM_DSV41_DSPARK_MIXED_TRIM=1`, `VLLM_DSV41_INDEXER_MIXED_DECODE_SHARD=1`, `VLLM_OPT_BF16TC_MIN_M=193`, `VLLM_LONG_PREFILL_THRESHOLD=4096`, `VLLM_KV_CACHE_MEMORY=1600000000`, and parameterized `LMCACHE_L2_MAX_GB=120` LRU cap + `overlays/lmcache_mq.py`.
- **4-Library Zero-Spill Source Build & Expanded Verification Suite**:
  - [`kernels/build.sh`](kernels/build.sh) now builds all 4 SM80 libraries (`libmxfp4_bf16tc.so`, `libsm80_kernels.so`, `libhostkv_sm80.so`, `libtp_local_topp_sm80.so`) and enforces strict `0 B stack / 0 B spill` across all **43/43** deployed kernels.
  - Added [`verification/verify_host_kv_overlay.py`](verification/verify_host_kv_overlay.py) (`55/55` CPU), [`verification/verify_hostkv_sm80.py`](verification/verify_hostkv_sm80.py) (`12/12` CPU), [`verification/verify_track_e_topp.py`](verification/verify_track_e_topp.py) (`32/32` CPU), [`verification/test_yoco_skip_tail.py`](verification/test_yoco_skip_tail.py) (`6/6`), [`verification/verify_hier_v9_quant.py`](verification/verify_hier_v9_quant.py), [`benchmarks/verify_1214_gates.py`](benchmarks/verify_1214_gates.py) (`8/8` live gates), [`benchmarks/bench_longctx_decode.py`](benchmarks/bench_longctx_decode.py), and [`benchmarks/stress_32way_longctx.py`](benchmarks/stress_32way_longctx.py).

### Benchmarks (`v0.4.0`, `DeepSeek-V4.1-Flash-1214`, `270W`, `HostKV=1`, `ar_dtype=int6`, `running=0->0`)
- **Cold Prefill (`cached_tokens=0`)**:
  - `32K` (`44.5K`): **`14,525.1 tok/s`** (`3.063 s`, `+19.4%` vs stock HostKV)
  - `64K` (`86.4K`): **`14,096.0 tok/s`** (`6.132 s`, `+17.7%` vs stock HostKV)
  - `128K` (`172.8K`): **`13,167.4 tok/s`** (`13.123 s`, `+16.2%` vs stock HostKV)
  - `256K` (`333.1K`): **`11,502.4 tok/s`** (`28.957 s`, `+12.0%` vs stock HostKV)
  - `32 × 119K` concurrent priming (`3.81M` unique tokens, `wave=4`): **`13,575.0 tok/s`** (`280.5 s`, `0` preemptions)
- **Short-Context Decode (`T=1.0, top_p=0.95` production sampling)**:
  - `C=1`: counting **`572.4`** (`10.27 ms`) | code **`408.8`** (`10.54 ms`) | prose **`250.8`** (`10.17 ms`)
  - `C=8`: counting **`2,529.5`** (`18.42 ms`) | code **`1,330.4`** (`24.08 ms`) | prose **`921.1`** (`21.62 ms`)
  - `C=32`: counting **`4,211.9 tok/s`** (`43.89 ms`, **`+10.4%` vs `v0.3.0` `top_p=0.95`**, beats `T=0.0` `4,167.4 / 44.42 ms`) | code **`2,417.2`** (`55.09 ms`) | prose **`1,802.4`** (`40.78 ms`, **`+6.7%` vs `v0.3.0` `top_p=0.95`**)
- **120K Pure Concurrent Decode (`32 × 119K = 3.81M` active unique prefixes, `99.8%` cache hit, `0` preemptions, `T=1.0, top_p=0.95`)**:
  - `C=1`: counting **`503.2`** (`11.69 ms`) | code **`300.2`** (`11.48 ms`) | prose **`233.1`** (`11.46 ms`)
  - `C=8`: counting **`2,077.8`** (`22.37 ms`) | code **`976.8`** (`23.90 ms`) | prose **`819.7`** (`23.88 ms`)
  - `C=32`: counting **`3,454.2 tok/s`** (`107.9/req`, `53.78 ms`) | code **`1,919.7 tok/s`** (`60.0/req`, `50.64 ms`, med `42.35 ms`) | prose **`1,591.2 tok/s`** (`49.7/req`, `43.27 ms`, med `41.90 ms`)
- **Quality & Hardware Health**: `8/8` live gates PASS (incl. 147K cold needle `13,576 tok/s`, 147K warm reuse `0.72 s / 99.6%`, native vision, 3-tool parallel calling, structured JSON, seeded determinism), post-boot free VRAM `1,141–1,189 MiB/GPU`, post-stress free VRAM `319–365 MiB/GPU`, `0` OOM, `0` Xids, `0` preemptions, `48/48` NVLink active lanes (1 transient GPU 0↔1 Link 10 hardware recovery during 3.81M stress, 0 runtime errors).

## [v0.3.0] — 2026-12-13

### Added
- **Original Zero-Spill SM80 BF16-TC Grouped MoE (`kernels/mxfp4_bf16tc_sm80.cu`, Track B-v2)**:
  - Single FP32 accumulator (`acc[M_TILES][4][4]`, 64 regs vs dual-stripe 128 regs) + single-multiply prescaled UE8M0 dequant (`(e+126)<<7` exact for `e <= 128`) + zero reference-tail launch + adaptive `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)` + lowered `VLLM_OPT_BF16TC_MIN_M=256`.
  - All 12 kernels verified **`0 B stack / 0 B spill`** (`ptxas -v`), `out_cos = 0.9999866`, beating both Marlin and `hdlab BM=64` by **`1.14×–1.51×`** across `M=48..4096`.
- **`HierNv12 v8.1` + `v9` Fused Decode Collectives & `RS/AG-INT8` (`overlays/host_shm_all_reduce.py`, Tracks A & C)**:
  - `HierNv12 v8.1`: split-exact slot sizing (`-108.8 MiB/GPU` VRAM, `-79.1 MiB` host SHM), unified `_hier_seq_h12` counter across all H1/H2 kernels (`advance_seq_all`), isolated `flat`/`flat_v7`/`flat_v8` data banks, lowered `H1_INT8_MIN=61440` (`M>=6`), and `HOST_ALLREDUCE_MAX_SIZE=40 MiB` (`4096`-token chunks).
  - `HierNv12 v9` (`VLLM_HIER_V9_MHC_FUSE=1`): 4 zero-spill fused kernels (`hier_v9_flat_post_collapse<false/true>` for `M<=6` and `hier_v9_h1_int8_post_collapse<false/true>` for `M=7..192`) fusing `mhc_post_collapse` + RMSNorm + `moe_sum` + `shared_add` into the collective CTA, cutting `M=192` decode AR+collapse by `-1.39 ms/step` in CUDA Graph (`bd == 0`, `|v|=1e8` outlier finite/zero-NaN).
  - `HierNv12-RS/AG-INT8` (6 zero-spill kernels, `bd == 0`, cross-block race fixed across non-32-multiple sizes) + tightened `cublasLt` alignment (`(m & 255) == 0 or m in (1344, 2752)`).
- **Single-Term BF16 `mHC` Mixing (`overlays/ampere_mhc.py`, Track D-v2)**:
  - `CoefficientsMmaBf16` (`m16n8k16`) halves `fn` HBM weight traffic (`157 → 78.6 MB/step`) and MMA count (`2× → 1×`) with versioned `weakref.finalize` `_FN_BF16_CACHE` (`cos >= 0.9999996`, `+0.138 ms @ M=6` to `+0.405 ms @ M=192` on an 80-tensor HBM pool, `0` capture misses).
- **Wave-2 Track E — `T > 0` TP-Local Probabilistic Sampling & Chunked `HierNv12` AllGather (`overlays/model_runner.py`, `overlays/cuda_communicator.py`)**:
  - **Path 1 (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`)**: wires 6 zero-spill IEEE-754 `argmax_sm80.cu` kernels (Philox-4x32-10 Gumbel-Max + TP-sharded Leviathan verify/resample) to compress `[192, 32320]` BF16 logits AllGather (**`49.64 MB`**) into **`14.34 KB`** (`3,633.0 → 240.0 µs`, **`15.14×`**), achieving **`T=1.0 top_p=1.0` parity with `T=0.0`** at `C=32` (`4,075.1 tok/s / 45.52 ms` vs `4,051.9 / 45.58 ms`, beating `top_p=0.95` by `-3.05 ms / +6.78%`). Fail-closed on LoRA (`base_layer`/`lora_config`), `yoco_prefill_only`, watermarks, added vocab, `top_p/top_k/min_p`, penalties, logprobs, grammar, and malformed `cu_num_logits_np`/`decode_query_len`.
  - **Path 2 (`VLLM_HIER_AG_CHUNKED=1`)**: bit-exact row-chunked `HierNv12` AllGather (`3,633.0 → 2,525.9 µs`, **`1.44×`**, `0 B` extra static VRAM, `16 MiB` transient cap, CUDA-Graph safe) accelerating `top_p<1` / fallback sampling paths.
- **Shared `INT8-g128` Marlin `lm_head` + `4096` Prefill Chunks + Piecewise Prefill CUDA Graphs**:
  - `overlays/dspark_fp8_head.py` + `overlays/dspark.py` + `overlays/model.py`: one shared INT8-g128 head (`cos=0.999974`, `KL=0.0030`, `-155.3 MiB/GPU` vs BF16, `-313.2 MiB/GPU` vs BF16+FP8) unlocking `MAX_NUM_BATCHED_TOKENS=4096` without OOM.
  - `FULL_AND_PIECEWISE` prefill CUDA graphs (`16,32,64,128,192`): collapses short TTFT **`170–188 ms → 52–83 ms` (`-51% to -72%`, `3.3×`)** and 16K warm prefill `159 → 62 ms` (`2.6×`).
- **Zero-VRAM HDLAB SM80 Prefill Port (`kernels/hdlab_sm80/`, `kernels/build.sh`)**:
  - Clean Apache-2.0 source subset from `pora1245/hdlab-vllm-sm80@dd09518` plus zero-VRAM `_ext` C ABI reusing PyTorch's cuBLAS/cuBLASLt handle (`-82 MiB/GPU`, `0` `expandable_segments` OOM warnings) and one-command source build script with strict 0-spill `ptxas -v` verification.
- **Reproducible Verification & Benchmark Suites (`verification/`, `benchmarks/bench_track_e_steady.py`)**:
  - `119/119` CPU selftests + `165/165` 4-GPU Track E verification (CPU-Gloo deadlock-free reduction, true empty-residual Suite 2d, slot-0-free `NaN`-poisoned Suite 2e, fail-closed Suite 3), plus Track A/C/D-v2 GPU suites and committed JSONLs.

### Benchmarks (`v0.2.0` → `v0.3.0`)
- **Cold Prefill (`c=1`, `cached_tokens=0`)**:
  - `64K` (`53.7K`): `10,320 → 13,120 tok/s` (**+27.1%**, `+76.1%` vs 230W PyNCCL)
  - `128K` (`107.3K`): `10,684 → 13,478 tok/s` (**+26.2%**, `+72.4%` vs baseline)
  - `256K` (`214.7K`): `10,145 → 12,867 tok/s` (**+26.8%**, `+69.1%` vs baseline)
  - `512K` (`429.6K`): `9,258 → 11,833 tok/s` (**+27.8%**, `+63.9%` vs baseline)
  - **Concurrent Prefill**: `16K×4 = 12,763 tok/s`, `4K×16 = 13,044 tok/s`, `1K×64 = 12,212 tok/s`
- **Decode (`T=0`)**: `C=1` `counting 579.2 → 623.5` (`9.53 ms`, spot `637.1`), `code 526.3 → 547.8` (`10.28 ms`), `prose 227.3 → 236.6` (`8.82 ms`); `C=32` `counting 4,037.7 → 4,081.4` (`46.74 ms`), `prose 1,878.2 → 1,937.8` (`27.13 ms`).
- **Decode (`T=1.0`, Track E)**: `counting C=32` `T=1.0 top_p=1.0` hits **`4,075.1 tok/s (45.52 ms)`** (exact parity with `T=0.0` `4,051.9 / 45.58 ms`, beating `top_p=0.95` `3,816.5 / 48.57 ms` by `-3.05 ms / +6.78%`); `code C=32` `-2.21 ms / +3.23%`; `prose C=32` `-1.65 ms / +2.72%`.
- **Stability**: `1,061,528–1,324,302` active GPU KV tokens intact, `1,167–1,427 MiB/GPU` free VRAM headroom, `7/7` quality gates PASS, `32/32` mixed + `6/6` fallbacks PASS, `48/48` NVLink `0` error delta, `0` OOM, `0` Xid.

## [v0.2.0] — 2026-12-11

### Added
- **`HierNv12 v7` zero-spill SM80 CUDA kernels** (`overlays/host_shm_all_reduce.py`, **`0 bytes stack / 0 bytes spill`** via `-Xptxas -v`, **`+0.0 MiB`** extra VRAM by reusing `my_slice`, `rank_bit_diff == 0` across all 23 verified sizes):
  - `flat_oneshot_4_v7` (`<= 16 KiB` BF16, `M=1` decode): scalar register cache + NUMA-local arrival flags + L1-coalesced peer reads + vectorized `BF16x8` + tight spin (`12.80 → 10.65 us`, `-16.8%`).
  - `hier_striped_int8_v7` (`240 KiB – 1.5 MiB`, `M=24..144`, `32` blocks): single-kernel zero-copy per-32-element symmetric block INT8 with superblock-aligned NV12 phases (`M=144`: `213.4 → 103.7 us`, **`-51.4%`**).
  - `hier_striped_int8_fd_v7` (`1.5 – 2.0 MiB`, `M=192`, `24` blocks / `4` tiles): warp-specialized **full-duplex** PCIe TX (warps 0..15) / RX (warps 16..31) pipelined in one CUDA Graph node with explicit PTX `st.release.cta.shared` / `ld.acquire.cta.shared` (`M=192`: `212.6 → 127.2 us`, **`-40.1%`**).
  - `hier_striped_bf16_fd_v7`: opt-in 100% lossless full-duplex BF16 path (`VLLM_HIER_AR_H1_INT8_MIN=0`).
- **Expanded H1 ceiling & tuned 122–128 SM parameters**:
  - `VLLM_HIER_AR_H1_MAX=2097152` (`2.0 MiB`) keeps `c=24` (`1.41 MiB`) and `c=32` (`1.875 MiB`) decode inside single-kernel H1 instead of falling into 24-node CUDA-graph H2.
  - `VLLM_HIER_AR_H1_BLOCKS=16`, `VLLM_HIER_AR_H2_BLOCKS=24`, `VLLM_HIER_AR_H2_CHUNKS=6` tuned for unlocked 122–128 SM CMP 170HX cards.
- **Mixed speculative width CUDA Graphs (`VLLM_DSV41_MIXED_SPEC_FULL_GRAPH=1`)**: captures `16..192` mixed-width graphs (`+0.08 GiB` net over dense buckets, `1.60 GiB` total), keeping adaptive-width `prose c=6/8/12` steps inside CUDA Graphs (`prose c=8` broke `1,028 tok/s`, `c=12` jumped `+18.5%`).

### Fixed
- **Symmetric cross-island `bd=0` fix in `H2_INT8` (`hier_nv12_rs_int8` / `hier_nv12_add_ag_int8`)**: eliminated a subtle 1-ULP cross-island asymmetry (local FP32 scale + BF16 round vs remote FP16 scale) so all 4 GPUs now produce bit-identical (`rank_bit_diff == 0`) activations across both decode and prefill.
- **Defensive grid clamping** (`[1, MAX_BLOCKS]`) and isolated per-kernel flag banks in `HostHeader` / `IpcHeader`.

### Benchmarks (`v0.1.0` → `v0.2.0`)
- **Cold Prefill (`c=1`)**: `64K` `9,803 → 10,320`, `128K` `10,289 → 10,684` (**new peak**), `256K` `9,570 → 10,145` (**>10K at 256K**), `512K` `8,371 → 9,258` (**+10.6%**).
- **High-Concurrency Decode**: `c=24 code` `2,494 → 3,113 tok/s` (**+24.8%**), `c=24 counting` `2,899 → 3,571 tok/s` (**+23.2%**), `c=32 prose` `1,698 → 1,878 tok/s` (**+10.6%**), `c=32 code` `3,005 → 3,467 tok/s` (**+15.4%**), `c=32 counting` `3,395 → 4,038 tok/s` (**+18.9%, broke 4K tok/s!**).
- **Quality gates**: `c=6` (6/6) & `c=24` (24/24) concurrent exact arithmetic PASS, 115K Needle PASS (`7.32s`), Multimodal Vision PASS (`0.98s`), `0` OOM, `0` Xids.

## [v0.1.0] — 2026-12-11

### Added
- **HierNv12 v6 read-only overlay for `canoziia/vllm-sm80`** (Python 3.14 / PyTorch 2.14 / CUDA 13.2):
  - `overlays/host_shm_all_reduce.py` ported with `-std=c++20` and `<c10/cuda/CUDAStream.h>`, verified bit-exact (`rank_bit_diff=0`) against PyNCCL (`4.59×` at 10 KB, `2.97×` at 60 KB, `2.02×` at 20–30 MB).
  - `overlays/cuda_communicator.py` hooking `HostShmAllreduce` (`all_reduce` / `all_gather` / `destroy`) into TP4 `CudaCommunicator`.
  - `overlays/model.py` hooking `hostshm` into `_run_layers_prefill_ar_overlap` on `comm_stream`.
  - Optional Block-32 INT8 cross-socket prefill compression (`VLLM_HIER_AR_H2_INT8=1`, `1.882×` less QPI traffic for `>1 MiB` messages; decode remains 100% lossless BF16).
- **Dense CUDA Graph bucket configuration** (`1,2,3,4,6,8,12,16,24,32` × widths `2–6`, 50 main + 10 DSpark graphs, `+0.23 GiB` VRAM) eliminating non-power-of-2 padding cliffs (`+11.1%` to `+16.5%` at `c=24`).
- **3-tier KV cache recipe** (`1.19M–1.41M` GPU L0 + `64 GiB` LMCache L1 RAM + `500 GiB` L2 NVMe) tuned cleanly inside the `79.30 GiB` usable HBM envelope with zero OOMs and zero `expandable_segments` retries.
- **Operations & verification suite**: `ops/start-tp4.sh` (with root-owned `/dev/shm` cleanup), `ops/env.example`, `ops/cap-refresh.sh` (270W power limit persistence), and `benchmarks/verify_needle_multimodal.py`.
- **Bilingual documentation & visual assets**: `README.md`, `README.zh-CN.md`, `docs/OPTIMIZATION.md`, `docs/OPTIMIZATION.zh-CN.md`, and 4 engineering SVGs (`hero-banner`, `architecture`, `bench-en`, `bench-zh`).
