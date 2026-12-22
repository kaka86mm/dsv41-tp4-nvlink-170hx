# 跨设备 LLM 评测对比报告（Cross-Device LLM Benchmark Comparison）

- 生成时间 / Generated: `2026-12-22 01:04:50 UTC`
- 参考基准 / Reference: `4x-DGX-Spark-lossless` (`baselines/4x_dgx_spark_lossless.json`)
- 对比设备数 / Devices: 4

## 1. 设备配置与公平性体检（Config & Fairness Audit）

| Metric / 项目 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| Device / 设备名 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| Hardware / 硬件 | 4x NVIDIA DGX Spark (GB10 sm_121a, 128 GiB LPDDR5X/node, 200G CX-7 ASIC Hairpin RoCEv2) | 4x NVIDIA CMP 170HX 80GB (GA100 sm_80, 270W PL, Dual-NV12 NVLink 0-1 & 2-3 + PCIe Gen3x16 + 2x NUMA RAM) | 4x NVIDIA CMP 170HX 80GB (GA100 sm_80, 270W PL, Dual-NV12 NVLink 0-1 & 2-3 + PCIe Gen3x16 + 2x NUMA RAM) | 4x NVIDIA CMP 170HX 80GB (GA100 sm_80, 270W PL, Dual-NV12 NVLink 0-1 & 2-3 + PCIe Gen3x16 + 2x NUMA RAM) |
| Engine / 推理引擎 | dsv41-tp4-dgx-spark v1.0.1 (CUDA 13.5 Full-LTO + dsfront) | dsv41-tp4-nvlink-170hx v0.9.0 (vLLM nightly-87d2ad0e + Dual-NV12 HierNv12 INT6-Coal-v2 + HostKV NUMA-2x + LMCache MP) | dsv41-tp4-nvlink-170hx v0.9.1 (vLLM nightly-87d2ad0e + Dual-NV12 HierNv12 INT6-Coal-v2 + HostKV NUMA-2x + Compact Indexer >=52K + Parallel BPE Tokenizer) | dsv41-tp4-nvlink-170hx v0.9.2 (vLLM nightly-87d2ad0e + MqaLogits (4,2,1)+PrefillDB+T976 + Indexer CoalescedReader+L20Subcand+256MiB + HostKV NV12-96MiB + Parallel BPE) |
| Model / 模型 | deepseek-v4.1-flash | deepseek-ai/DeepSeek-V4.1-Flash ⚠️ | deepseek-ai/DeepSeek-V4.1-Flash ⚠️ | deepseek-ai/DeepSeek-V4.1-Flash ⚠️ |
| Quantization / 量化 | 100% Pure-FP8 E4M3 (BF16 embed/head & TP/L2 reduction) | Native DeepSeek-V4.1-Flash-1214 (MXFP4 MoE + MXFP8 dense/attn ue8m0, BF16 embed/head, INT8 lm_head, INT6/INT8 Dual-NV12 AR) ⚠️ | Native DeepSeek-V4.1-Flash-1214 (MXFP4 MoE + MXFP8 dense/attn ue8m0, BF16 embed/head, INT8 lm_head, INT6/INT8 Dual-NV12 AR) ⚠️ | Native DeepSeek-V4.1-Flash-1214 (MXFP4 MoE + MXFP8 dense/attn ue8m0, BF16 embed/head, INT8 lm_head, INT6/INT8 Dual-NV12 AR) ⚠️ |
| KV Quant / KV 缓存量化 | FP8 E4M3 window + MXFP4 compressed KV (native 1214) | FP8 E4M3 window + MXFP4 compressed KV (native 1214) + HostKV 2x NUMA mirror + LMCache 240GiB | FP8 E4M3 window + MXFP4 compressed KV (native 1214) + HostKV 2x NUMA mirror + LMCache 64GiB L1 + 120GiB L2 | FP8 E4M3 window + MXFP4 compressed KV (native 1214) + HostKV 2x NUMA mirror + LMCache 64GiB L1 + 120GiB L2 |
| Spec Decode / 投机解码 | DSpark 3-block MTP + Consensus PLD=12 + CF-MLP + CERT=2 | DSpark MTP k=5 + Adaptive Verification (decay=0.95) + TP-Local Top-p/Argmax | DSpark MTP k=5 + Adaptive Verification (decay=0.95) + TP-Local Top-p/Argmax | DSpark MTP k=5 + Adaptive Verification (decay=0.95) + TP-Local Top-p/Argmax |
| Thinking Param Resolved | both | both | both | both |
| Power / 功耗 (W) | 0.0 | 0.0 | 0.0 | 0.0 |
| URL | http://<cluster-host>:8000/v1 | http://127.0.0.1:8000/v1 | http://127.0.0.1:8000/v1 | http://127.0.0.1:8000/v1 |
| Notes / 备注 | Default lossless production mode (224 slots + 1x1M slot, GLP-40 armed, base model). Measured live on 4x DGX Spark production cluster (pure OpenAI HTTP client): C1 Think OFF 104.90 tok/s med, Think ON 97.98 tok/s med; Concurrency C1..C64 (633.8 agg / 723.7 overlap tok/s); Cold Prefill 4K..1M (998,252 tok @ 12,470 tok/s, warm 100.0% in 0.88s); Hard-20 20/20 OFF & ON; Structured 100% 1K & 64K. | Production v0.9.0 at 270W PL (max_num_seqs=32, max_num_batched_tokens=4096, 3.20M-7.07M active GPU/HostKV tokens, 1M max_model_len, pure OpenAI HTTP client on localhost:8000). | Production v0.9.1 at 270W PL: adds bit-exact parallel BPE tokenizer (32ch Rayon) + WRITER_FAST=1/READER_COMPACT=1 (READER_MIN_N=53248, 28.3x faster L24..L36 reader @ 1M). max_num_seqs=32, 3.20M-7.07M active KV, 1M context. | Production v0.9.2 at 270W PL: adds bit-exact (4,2,1) warp-tiled MqaLogits ragged prefill + prefill-only double-buf + TARGET_CTAS=976, coalesced compact reader, prefill L20 subcand top-k (>=64K), MAX_LOGITS_MB=256, NV12_STAGING_MB=96. max_num_seqs=32, 3.20M-7.07M active KV, 1M context. |
| Thinking Leak Count / 思考泄漏 | 0 | 0 | 0 | 0 |
| Cold Cache Violations / 冷缓存违规 | 0 | 0 | 0 | 0 |
| Usage Missing Count / usage 缺失 | 0 | 0 | 0 | 0 |
| Fairness Warnings / 公平性告警数 | 0 | 0 | 0 | 0 |

**Thinking Probe / 防偷开探针：**

- `4x-DGX-Spark-lossless`: ✅ ok=True, leaked=False — candidate=both; content='42'
- `4x-CMP-170HX-v0.9.0`: ✅ ok=True, leaked=False — candidate=both; content='42'
- `4x-CMP-170HX-v0.9.1`: ✅ ok=True, leaked=False — candidate=both; content='42'
- `4x-CMP-170HX-v0.9.2`: ✅ ok=True, leaked=False — candidate=both; content='42'

> **⚠️ 公平性提示：** `4x-CMP-170HX-v0.9.0` 的模型与参考不同（⚠️ Model mismatch）；`4x-CMP-170HX-v0.9.0` 的量化与参考不同（⚠️ Quantization mismatch）；`4x-CMP-170HX-v0.9.1` 的模型与参考不同（⚠️ Model mismatch）；`4x-CMP-170HX-v0.9.1` 的量化与参考不同（⚠️ Quantization mismatch）；`4x-CMP-170HX-v0.9.2` 的模型与参考不同（⚠️ Model mismatch）；`4x-CMP-170HX-v0.9.2` 的量化与参考不同（⚠️ Quantization mismatch）。跨模型/跨量化对比请在解读时扣除精度差异。

## 2. 单流 Decode 对比（C1 Decode）

单位：tok/s 为纯解码速率；TPOT / TTFT / TTFAT 为毫秒（ms）。区间为 min–max，括号内为 IQR。

### 2.1 Think OFF

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| Pure Decode tok/s (med) | 104.90 | 301.75 | 299.07 | 302.30 |
| E2E tok/s (med) | 101.41 | 293.52 | 287.97 | 294.05 |
| TPOT med (ms) | 9.53 ms | 3.32 ms | 3.34 ms | 3.31 ms |
| TTFT med (ms) | 167.05 ms | 51.23 ms | 67.16 ms | 50.78 ms |
| Chunk ITL p50 (ms) | 0.03 ms | 9.37 ms | 9.31 ms | 9.31 ms |
| Chunk ITL p95 (ms) | 39.98 ms | 10.25 ms | 10.18 ms | 10.19 ms |
| Chunk ITL p99 (ms) | 78.41 ms | 10.74 ms | 10.55 ms | 10.50 ms |
| Pure Decode med (min–max, IQR) | 104.90 (51.28–148.28, IQR 24.15) | 301.75 (256.49–442.79, IQR 76.05) | 299.07 (237.86–422.03, IQR 57.46) | 302.30 (255.29–442.02, IQR 74.82) |
| TTFAT med (ms) | 167.05 ms | 51.23 ms | 67.16 ms | 50.78 ms |
| Category `prose` pure decode med (tok/s) | 94.00 (51.28–95.66) | 271.75 (256.49–277.34) | 247.54 (237.86–280.84) | 260.70 (255.29–268.05) |
| Category `code` pure decode med (tok/s) | 113.85 (105.54–115.56) | 321.03 (308.49–334.69) | 308.07 (299.38–313.50) | 315.97 (312.67–325.55) |
| Category `json` pure decode med (tok/s) | 138.46 (138.00–148.28) | 436.37 (435.42–442.79) | 411.14 (410.84–422.03) | 427.37 (400.78–442.02) |
| Category `chinese` pure decode med (tok/s) | 99.74 (97.46–104.26) | 294.89 (285.98–295.01) | 294.16 (279.00–298.75) | 270.83 (270.04–291.93) |

### 2.2 Think ON

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| Pure Decode tok/s (med) | 97.98 | 296.51 | 282.84 | 276.76 |
| E2E tok/s (med) | 96.37 | 292.32 | 277.99 | 273.06 |
| TPOT med (ms) | 10.24 ms | 3.40 ms | 3.58 ms | 3.63 ms |
| TTFT med (ms) | 188.41 ms | 54.46 ms | 58.64 ms | 53.26 ms |
| Chunk ITL p50 (ms) | 0.03 ms | 9.37 ms | 9.29 ms | 9.44 ms |
| Chunk ITL p95 (ms) | 34.75 ms | 10.39 ms | 10.35 ms | 10.40 ms |
| Chunk ITL p99 (ms) | 78.28 ms | 10.83 ms | 10.79 ms | 10.74 ms |
| Pure Decode med (min–max, IQR) | 97.98 (84.92–128.64, IQR 22.21) | 296.51 (243.96–369.03, IQR 78.01) | 282.84 (234.52–372.03, IQR 105.81) | 276.76 (238.30–359.40, IQR 80.62) |
| TTFAT med (ms) | 10,657.0 ms | 3,425.0 ms | 3,730.6 ms | 3,386.7 ms |
| Category `prose` pure decode med (tok/s) | 87.60 (84.92–90.88) | 247.43 (243.96–247.67) | 239.43 (234.52–240.51) | 254.66 (238.30–255.86) |
| Category `code` pure decode med (tok/s) | 103.48 (103.37–112.80) | 325.46 (320.81–331.25) | 354.24 (314.95–372.03) | 331.46 (313.10–338.56) |
| Category `json` pure decode med (tok/s) | 121.60 (113.54–128.64) | 364.17 (324.51–369.03) | 344.92 (332.10–362.14) | 359.36 (297.11–359.40) |
| Category `chinese` pure decode med (tok/s) | 92.52 (90.48–92.58) | 258.65 (249.30–272.20) | 244.96 (241.76–250.73) | 246.48 (244.38–256.41) |

## 3. 并发吞吐与 Goodput SLO 对比（C1..C64）

单元格格式：`agg tok/s · overlap tok/s · per-stream med tok/s · TTFT p95 ms`。

### 3.1 Distinct Cold / 独立冷提示词

| Streams | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| 1 | 88.9 agg · 94.6 ovl · 94.6 med · TTFTp95 185ms | 240.0 agg · 250.9 ovl · 250.9 med · TTFTp95 51ms | 247.6 agg · 261.4 ovl · 261.4 med · TTFTp95 58ms | 236.9 agg · 248.0 ovl · 248.0 med · TTFTp95 52ms |
| 4 | 165.3 agg · 178.2 ovl · 44.5 med · TTFTp95 226ms | 552.2 agg · 625.8 ovl · 158.0 med · TTFTp95 175ms | 205.5 agg · 419.8 ovl · 104.6 med · TTFTp95 3313ms ⚠️ | 230.1 agg · 336.9 ovl · 60.7 med · TTFTp95 2363ms ⚠️ |
| 8 | 221.7 agg · 244.9 ovl · 29.7 med · TTFTp95 317ms | 813.3 agg · 955.0 ovl · 116.4 med · TTFTp95 291ms | 717.6 agg · 900.4 ovl · 115.3 med · TTFTp95 565ms | 770.7 agg · 922.4 ovl · 113.9 med · TTFTp95 349ms |
| 16 | 312.7 agg · 337.4 ovl · 20.7 med · TTFTp95 384ms | 1149.8 agg · 1366.3 ovl · 85.3 med · TTFTp95 430ms | 1189.5 agg · 1353.8 ovl · 84.5 med · TTFTp95 365ms | 1157.6 agg · 1356.8 ovl · 84.7 med · TTFTp95 429ms |
| 32 | 437.2 agg · 481.6 ovl · 15.1 med · TTFTp95 696ms | 1592.9 agg · 1868.7 ovl · 57.9 med · TTFTp95 791ms | 1590.1 agg · 1852.2 ovl · 57.7 med · TTFTp95 754ms | 1629.8 agg · 1874.5 ovl · 58.4 med · TTFTp95 663ms |
| 64 | 633.8 agg · 723.7 ovl · 11.2 med · TTFTp95 1788ms ⚠️ | 1393.3 agg · 0.0 ovl · 48.9 med · TTFTp95 7294ms ⚠️ | 1171.9 agg · 0.0 ovl · 45.7 med · TTFTp95 9468ms ⚠️ | 1113.5 agg · 0.0 ovl · 39.3 med · TTFTp95 10068ms ⚠️ |

**Goodput SLO（最大通过流数及达标吞吐）**

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| SLO max_streams | 32 | 32 | 32 | 32 |
| SLO agg_tok_s | 437.22 | 1,592.9 | 1,590.1 | 1,629.8 |
| SLO per_stream_tok_s | 15.08 | 57.87 | 57.73 | 58.35 |
| SLO ttft_p95_s | 0.696 | 0.791 | 0.754 | 0.663 |
| SLO rps | 1.71 | 6.22 | 6.21 | 6.37 |

### 3.2 Shared Prefix / 共享前缀

| Streams | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| 1 | 85.4 agg · 91.2 ovl · 91.2 med · TTFTp95 202ms | 194.9 agg · 231.5 ovl · 231.5 med · TTFTp95 212ms | 199.9 agg · 243.3 ovl · 243.3 med · TTFTp95 233ms | 209.0 agg · 251.0 ovl · 251.0 med · TTFTp95 209ms |
| 4 | 151.5 agg · 167.1 ovl · 42.3 med · TTFTp95 456ms | 445.4 agg · 582.8 ovl · 152.3 med · TTFTp95 578ms | 437.8 agg · 593.6 ovl · 149.8 med · TTFTp95 579ms | 431.1 agg · 571.3 ovl · 146.9 med · TTFTp95 572ms |
| 8 | 198.8 agg · 219.3 ovl · 27.1 med · TTFTp95 988ms | 621.7 agg · 825.6 ovl · 106.2 med · TTFTp95 963ms | 621.2 agg · 831.8 ovl · 104.3 med · TTFTp95 946ms | 630.2 agg · 842.5 ovl · 107.9 med · TTFTp95 931ms |
| 16 | 283.4 agg · 317.6 ovl · 19.6 med · TTFTp95 1738ms | 823.7 agg · 1132.6 ovl · 69.8 med · TTFTp95 1800ms | 516.0 agg · 717.0 ovl · 38.3 med · TTFTp95 3639ms ⚠️ | 507.6 agg · 700.1 ovl · 38.1 med · TTFTp95 3660ms ⚠️ |
| 32 | 424.3 agg · 475.7 ovl · 14.9 med · TTFTp95 1871ms ⚠️ | 1024.1 agg · 1493.1 ovl · 46.5 med · TTFTp95 3622ms ⚠️ | 777.4 agg · 1147.2 ovl · 31.2 med · TTFTp95 6182ms ⚠️ | 767.3 agg · 1388.9 ovl · 45.4 med · TTFTp95 6276ms ⚠️ |
| 64 | 577.7 agg · 659.3 ovl · 10.1 med · TTFTp95 4453ms ⚠️ | 960.5 agg · 0.0 ovl · 36.1 med · TTFTp95 12214ms ⚠️ | 952.7 agg · 0.0 ovl · 36.7 med · TTFTp95 12553ms ⚠️ | 962.6 agg · 0.0 ovl · 35.6 med · TTFTp95 12127ms ⚠️ |

**Goodput SLO（最大通过流数及达标吞吐）**

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| SLO max_streams | 16 | 16 | 8 | 8 |
| SLO agg_tok_s | 283.44 | 823.67 | 621.16 | 630.23 |
| SLO per_stream_tok_s | 19.57 | 69.79 | 104.28 | 107.94 |
| SLO ttft_p95_s | 1.738 | 1.800 | 0.946 | 0.931 |
| SLO rps | 1.11 | 3.22 | 2.43 | 2.46 |

## 4. 上下文深度 4K → 1M 对比（Prefill & Depth Decode）

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| max_ctx_limit | 1048576 | 1048576 | 1048576 | 1048576 |
| max_passed_tokens (Max Verified Context) | 998252 | 998252 | 998252 | 998252 |
| aligned | False | False | False | False |

### 4.1 Cold Prefill / 冷预填（`cached_tokens == 0`）

| Depth | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| 4K | 9639.7 tok/s · TTFT 0.417s · 4015 ptok | 12753.1 tok/s · TTFT 0.315s · 4015 ptok | 12995.3 tok/s · TTFT 0.309s · 4015 ptok | 12865.5 tok/s · TTFT 0.312s · 4015 ptok |
| 8K | 11747.8 tok/s · TTFT 0.695s · 8163 ptok | 13949.2 tok/s · TTFT 0.585s · 8163 ptok | 14413.5 tok/s · TTFT 0.566s · 8163 ptok | 14549.8 tok/s · TTFT 0.561s · 8163 ptok |
| 16K | 13844.6 tok/s · TTFT 1.163s · 16105 ptok | 14397.2 tok/s · TTFT 1.119s · 16105 ptok | 15210.7 tok/s · TTFT 1.059s · 16105 ptok | 15136.4 tok/s · TTFT 1.064s · 16105 ptok |
| 32K | 13302.0 tok/s · TTFT 2.437s · 32418 ptok | 13447.4 tok/s · TTFT 2.411s · 32418 ptok | 14192.2 tok/s · TTFT 2.284s · 32418 ptok | 14265.3 tok/s · TTFT 2.273s · 32418 ptok |
| 64K | 13011.1 tok/s · TTFT 5.003s · 65101 ptok | 14450.4 tok/s · TTFT 4.505s · 65101 ptok | 15508.6 tok/s · TTFT 4.198s · 65101 ptok | 15591.0 tok/s · TTFT 4.176s · 65101 ptok |
| 128K | 12735.2 tok/s · TTFT 10.179s · 129635 ptok | 14065.8 tok/s · TTFT 9.216s · 129635 ptok | 14768.5 tok/s · TTFT 8.778s · 129635 ptok | 14971.2 tok/s · TTFT 8.659s · 129635 ptok |
| 256K | 13011.8 tok/s · TTFT 19.897s · 258901 ptok | 12930.1 tok/s · TTFT 20.023s · 258901 ptok | 13664.8 tok/s · TTFT 18.947s · 258901 ptok | 14013.9 tok/s · TTFT 18.475s · 258901 ptok |
| 512K | 12805.2 tok/s · TTFT 40.468s · 518196 ptok | 11297.7 tok/s · TTFT 45.867s · 518196 ptok | 11812.1 tok/s · TTFT 43.870s · 518196 ptok | 12436.3 tok/s · TTFT 41.668s · 518196 ptok |
| 1M | 12470.0 tok/s · TTFT 80.052s · 998252 ptok | 8836.7 tok/s · TTFT 112.967s · 998252 ptok | 9187.7 tok/s · TTFT 108.651s · 998252 ptok | 10344.5 tok/s · TTFT 96.500s · 998252 ptok |

### 4.2 Warm Cache / 热缓存复用

| Depth | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| 4K | TTFT 0.1947s · hit 96.0% | TTFT 0.2108s · hit 77.2% | TTFT 0.2051s · hit 77.2% | TTFT 0.2225s · hit 77.2% |
| 8K | TTFT 0.2339s · hit 98.0% | TTFT 0.2320s · hit 88.2% | TTFT 0.2388s · hit 88.2% | TTFT 0.2074s · hit 88.2% |
| 16K | TTFT 0.1973s · hit 99.0% | TTFT 0.2053s · hit 95.6% | TTFT 0.1670s · hit 95.6% | TTFT 0.1578s · hit 95.6% |
| 32K | TTFT 0.2020s · hit 99.5% | TTFT 0.3995s · hit 98.0% | TTFT 0.2694s · hit 98.0% | TTFT 0.2572s · hit 98.0% |
| 64K | TTFT 0.2153s · hit 99.8% | TTFT 0.4280s · hit 99.1% | TTFT 0.1828s · hit 99.1% | TTFT 0.1720s · hit 99.1% |
| 128K | TTFT 0.2287s · hit 99.9% | TTFT 0.7225s · hit 99.6% | TTFT 0.2034s · hit 99.6% | TTFT 0.2305s · hit 99.6% |
| 256K | TTFT 0.3825s · hit 99.9% | TTFT 1.3293s · hit 99.7% | TTFT 0.2996s · hit 99.7% | TTFT 0.2999s · hit 99.7% |
| 512K | TTFT 0.4434s · hit 100.0% | TTFT 2.6032s · hit 100.0% | TTFT 0.3143s · hit 100.0% | TTFT 0.3074s · hit 100.0% |
| 1M | TTFT 0.8768s · hit 100.0% | TTFT 5.0276s · hit 99.9% | TTFT 0.6722s · hit 99.9% | TTFT 0.6307s · hit 99.9% |

### 4.3 Depth Decode / 深度解码

| Depth | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| 4K | 81.4 tok/s · TPOT 12.28ms · 128 ctok | 218.5 tok/s · TPOT 4.58ms · 128 ctok | 212.5 tok/s · TPOT 4.71ms · 128 ctok | 211.0 tok/s · TPOT 4.74ms · 128 ctok |
| 8K | 85.0 tok/s · TPOT 11.77ms · 128 ctok | 236.2 tok/s · TPOT 4.23ms · 128 ctok | 220.0 tok/s · TPOT 4.54ms · 128 ctok | 214.0 tok/s · TPOT 4.67ms · 128 ctok |
| 16K | 81.4 tok/s · TPOT 12.29ms · 128 ctok | 221.2 tok/s · TPOT 4.52ms · 128 ctok | 228.0 tok/s · TPOT 4.39ms · 128 ctok | 210.1 tok/s · TPOT 4.76ms · 128 ctok |
| 32K | 73.7 tok/s · TPOT 13.56ms · 116 ctok | 210.8 tok/s · TPOT 4.74ms · 128 ctok | 205.1 tok/s · TPOT 4.88ms · 128 ctok | 203.6 tok/s · TPOT 4.91ms · 128 ctok |
| 64K | 79.6 tok/s · TPOT 12.57ms · 128 ctok | 205.5 tok/s · TPOT 4.87ms · 128 ctok | 207.4 tok/s · TPOT 4.82ms · 128 ctok | 187.3 tok/s · TPOT 5.34ms · 128 ctok |
| 128K | 79.5 tok/s · TPOT 12.58ms · 128 ctok | 190.1 tok/s · TPOT 5.26ms · 121 ctok | 203.1 tok/s · TPOT 4.92ms · 128 ctok | 205.7 tok/s · TPOT 4.86ms · 128 ctok |
| 256K | 79.4 tok/s · TPOT 12.59ms · 126 ctok | 200.2 tok/s · TPOT 4.99ms · 128 ctok | 188.3 tok/s · TPOT 5.31ms · 110 ctok | 221.2 tok/s · TPOT 4.52ms · 128 ctok |
| 512K | 73.8 tok/s · TPOT 13.56ms · 114 ctok | 193.6 tok/s · TPOT 5.16ms · 128 ctok | 188.9 tok/s · TPOT 5.30ms · 126 ctok | 200.6 tok/s · TPOT 4.98ms · 120 ctok |
| 1M | 23.0 tok/s · TPOT 43.57ms · 120 ctok | 163.5 tok/s · TPOT 6.12ms · 103 ctok | 174.1 tok/s · TPOT 5.74ms · 116 ctok | 193.1 tok/s · TPOT 5.18ms · 128 ctok |

## 5. 多轮 Agent 增量缓存对比（6-Turn Coding Agent）

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| init_ctx_target | 16000 | 16000 | 16000 | 16000 |
| tool_append_target | 3000 | 3000 | 3000 | 3000 |
| Avg follow-up cache hit % | 86.34 | 84.46 | 84.46 | 84.46 |
| Avg follow-up TTFT (ms) | 420.16 | 486.50 | 400.55 | 395.85 |
| Final prompt tokens | 34026 | 34027 | 34027 | 34026 |

**Per-turn detail / 每轮明细**

| Turn | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| Turn 1 | hit 0.0% · TTFT 1126ms · 89.3 tok/s · 15816 ptok | hit 0.0% · TTFT 1087ms · 241.7 tok/s · 15817 ptok | hit 0.0% · TTFT 1044ms · 245.9 tok/s · 15817 ptok | hit 0.0% · TTFT 1035ms · 196.7 tok/s · 15816 ptok |
| Turn 2 | hit 82.0% · TTFT 399ms · 110.2 tok/s · 19453 ptok | hit 79.0% · TTFT 445ms · 292.6 tok/s · 19454 ptok | hit 79.0% · TTFT 383ms · 271.9 tok/s · 19454 ptok | hit 79.0% · TTFT 377ms · 315.0 tok/s · 19453 ptok |
| Turn 3 | hit 84.8% · TTFT 415ms · 105.0 tok/s · 23099 ptok | hit 84.2% · TTFT 416ms · 357.0 tok/s · 23100 ptok | hit 84.2% · TTFT 318ms · 295.3 tok/s · 23100 ptok | hit 84.2% · TTFT 319ms · 378.7 tok/s · 23099 ptok |
| Turn 4 | hit 86.9% · TTFT 390ms · 99.8 tok/s · 26742 ptok | hit 84.2% · TTFT 557ms · 348.5 tok/s · 26743 ptok | hit 84.2% · TTFT 482ms · 320.1 tok/s · 26743 ptok | hit 84.2% · TTFT 466ms · 373.9 tok/s · 26742 ptok |
| Turn 5 | hit 88.4% · TTFT 412ms · 106.1 tok/s · 30386 ptok | hit 87.6% · TTFT 430ms · 263.9 tok/s · 30387 ptok | hit 87.6% · TTFT 341ms · 368.0 tok/s · 30387 ptok | hit 87.6% · TTFT 338ms · 392.1 tok/s · 30386 ptok |
| Turn 6 | hit 89.7% · TTFT 485ms · 113.6 tok/s · 34026 ptok | hit 87.3% · TTFT 585ms · 250.9 tok/s · 34027 ptok | hit 87.3% · TTFT 479ms · 348.8 tok/s · 34027 ptok | hit 87.3% · TTFT 479ms · 409.8 tok/s · 34026 ptok |

## 6. 质量与长输出退化对比（Hard-20, RULER, Structured, 4K Degeneration）

### 6.1 Hard-20 综合推理

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| Think OFF pass_rate | 100.0% | 100.0% | 100.0% | 100.0% |
| Think ON pass_rate | 100.0% | 100.0% | 100.0% | 100.0% |
| Quality delta % | 0.00 | 0.00 | 0.00 | 0.00 |
| Think OFF avg TTFT ms | 78.0 | 53.7 | 54.4 | 52.6 |
| Think OFF avg TTFAT ms | 78.0 | 53.7 | 54.4 | 52.6 |
| Think OFF avg think tok | 0.0 | 0.0 | 0.0 | 0.0 |
| Think OFF avg ans tok | 98.0 | 97.9 | 91.5 | 89.7 |
| Think OFF avg wall s | 0.82 | 0.28 | 0.27 | 0.26 |
| Think OFF med tok/s | 132.46 | 439.29 | 434.18 | 428.58 |
| Think ON avg TTFT ms | 77.8 | 54.5 | 53.5 | 53.2 |
| Think ON avg TTFAT ms | 659.8 | 238.4 | 255.8 | 219.4 |
| Think ON avg think tok | 60.1 | 58.0 | 62.7 | 53.9 |
| Think ON avg ans tok | 42.8 | 40.4 | 43.4 | 41.0 |
| Think ON avg wall s | 0.96 | 0.33 | 0.35 | 0.31 |
| Think ON med tok/s | 115.32 | 357.98 | 371.15 | 360.77 |

### 6.2 RULER 长上下文检索

| Depth | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| 16K | 100.0% (OK) · niah4 4/4 · var True · agg True · multihop True | 100.0% (OK) · niah4 4/4 · var True · agg True · multihop True | 100.0% (OK) · niah4 4/4 · var True · agg True · multihop True | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ |
| 32K | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ |
| 64K | 100.0% (OK) · niah4 4/4 · var True · agg True · multihop True | 100.0% (OK) · niah4 4/4 · var True · agg True · multihop True | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ |
| 128K | 100.0% (OK) · niah4 4/4 · var True · agg True · multihop True | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ |
| 256K | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 75.0% (OK) · niah4 4/4 · var True · agg False · multihop True ⚠️ | 68.8% (OK) · niah4 3/4 · var True · agg False · multihop True ⚠️ |

### 6.3 Structured / 结构化与工具调用

| Config | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| short_1k_think_off | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) |
| short_1k_think_on | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) |
| long_64k_think_off | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) |
| long_64k_think_on | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) | adherence 100.0% · JSON 5/5 (schema 5) · Tool 5/5 (schema 5) |

### 6.4 4K 长输出防退化（Long Degeneration）

| Item | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| tech_handbook_en | 43.1 tok/s · 3588 ctok · dup4 0.49% · dup8 0.00% · lineRep 1 · finish=stop | 248.7 tok/s · 3409 ctok · dup4 0.28% · dup8 0.00% · lineRep 1 · finish=stop | 249.8 tok/s · 3144 ctok · dup4 0.40% · dup8 0.00% · lineRep 1 · finish=stop | 218.3 tok/s · 3336 ctok · dup4 0.24% · dup8 0.00% · lineRep 1 · finish=stop |
| code_system_en | 74.8 tok/s · 3729 ctok · dup4 6.48% · dup8 0.74% · lineRep 1 · finish=stop | 482.1 tok/s · 4096 ctok · dup4 13.27% · dup8 4.55% · lineRep 1 · finish=length | 471.8 tok/s · 4096 ctok · dup4 8.65% · dup8 1.85% · lineRep 2 · finish=length | 492.1 tok/s · 4096 ctok · dup4 12.06% · dup8 2.64% · lineRep 1 · finish=length |
| tech_guide_zh | 66.2 tok/s · 2734 ctok · dup4 3.54% · dup8 0.29% · lineRep 1 · finish=stop | 255.4 tok/s · 4045 ctok · dup4 5.51% · dup8 0.41% · lineRep 1 · finish=stop | 262.9 tok/s · 3272 ctok · dup4 4.58% · dup8 0.36% · lineRep 1 · finish=stop | 251.6 tok/s · 4096 ctok · dup4 5.08% · dup8 0.33% · lineRep 1 · finish=length |

## 7. 跨设备精度等价性对账（Logprobs KL / JSD / Top-1 vs Reference）

分级标准：**Lossless/Near-Exact** `KL < 0.005`；**Mild Quant Shift** `0.005 ≤ KL ≤ 0.03`；**Noticeable Drift** `KL > 0.03`。仅比较匹配前缀 token（保证相同 KV 上下文），`First-tok KL` 为 `j = 0` 的纯预填 logit 分歧。

| Metric / 指标 | 4x-DGX-Spark-lossless | 4x-CMP-170HX-v0.9.0 | 4x-CMP-170HX-v0.9.1 | 4x-CMP-170HX-v0.9.2 |
| --- | --- | --- | --- | --- |
| Status | OK | OK | OK | OK |
| Matched prefix tokens | 1836 | 703 | 532 | 535 |
| Exact prefix match mean tok | 102.00 | 38.28 | 28.72 | 28.89 |
| First-tok KL (nats) | 0.00000 | 0.10079 | 0.07200 | 0.11116 |
| Forward KL mean (nats) | 0.00000 | 0.01387 | 0.01406 | 0.01315 |
| JSD mean (nats) | 0.00000 | 0.00318 | 0.00320 | 0.00307 |
| Top-1 match % | 100.00 | 98.01 | 97.18 | 97.20 |
| Ref PPL | 1.104 | 1.104 | 1.104 | 1.104 |
| Cand PPL | 1.104 | 1.093 | 1.102 | 1.100 |
| PPL delta (cand - ref) | +0.000 | -0.011 | -0.003 | -0.004 |
| Top logprobs | 20 | 20 | 20 | 20 |
| Verdict / 精度分级 | ✅ Lossless/Near-Exact | 🟡 Mild Quant Shift | 🟡 Mild Quant Shift | 🟡 Mild Quant Shift |

**Per-category KL/JSD breakdown / 分类明细：**

| Device | Category | Matched tokens | Forward KL | JSD | Top-1 match | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 4x-DGX-Spark-lossless | en_short | 997 | 0.00000 | 0.00000 | 100.00% | ✅ Lossless/Near-Exact |
| 4x-CMP-170HX-v0.9.0 | en_short | 339 | 0.01006 | 0.00246 | 97.35% | 🟡 Mild Quant Shift |
| 4x-CMP-170HX-v0.9.1 | en_short | 238 | 0.01800 | 0.00419 | 95.80% | 🟡 Mild Quant Shift |
| 4x-CMP-170HX-v0.9.2 | en_short | 201 | 0.01431 | 0.00343 | 95.02% | 🟡 Mild Quant Shift |
| 4x-DGX-Spark-lossless | long_16k | 351 | 0.00000 | 0.00000 | 100.00% | ✅ Lossless/Near-Exact |
| 4x-CMP-170HX-v0.9.0 | long_16k | 129 | 0.03024 | 0.00657 | 98.45% | 🔴 Noticeable Drift |
| 4x-CMP-170HX-v0.9.1 | long_16k | 101 | 0.01204 | 0.00267 | 98.02% | 🟡 Mild Quant Shift |
| 4x-CMP-170HX-v0.9.2 | long_16k | 99 | 0.01518 | 0.00350 | 97.98% | 🟡 Mild Quant Shift |
| 4x-DGX-Spark-lossless | zh_short | 488 | 0.00000 | 0.00000 | 100.00% | ✅ Lossless/Near-Exact |
| 4x-CMP-170HX-v0.9.0 | zh_short | 235 | 0.01038 | 0.00237 | 98.72% | 🟡 Mild Quant Shift |
| 4x-CMP-170HX-v0.9.1 | zh_short | 193 | 0.01027 | 0.00227 | 98.45% | 🟡 Mild Quant Shift |
| 4x-CMP-170HX-v0.9.2 | zh_short | 235 | 0.01129 | 0.00259 | 98.72% | 🟡 Mild Quant Shift |
