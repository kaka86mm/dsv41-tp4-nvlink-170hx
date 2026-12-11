# 显存账本、移植细节与负向实验记录

[English](OPTIMIZATION.md) · 简体中文

本文档记录在 4× CMP 170HX 80GB（双 NV12 + 跨路 QPI）上调优 `DeepSeek-V4.1-Flash`（`canoziia/vllm-sm80`）的精确显存账本、移植要点、踩坑记录以及**所有实测否决的负向实验**。

---

## 1. 精确显存账本（单卡实际可用 `79.30 GiB`）

80 GB 标称卡（`81,920 MiB`）扣除 ECC 与驱动保留后，实际可用上限为 **`79.30 GiB`（`81,203 MiB`）**：

| 占用项 | 单卡显存 | 说明 |
|---|---:|---|
| 模型权重（TP4） | `72.66 GiB` | `tp4_fused` 已默认开启 `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`（视觉塔+aligner `0.904 GiB` 与文本 embed `0.308 GiB` 均已卸载） |
| GPU L0 KV 池（`VLLM_KV_CACHE_MEMORY=1300000000`） | `1.21 GiB` | `1,190,368–1,411,079` 活跃 tokens（`1.14×–1.35×` 1M 上下文；1M 硬校验下限为 `1.12 GiB` / `1.22 GB`） |
| CUDA Graphs（50 主图 + 10 DSpark 图） | `1.52 GiB` | 密集分桶 `1,2,3,4,6,8,12,16,24,32:2-5`（相比 30 组 2 次幂图仅增加 `+0.23 GiB`） |
| `HierNv12 v6` 缓冲（`<=32 MiB`） | `0.20 GiB` | `208.3 MiB/GPU`（`shm=153.5 MiB`） |
| LMCache L1 64 GiB SHM 页表 | `0.26 GiB` | **实测规律**：`engine_driven` SHM 下 `cudaHostRegister` 每 1 GiB L1 内存占每张卡 **`~4.2 MiB` GPU MMU 页表** |
| CUDA 上下文 + NVLink IPC 对端映射 | `~1.60 GiB` | 含约 `488 MiB` 同孤岛对端 IPC 映射 |
| **空闲态 / 512K+c=32 峰值** | **`80.1 / 80.9 GiB`** | **0 OOM / 0 `expandable_segments` 重试** |

---

## 2. `HierNv12 v6` 适配 PyTorch 2.14 / CUDA 13.2 / Python 3.14

移植 `host_shm_all_reduce.py` 到 `ghcr.io/canoziia/vllm-sm80:latest` 需做 3 处源码级改动：

1. **升级 C++20 编译标准**：PyTorch 2.14 头文件强制要求 `-std=c++20`（替换 `-std=c++17`）。
2. **清理 CUDA 头文件依赖**：用 `#include <c10/cuda/CUDAStream.h>` 与 `c10::cuda::getCurrentCUDAStream` 替换 `ATen/cuda/CUDAContext.h`（避免缺失 `cusparse.h` 与 CUDA 13.2 头文件遮蔽）。
3. **移除旧依赖**：删除镜像内不存在的 `vllm.sm80.distributed.pcie_p2p` 导入。

### 相对 PyNCCL 微基准实测（4× CMP 170HX 双 NV12 + QPI）

- 位级一致性校验（BF16/FP32 及原地 10–20 MB）：**`rank_bit_diff = 0`**
- AllReduce 提速：**10 KB `4.59×`**、**60 KB `2.97×`**、**20–30 MB `2.02×`**
- AllGather 提速：**16 KB/rank `3.00×`**、**4 MB/rank `1.44×`**

---

## 3. 部署踩坑全记录

1. **上游 `pcie_dma_ring.py:302` 无跨路 P2P 崩溃**：
   - 无跨 QPI P2P 时 `logger.info_once(..., all_ok)` 报 `TypeError: unhashable type: 'list'`。
   - **解法**：固定 `VLLM_DSV41_PREFILL_DMA_RING=0` + `VLLM_DSV41_PREFILL_ROW_SHARD=0`，走 `_run_layers_prefill_ar_overlap` + `HierNv12 v6`。
2. **`/dev/shm/lmcache_l1_pool_dsv41` 残留导致静默回退非 SHM**：
   - 容器异常退出若残留 root 属主 SHM 文件，新 `lmcache-server` 会静默退回普通内存模式，导致 8 分钟后 vLLM 报 `Multi-group CUDA engine_driven mode requires SHM transport`。
   - **解法**：`ops/start-tp4.sh` 停容器后执行 `sudo rm -f /dev/shm/lmcache_l1_pool_dsv41 /dev/shm/psm_* /dev/shm/sem.mp-*`。
3. **宿主机定时任务静默重置功耗墙**：
   - 若宿主机装有定时功耗保活 timer（如每 10 分钟重设 230 W），手动 `nvidia-smi -pl 270` 会在压测途中被悄悄拉回 230 W。需同步更新 timer 脚本（见 `ops/cap-refresh.sh`）并在压测后核查 `nvidia-smi` 的 `power.limit`。
4. **Engram 锁页表 NUMA 亲和性**：
   - 设 `VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE=0` + `VLLM_DSV41_ENGRAM_NUMA_BIND=1`，每张卡的 `23.60 GiB` Engram 表严格绑定本卡 PCIe NUMA 节点，避免预填跨 QPI 读表。

---

## 4. 负向实验（实测排除的方向）

| 实验项 | 结论 | 实测原因 |
|---|---|---|
| `VLLM_DSV41_HOST_KV_OFFLOAD=1` | **否决** | PCIe Gen3 + QPI 下冷预填倒退 **-22% ~ -24%**，且 `code c=8` 混合并发报 `CUDA error: unknown error`。 |
| `VLLM_MAX_NUM_BATCHED_TOKENS=4096` | **否决** | 即便将 KV 压到 `1.40 GB`（空闲余量 1.5 GiB），4K 预填峰值激活仍 OOM；且 `4096×5120×2=40 MiB` 超过默认 32 MiB `HOST_ALLREDUCE_MAX_SIZE`。`3072` 为 80G 纯 TP4 硬上限。 |
| `LMCACHE_L1_SIZE_GB=128` | **否决** | `cudaHostRegister` 页表吃掉 `~536 MiB/卡`，叠加 50 组图与 `>=1.30 GB` KV 压穿显存上限；`64 GiB` 为零 OOM 甜点。 |
| `VLLM_HIER_AR_FLAT_MAX=65536` | **否决** | `c=1..8` `code/counting` 略慢于 `32768`。 |
| 解锁 128-SM 卡降压超频（`+225/1590`、`+150/1560`） | **否决** | 四卡虽以 16/16 零错通过热机全显存（HBM 60–62°C）+ `329,360` 次位级 GEMM，但上 vLLM 真实混合算子后，其中一张解锁 128-SM 卡在两档偏置均触发 `Xid 172/48`（GPC SRAM 不可纠正 ECC 错）。TP=4 同步受木桶效应制约，**默认 V/F + 270W** 为零 Xid 生产最优解。 |
