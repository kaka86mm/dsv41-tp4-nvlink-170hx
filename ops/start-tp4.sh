#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${REPO_DIR}/.env}"

if [ ! -f "${ENV_FILE}" ]; then
  echo "ERROR: ${ENV_FILE} not found. Copy ops/env.example to .env and configure it first." >&2
  exit 1
fi

# shellcheck disable=SC1090
source "${ENV_FILE}"

OVERLAY_DIR="${OVERLAY_DIR:-${REPO_DIR}/overlays}"
mkdir -p "${VLLM_CACHE}/tmp" "${LMCACHE_L2_PATH}"

if [ -n "${GPU_POWER_LIMIT_W:-}" ]; then
  sudo nvidia-smi -pm 1 >/dev/null 2>&1 || true
  sudo nvidia-smi -pl "${GPU_POWER_LIMIT_W}" >/dev/null 2>&1 || true
fi

# Stop engine before lmcache-server and clear stale root-owned SHM segments
docker rm -f deepseek-v4.1-flash-tp4 2>/dev/null || true
docker rm -f deepseek-v4.1-flash-tp4-lmcache 2>/dev/null || true
sudo rm -f /dev/shm/lmcache_l1_pool_dsv41 /dev/shm/psm_* /dev/shm/sem.mp-* /dev/shm/vllm_dsv41_host_kv_*.bin 2>/dev/null || true

docker run -d \
  --name deepseek-v4.1-flash-tp4-lmcache \
  --restart no \
  --network host \
  --ipc host \
  --pid host \
  --security-opt label=disable \
  --security-opt apparmor=unconfined \
  -e PYTHONUNBUFFERED=1 \
  -v "${LMCACHE_L2_PATH}:/lmcache-l2" \
  --entrypoint lmcache \
  "${LMCACHE_IMAGE}" \
  server \
  --host=127.0.0.1 \
  --port=5556 \
  --http-host=127.0.0.1 \
  --http-port=18556 \
  --chunk-size=1024 \
  --separate-object-groups \
  --supported-transfer-mode=engine_driven \
  --shm-name=lmcache_l1_pool_dsv41 \
  --no-l1-use-lazy \
  --l1-size-gb="${LMCACHE_L1_SIZE_GB:-64}" \
  --eviction-policy=LRU \
  --max-workers=8 \
  --l2-adapter='{"type":"fs_native","base_path":"/lmcache-l2","num_workers":2,"use_odirect":false,"max_capacity_gb":500,"adopt_existing":true,"eviction":{"eviction_policy":"LRU"}}'

for _ in $(seq 1 60); do
  curl -fsS http://127.0.0.1:18556/status >/dev/null 2>&1 && break
  sleep 2
done

docker run -d \
  --name deepseek-v4.1-flash-tp4 \
  --restart no \
  --network host \
  --ipc host \
  --pid host \
  --privileged \
  --gpus all \
  --security-opt label=disable \
  --security-opt apparmor=unconfined \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=1048576:1048576 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_P2P_LEVEL=NVL \
  -e VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192 \
  -e VLLM_DSV41_OPT_PROFILE="${VLLM_DSV41_OPT_PROFILE:-auto}" \
  -e VLLM_DSV41_HOST_KV_OFFLOAD="${VLLM_DSV41_HOST_KV_OFFLOAD:-0}" \
  -e VLLM_DSV41_OFFLOAD_VISION_EMBED="${VLLM_DSV41_OFFLOAD_VISION_EMBED:-1}" \
  -e VLLM_DSV41_PREFILL_DMA_RING=0 \
  -e VLLM_DSV41_PREFILL_ROW_SHARD=0 \
  -e VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE=0 \
  -e VLLM_DSV41_ENGRAM_NUMA_BIND=1 \
  -e VLLM_DSV41_METADATA_SHARE_PADDED="${VLLM_DSV41_METADATA_SHARE_PADDED:-1}" \
  -e VLLM_DSV41_DECODE_REQ_SIZES="${VLLM_DSV41_DECODE_REQ_SIZES:-1,2,3,4,6,8,12,16,24,32}" \
  -e VLLM_DSV41_SUBWIDTH_GRAPHS="${VLLM_DSV41_SUBWIDTH_GRAPHS:-1,2,3,4,6,8,12,16,24,32:2-5}" \
  -e VLLM_DSV41_MIXED_SPEC_FULL_GRAPH="${VLLM_DSV41_MIXED_SPEC_FULL_GRAPH:-1}" \
  -e VLLM_DSV41_MIXED_SPEC_TOKENS="${VLLM_DSV41_MIXED_SPEC_TOKENS:-16,24,32,40,48,64,80,96,128,160,192}" \
  -e VLLM_HOST_ALLREDUCE="${VLLM_HOST_ALLREDUCE:-1}" \
  -e VLLM_HOST_ALLREDUCE_MAX_SIZE="${VLLM_HOST_ALLREDUCE_MAX_SIZE:-33554432}" \
  -e VLLM_HIER_AR_FLAT_MAX="${VLLM_HIER_AR_FLAT_MAX:-32768}" \
  -e VLLM_HIER_AR_SPLIT_PCT="${VLLM_HIER_AR_SPLIT_PCT:-50}" \
  -e VLLM_HIER_AR_H1_MAX="${VLLM_HIER_AR_H1_MAX:-2097152}" \
  -e VLLM_HIER_AR_H1_BLOCKS="${VLLM_HIER_AR_H1_BLOCKS:-16}" \
  -e VLLM_HIER_AR_H1_INT8_MIN="${VLLM_HIER_AR_H1_INT8_MIN:-245760}" \
  -e VLLM_HIER_AR_H1_INT8_FD_MIN="${VLLM_HIER_AR_H1_INT8_FD_MIN:-1572864}" \
  -e VLLM_HIER_AR_H1_INT8_BLOCKS="${VLLM_HIER_AR_H1_INT8_BLOCKS:-32}" \
  -e VLLM_HIER_AR_H1_FD_BLOCKS="${VLLM_HIER_AR_H1_FD_BLOCKS:-24}" \
  -e VLLM_HIER_AR_H2_CHUNKS="${VLLM_HIER_AR_H2_CHUNKS:-6}" \
  -e VLLM_HIER_AR_H2_BLOCKS="${VLLM_HIER_AR_H2_BLOCKS:-24}" \
  -e VLLM_HIER_AR_H2_INT8="${VLLM_HIER_AR_H2_INT8:-1}" \
  -e VLLM_HIER_AG_MAX_SIZE="${VLLM_HIER_AG_MAX_SIZE:-4194304}" \
  -e PYTHONUNBUFFERED=1 \
  -e TMPDIR=/root/.cache/tmp \
  -v "${MODEL_ROOT}:/models:ro" \
  -v "${VLLM_CACHE}:/root/.cache" \
  -v "${OVERLAY_DIR}/host_shm_all_reduce.py:/usr/local/lib/python3.14/dist-packages/vllm/distributed/device_communicators/host_shm_all_reduce.py:ro" \
  -v "${OVERLAY_DIR}/cuda_communicator.py:/usr/local/lib/python3.14/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py:ro" \
  -v "${OVERLAY_DIR}/model.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/nvidia/model.py:ro" \
  "${VLLM_IMAGE}" \
  "/models/${DSV41_MODEL_DIR}" \
  --host=0.0.0.0 \
  --port="${VLLM_PORT:-8000}" \
  --sse-keep-alive-interval=15 \
  --served-model-name=deepseek-ai/DeepSeek-V4.1-Flash \
  --trust-remote-code \
  --disable-custom-all-reduce \
  --dtype=bfloat16 \
  --tensor-parallel-size=4 \
  --decode-context-parallel-size=1 \
  --pipeline-parallel-size=1 \
  --max-model-len="${VLLM_MAX_MODEL_LEN:-1048576}" \
  --max-num-seqs="${VLLM_MAX_NUM_SEQS:-32}" \
  --max-num-batched-tokens="${VLLM_MAX_NUM_BATCHED_TOKENS:-3072}" \
  --scheduling-policy=priority \
  --long-prefill-token-threshold=1536 \
  --long-prefill-token-threshold-adaptive \
  --kv-cache-dtype=auto \
  --kv-cache-memory="${VLLM_KV_CACHE_MEMORY:-1300000000}" \
  --prefix-cache-retention-interval=1024 \
  --kv-transfer-config='{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"127.0.0.1","lmcache.mp.port":5556,"lmcache.mp.mp_transfer_mode":"engine_driven"}}' \
  --compilation-config='{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":192}' \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --engram-config='{"cpu_offload":true}' \
  --speculative-config='{"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":true,"enable_adaptive_verification":true,"adaptive_verification_decay":0.95}' \
  --per-request-spec-decode-metrics=detailed \
  --tokenizer-mode=deepseek_v41 \
  --enable-auto-tool-choice \
  --structured-outputs-config='{"backend":"auto","disable_any_whitespace":false}' \
  --tool-call-parser=deepseek_v41 \
  --reasoning-parser=deepseek_v41 \
  --api-key="${VLLM_API_KEY}"

echo "Started deepseek-v4.1-flash-tp4 (${GPU_POWER_LIMIT_W:-270}W + HierNv12 v7 + Dense+Mixed Graphs + H2_INT8=${VLLM_HIER_AR_H2_INT8:-1} + ${LMCACHE_L1_SIZE_GB:-64}G L1)"
