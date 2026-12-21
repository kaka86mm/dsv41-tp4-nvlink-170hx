#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build all four SM80 shared libraries from source and verify 0-byte register
# spill across every compiled kernel via `ptxas -v`:
#   1. overlays/libmxfp4_bf16tc.so      (Track B-v2 + Track #7 hybrid align + v0.7 w2 reduce, 22 kernels)
#   2. overlays/libsm80_kernels.so      (Minimal 4-module HDLAB SM80 suite + _ext)
#   3. overlays/libhostkv_sm80.so       (Dual-NV12 HostKV gather/dedup/barrier, 10 __global__ / 11 ptxas instantiations)
#   4. overlays/libtp_local_topp_sm80.so (Certified TP-local top_p/top_k, 5 kernels)
#
# Usage:
#   bash kernels/build.sh                  # builds inside $VLLM_IMAGE via docker
#   BUILD_NATIVE=1 bash kernels/build.sh   # builds directly with local nvcc

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VLLM_IMAGE="${VLLM_IMAGE:-ghcr.io/canoziia/vllm-sm80:latest}"
GENCODE="${GENCODE:--gencode arch=compute_80,code=sm_80}"

if [ "${BUILD_NATIVE:-0}" != "1" ]; then
  exec docker run --rm \
    -e BUILD_NATIVE=1 \
    -e GENCODE="${GENCODE}" \
    -v "${REPO_DIR}:/src" \
    --entrypoint bash \
    "${VLLM_IMAGE}" \
    -lc "cd /src && bash kernels/build.sh"
fi

LOG_B2="${SCRIPT_DIR}/build_bf16tc.log"
LOG_HD="${SCRIPT_DIR}/build_hdlab_sm80.log"
LOG_HK="${SCRIPT_DIR}/build_hostkv_sm80.log"
LOG_TP="${SCRIPT_DIR}/build_tp_local_topp_sm80.log"
trap 'rm -f "${LOG_B2}" "${LOG_HD}" "${LOG_HK}" "${LOG_TP}"' EXIT

echo "=== [1/4] Building overlays/libmxfp4_bf16tc.so (Track B-v2 + Hybrid Align + v0.7.0 w2 reduce, 22 kernels) ==="
nvcc -O3 -std=c++17 ${GENCODE} -Xcompiler -fPIC -Xptxas=-v -shared \
  "${SCRIPT_DIR}/mxfp4_bf16tc_sm80.cu" \
  -o "${REPO_DIR}/overlays/libmxfp4_bf16tc.so" 2>&1 | tee "${LOG_B2}"

echo "=== [2/4] Building overlays/libsm80_kernels.so (HDLAB SM80 subset + _ext) ==="
make -C "${SCRIPT_DIR}/hdlab_sm80" clean
make -C "${SCRIPT_DIR}/hdlab_sm80" -j"$(nproc)" GENCODE="${GENCODE}" 2>&1 | tee "${LOG_HD}"
cp "${SCRIPT_DIR}/hdlab_sm80/libsm80_kernels.so" "${REPO_DIR}/overlays/libsm80_kernels.so"
make -C "${SCRIPT_DIR}/hdlab_sm80" clean

echo "=== [3/4] Building overlays/libhostkv_sm80.so (Dual-NV12 HostKV, 10 __global__ defs / 9 C exports) ==="
nvcc -O3 -std=c++17 ${GENCODE} -Xcompiler -fPIC -Xptxas=-v -shared \
  "${SCRIPT_DIR}/hostkv_sm80_kernels.cu" \
  -o "${REPO_DIR}/overlays/libhostkv_sm80.so" 2>&1 | tee "${LOG_HK}"

echo "=== [4/4] Building overlays/libtp_local_topp_sm80.so (Certified TP-local top_p/top_k, 5 kernels) ==="
nvcc -O3 -std=c++17 ${GENCODE} -Xcompiler -fPIC -Xptxas=-v -shared \
  "${SCRIPT_DIR}/tp_local_topp_sm80.cu" \
  -o "${REPO_DIR}/overlays/libtp_local_topp_sm80.so" 2>&1 | tee "${LOG_TP}"

echo "=== Verifying strict 0-byte stack/spill across all built SM80 kernels ==="
python3 - "${LOG_B2}" "${LOG_HD}" "${LOG_HK}" "${LOG_TP}" <<'PY'
import re, sys

bad = []
total = 0
for path in sys.argv[1:]:
    text = open(path, encoding="utf-8", errors="replace").read()
    for m in re.finditer(
        r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
        text,
    ):
        total += 1
        st, ss, sl = map(int, m.groups())
        if st or ss or sl:
            bad.append((path, st, ss, sl))

if total == 0:
    raise SystemExit("ERROR: no ptxas kernel reports found in build logs")
if bad:
    for item in bad:
        print(f"SPILL DETECTED: {item}", file=sys.stderr)
    raise SystemExit(f"ERROR: {len(bad)}/{total} kernels had non-zero stack/spill")
print(f"OK: {total}/{total} compiled SM80 kernels verified 0 B stack / 0 B spill.")
PY

rm -f "${LOG_B2}" "${LOG_HD}" "${LOG_HK}" "${LOG_TP}"
ls -lh \
  "${REPO_DIR}/overlays/libmxfp4_bf16tc.so" \
  "${REPO_DIR}/overlays/libsm80_kernels.so" \
  "${REPO_DIR}/overlays/libhostkv_sm80.so" \
  "${REPO_DIR}/overlays/libtp_local_topp_sm80.so"
