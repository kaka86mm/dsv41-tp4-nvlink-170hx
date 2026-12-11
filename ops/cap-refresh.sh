#!/usr/bin/env bash
# Re-assert 270W power limit across 4x CMP 170HX GPUs (use with systemd timer)
set -euo pipefail
PL="${GPU_POWER_LIMIT_W:-270}"
nvidia-smi -pm 1 >/dev/null 2>&1 || true
for g in 0 1 2 3; do
  nvidia-smi -i "$g" -pl "$PL" >/dev/null 2>&1
done
cur=$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader,nounits | sort -u | head -1)
echo "cap ${PL}W ok, pcie_gen=${cur}"
