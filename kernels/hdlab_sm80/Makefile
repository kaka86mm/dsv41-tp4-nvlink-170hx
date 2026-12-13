# SPDX-License-Identifier: Apache-2.0
# Minimal SM80 kernel suite for dsv41-tp4-nvlink-170hx v0.3.0
# Ported from pora1245/hdlab-vllm-sm80 (Apache-2.0) with zero-VRAM external
# PyTorch cuBLAS/cuBLASLt handle reuse (`_ext` entry points).

NVCC ?= nvcc
GENCODE ?= -gencode arch=compute_80,code=sm_80

# Auto-discover cublas headers/libs across both full CUDA toolkits and
# container images shipping PyTorch nvidia-cu* pip wheels (e.g. vllm-sm80).
# Always keep nvcc's own include dir ahead of pip nvidia/*/include so
# cuda_runtime.h matches nvcc while cublas_v2.h / cublasLt.h resolve cleanly.
CUBLAS_INC ?= $(shell python3 -c "import glob, os, shutil; nv = shutil.which('nvcc'); ci = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(nv)), '..', 'include')) if nv else '/usr/local/cuda/include'; pip = glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/include/cublasLt.h') + glob.glob('/usr/local/lib/python*/site-packages/nvidia/*/include/cublasLt.h'); print('' if os.path.isfile(os.path.join(ci, 'cublasLt.h')) or not pip else f'-I{ci} -I{os.path.dirname(pip[0])}')")
CUBLAS_LINK ?= $(shell python3 -c "import glob, os; so = glob.glob('/usr/local/cuda*/lib64/libcublas.so') + glob.glob('/usr/local/cuda*/targets/*/lib/libcublas.so'); ls = sorted(glob.glob('/usr/local/cuda*/targets/*/lib/libcublas.so.[0-9]*') + glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib/libcublas.so.[0-9]*') + glob.glob('/usr/local/lib/python*/site-packages/nvidia/*/lib/libcublas.so.[0-9]*'), key=len); print('-lcublas -lcublasLt' if so or not ls else f'-L{os.path.dirname(ls[0])} -Xlinker -l:{os.path.basename(ls[0])} -Xlinker -l:{os.path.basename(ls[0]).replace(\"libcublas.\", \"libcublasLt.\")}')")

NVCCFLAGS ?= -O3 -std=c++17 $(GENCODE) -Xcompiler -fPIC -Xptxas=-v $(CUBLAS_INC)
EXTRA_NVCCFLAGS ?=

# Only the 4 CUDA modules (+ sm80_common.cuh) actively wired into v0.3.0
# overlays (compiled WITHOUT --use_fast_math so IEEE-754 expf/logf/NaN/Inf
# semantics are preserved).
SRCS := argmax_sm80.cu mhc_sm80.cu mxfp8_sm80.cu mxfp4_moe_sm80.cu
OBJS := $(SRCS:.cu=.o)

all: libsm80_kernels.so

%.o: %.cu sm80_common.cuh
	$(NVCC) $(NVCCFLAGS) $(EXTRA_NVCCFLAGS) -c $< -o $@

libsm80_kernels.so: $(OBJS)
	$(NVCC) -O3 -std=c++17 $(GENCODE) -Xcompiler -fPIC -shared $(OBJS) $(CUBLAS_LINK) -lpthread -o $@

clean:
	rm -f $(OBJS) libsm80_kernels.so
