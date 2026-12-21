// SPDX-License-Identifier: Apache-2.0
// Track 3: Original SM80 zero-spill lock-free S=1 Dense MXFP8 wide kernels
// (Marlin 8-bit group-32 layout, M = 65..192).
//
// Design:
//   * split_k == 1 ONLY: ZERO workspace bytes.  Every CTA owns one output tile
//     and reduces K entirely in registers, so the op is 100% CUDA-Graph and
//     aux_stream() safe (no scratch, no barriers across CTAs, deterministic).
//   * BF16 tensor cores (mma.m16n8k16.row.col.f32.bf16.bf16.f32) with prescaled
//     UE8M0 scales folded into a single fma.rn.bf16x2 per FP8 pair.
//   * cp.async 3/4-stage pipeline + ldmatrix.x4 + bank-conflict-free swizzles.
//   * Tiles:
//       cfg 1: BM=32, BN=64  (WARPS_M=2, WARPS_N=2, WM_TILES=1, 16 acc regs)
//       cfg 2: BM=64, BN=64  (WARPS_M=2, WARPS_N=2, WM_TILES=2, 32 acc regs)
//       cfg 3: BM=32, BN=128 (WARPS_M=1, WARPS_N=4, WM_TILES=2, 32 acc regs)
//     Fused SwiGLU:
//       cfg 1: BM=32, BN_OUT=64 (N_IN=128, WARPS_M=2, WARPS_N=2, 32 acc regs)
//       cfg 2: BM=16, BN_OUT=64 (N_IN=128, WARPS_M=1, WARPS_N=2, 64 threads)
//     Dual-output split reuses cfg 1..3 with a template OUT_SPLIT epilogue.
//   * e8m0 > 134 is handled by a warp-uniform slow path (sc_word_has_hi +
//     e8m0_safe_mul_bf16x2 + apply_hi_e8m0) so results stay exact even for
//     arbitrary scale tensors; the fast path is taken whenever all 4 scale
//     bytes are in [0, 134].
//
// Exports (C ABI):
//   int sm80_dense_mxfp8_wide_init(void)
//   int sm80_dense_mxfp8_wide_gemm(const void* A, const void* B_marlin,
//       const void* S_marlin, void* C, int M, int N, int K, int tile_cfg,
//       void* stream_ptr)
//   int sm80_dense_mxfp8_wide_swiglu(const void* A, const void* B_marlin,
//       const void* S_marlin, void* C, int M, int N_full, int K, float limit,
//       int tile_cfg, void* stream_ptr)
//   int sm80_dense_mxfp8_wide_split(const void* A, const void* B_marlin,
//       const void* S_marlin, void* C0, void* C1, int M, int N0, int N1,
//       int K, int tile_cfg, void* stream_ptr)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <climits>

namespace dense_wide {

// ---------------------------------------------------------------------------
// PTX / low-level helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_full(uint32_t dst, const void* src) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// lop3 0xEA with (a,b,c) = c | (a & b).
__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z));
    return r;
}

// ---------------------------------------------------------------------------
// FP8 E4M3FN x UE8M0 -> BF16x2 dequantization (Marlin 8-bit word order)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool sc_word_has_hi(uint32_t sc_word) {
    const uint32_t msb = sc_word & 0x80808080u;
    return ((((sc_word & 0x7F7F7F7Fu) + 0x79797979u) & msb) != 0u);
}

__device__ __forceinline__ uint32_t e8m0_fast_mul_bf16x2(uint32_t e) {
    const uint32_t s = (e + 120u) << 7;
    return s | (s << 16);
}

template <int BYTE>
__device__ __forceinline__ uint32_t broadcast_scale(uint32_t biased) {
    return __byte_perm(biased, 0u, 0x4040 + BYTE * 0x0101) << 7;
}

__device__ __forceinline__ uint32_t e8m0_safe_mul_bf16x2(uint32_t e) {
    const uint32_t s = ((e <= 134u) ? (e + 120u) : 247u) << 7;
    return s | (s << 16);
}

__device__ __forceinline__ void apply_hi_e8m0(uint32_t& b0, uint32_t& b1, uint32_t e) {
    if (e > 134u) {
        const uint32_t sc2 = (e << 7) | (e << 23);
        const uint32_t nz = 0x80008000u;
        b0 = fma_bf16x2(b0, sc2, nz);
        b1 = fma_bf16x2(b1, sc2, nz);
    }
}

__device__ __forceinline__ void unpack_marlin_fp8_u32(
    uint32_t w, uint32_t sc_bf16x2, uint32_t& b0, uint32_t& b1) {
    const uint32_t s0 = w << 8;
    const uint32_t m0 = (w << 4) & 0x07F007F0u;
    b0 = lop3_ea(s0, 0x80008000u, m0);

    const uint32_t m1 = (w >> 4) & 0x07F007F0u;
    b1 = lop3_ea(w, 0x80008000u, m1);

    const uint32_t nz = 0x80008000u;
    b0 = fma_bf16x2(b0, sc_bf16x2, nz);
    b1 = fma_bf16x2(b1, sc_bf16x2, nz);
}

__device__ __forceinline__ float silu_mul_clamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

// ---------------------------------------------------------------------------
// Tile configuration
// ---------------------------------------------------------------------------
template <
    int BM_,
    int BN_,
    int WARPS_M_,
    int WARPS_N_,
    int STAGES_,
    int MIN_CTAS_,
    bool FUSE_SWIGLU_,
    bool OUT_SPLIT_>
struct Cfg {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;              // output cols per CTA (64)
    static constexpr int WARPS_M = WARPS_M_;
    static constexpr int WARPS_N = WARPS_N_;
    static constexpr int STAGES = STAGES_;
    static constexpr int MIN_CTAS = MIN_CTAS_;
    static constexpr bool FUSE_SWIGLU = FUSE_SWIGLU_;
    static constexpr bool OUT_SPLIT = OUT_SPLIT_;

    static constexpr int BK = 64;
    static constexpr int THREADS = WARPS_M * WARPS_N * 32;
    static constexpr int WM_TILES = BM / (16 * WARPS_M);
    // Number of 64-column Marlin blocks loaded per CTA per stage:
    // normal: BN/64; fused SwiGLU: one gate block + one up block = 2.
    static constexpr int N_MARLIN_BLKS = FUSE_SWIGLU ? 2 : (BN / 64);
    static constexpr int K_STEPS = BK / 16;  // WARPS_K == 1

    static constexpr int A_STAGE_BYTES = BM * BK * 2;
    static constexpr int B_STAGE_U4 = K_STEPS * N_MARLIN_BLKS * 64;
    static constexpr int B_STAGE_BYTES = B_STAGE_U4 * 16;
    static constexpr int S_STAGE_BYTES = (BK / 32) * N_MARLIN_BLKS * 64;
    static constexpr int SHARED_BYTES =
        STAGES * (A_STAGE_BYTES + B_STAGE_BYTES + S_STAGE_BYTES);

    static_assert(THREADS == 128 || THREADS == 64, "thread count");
    static_assert(WM_TILES == 1 || WM_TILES == 2, "warp M tiles");
    static_assert(BN == WARPS_N * 32, "each warp owns 32 output columns");
    static_assert(BM % (16 * WARPS_M) == 0, "BM divisibility");
    static_assert(BK == 64, "BK fixed at 64");
    static_assert(SHARED_BYTES <= 48 * 1024, "fits default dynamic SMEM limit");
};

using CfgGemm1 = Cfg<32, 64, 2, 2, 4, 4, false, false>;
using CfgGemm2 = Cfg<64, 64, 2, 2, 3, 4, false, false>;
using CfgGemm3 = Cfg<32, 128, 1, 4, 3, 4, false, false>;
using CfgSplit1 = Cfg<32, 64, 2, 2, 4, 4, false, true>;
using CfgSplit2 = Cfg<64, 64, 2, 2, 3, 4, false, true>;
using CfgSplit3 = Cfg<32, 128, 1, 4, 3, 4, false, true>;
using CfgSwi1 = Cfg<32, 64, 2, 2, 3, 4, true, false>;
using CfgSwi2 = Cfg<16, 64, 1, 2, 3, 4, true, false>;

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------
template <typename Tile>
__global__ __launch_bounds__(Tile::THREADS, Tile::MIN_CTAS)
void dense_wide_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    __nv_bfloat16* __restrict__ C0,
    __nv_bfloat16* __restrict__ C1,
    int size_m,
    int size_n,
    int size_n0,
    int size_k,
    float swiglu_limit) {
    constexpr int BM = Tile::BM;
    constexpr int BN = Tile::BN;
    constexpr int BK = Tile::BK;
    constexpr int STAGES = Tile::STAGES;
    constexpr int THREADS = Tile::THREADS;
    constexpr int WM_TILES = Tile::WM_TILES;
    constexpr int N_BLKS = Tile::N_MARLIN_BLKS;
    constexpr int K_STEPS = Tile::K_STEPS;
    constexpr int A_STAGE_BYTES = Tile::A_STAGE_BYTES;
    constexpr int B_STAGE_U4 = Tile::B_STAGE_U4;
    constexpr int B_STAGE_BYTES = Tile::B_STAGE_BYTES;
    constexpr int S_STAGE_BYTES = Tile::S_STAGE_BYTES;
    constexpr int A_CHUNKS = BM * (BK / 8);
    constexpr int A_ITERS = (A_CHUNKS + THREADS - 1) / THREADS;
    constexpr int B_ITERS = (B_STAGE_U4 + THREADS - 1) / THREADS;
    constexpr int S_CHUNKS = (BK / 32) * N_BLKS * 4;
    constexpr int ACC_UP_M = Tile::FUSE_SWIGLU ? WM_TILES : 1;

    extern __shared__ uint8_t smem_raw[];
    uint16_t* s_A_base = reinterpret_cast<uint16_t*>(smem_raw);
    uint4* s_B_base = reinterpret_cast<uint4*>(
        smem_raw + STAGES * A_STAGE_BYTES);
    uint8_t* s_S_base = smem_raw + STAGES * (A_STAGE_BYTES + B_STAGE_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / Tile::WARPS_N;
    const int wn = warp_id % Tile::WARPS_N;

    const int n_blk = blockIdx.x;
    const int m_blk = blockIdx.y;
    const int m0 = m_blk * BM;
    const int n0 = n_blk * BN;

    // Resolve which 64-column Marlin block nb (0..N_BLKS-1) maps to in the
    // full weight tensor.  For SwiGLU nb=0 is gate, nb=1 is up.
    auto resolve_nt64 = [&](int nb) -> int {
        if constexpr (Tile::FUSE_SWIGLU) {
            return (nb == 0) ? n_blk : (n_blk + (size_n >> 7));
        } else {
            return n_blk * N_BLKS + nb;
        }
    };

    // ---- A (BF16 activations) DMA descriptors --------------------------------
    const __nv_bfloat16* a_ptrs[A_ITERS];
    uint32_t a_dsts[A_ITERS];
    bool a_valid[A_ITERS];
    const int k_tile_start = 0;
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        const int idx = it * THREADS + tid;
        if (idx < A_CHUNKS) {
            const int r = idx / (BK / 8);
            const int c8 = idx % (BK / 8);
            const int sw = c8 ^ (r & ((BK / 8) - 1));
            const int gm = m0 + r;
            a_valid[it] = gm < size_m;
            a_dsts[it] = smem_u32(s_A_base + r * BK + (sw << 3));
            const int safe_row = (gm < size_m) ? gm : (size_m - 1);
            a_ptrs[it] = A + static_cast<size_t>(safe_row) * static_cast<size_t>(size_k) +
                         static_cast<size_t>(k_tile_start) + (c8 << 3);
        } else {
            a_valid[it] = false;
            a_dsts[it] = 0;
            a_ptrs[it] = nullptr;
        }
    }

    // ---- B (Marlin uint4[K/16, N]) DMA descriptors ---------------------------
    const size_t w_row_stride_u4 = static_cast<size_t>(size_n);
    const size_t w_tile_stride_u4 = w_row_stride_u4 * (BK / 16);
    const uint4* b_ptrs[B_ITERS];
    uint32_t b_dsts[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int idx = it * THREADS + tid;
        if (idx < B_STAGE_U4) {
            const int c64 = idx & 63;
            const int blk_id = idx >> 6;
            const int nb = blk_id % N_BLKS;
            const int kt_sub = blk_id / N_BLKS;
            const int nt64 = resolve_nt64(nb);
            b_ptrs[it] = B_marlin +
                         static_cast<size_t>(kt_sub) * w_row_stride_u4 +
                         static_cast<size_t>(nt64) * 64 + c64;
            b_dsts[it] = smem_u32(s_B_base + (idx ^ ((idx >> 3) & 1)));
        } else {
            b_dsts[it] = 0;
            b_ptrs[it] = nullptr;
        }
    }

    // ---- S (Marlin uint8[K/32, N]) DMA descriptors ---------------------------
    const size_t s_row_stride_u8 = static_cast<size_t>(size_n);
    const size_t s_tile_stride_u8 = s_row_stride_u8 * (BK / 32);
    const uint8_t* s_ptr = nullptr;
    uint32_t s_dst = 0;
    if (tid < S_CHUNKS) {
        const int c4 = tid & 3;
        const int sb = tid >> 2;
        const int nb = sb % N_BLKS;
        const int ks_sub = sb / N_BLKS;
        const int nt64 = resolve_nt64(nb);
        s_ptr = S_marlin +
                static_cast<size_t>(ks_sub) * s_row_stride_u8 +
                static_cast<size_t>(nt64) * 64 + (c4 << 4);
        s_dst = smem_u32(
            s_S_base + ((ks_sub * N_BLKS + nb) * 64) + (c4 << 4));
    }

    auto issue_stage = [&](int stage) {
        const uint32_t ao = static_cast<uint32_t>(stage * A_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            if (a_valid[it]) {
                cp_async_cg_16_full(a_dsts[it] + ao, a_ptrs[it]);
                a_ptrs[it] += BK;
            }
        }
        const uint32_t bo = static_cast<uint32_t>(stage * B_STAGE_BYTES);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            if (it * THREADS + tid < B_STAGE_U4) {
                cp_async_cg_16_full(b_dsts[it] + bo, b_ptrs[it]);
                b_ptrs[it] += w_tile_stride_u4;
            }
        }
        if (tid < S_CHUNKS) {
            cp_async_cg_16_full(
                s_dst + static_cast<uint32_t>(stage * S_STAGE_BYTES), s_ptr);
            s_ptr += s_tile_stride_u8;
        }
    };

    // ---- Lane / warp fragment addressing --------------------------------------
    const int my_nhalf = wn & 1;
    const int my_nb = wn >> 1;  // non-SwiGLU: 0 for BN64, 0..1 for BN128
    const int n_lo = lane >> 2;
    const int b_lane_off = ((lane << 1) + my_nhalf) ^ ((lane >> 2) & 1);

    const int ld_r = lane & 15;
    const int ld_cs = lane >> 4;
    uint32_t ld_a_off[WM_TILES][K_STEPS];
    #pragma unroll
    for (int mt = 0; mt < WM_TILES; ++mt) {
        const int m_local = (wm * WM_TILES + mt) * 16 + ld_r;
        const int max_local = size_m - 1 - m0;
        const int r = (m_local < max_local) ? m_local : max_local;
        #pragma unroll
        for (int step = 0; step < K_STEPS; ++step) {
            const int swiz_c = ((step << 1) + ld_cs) ^ (r & 7);
            ld_a_off[mt][step] =
                smem_u32(s_A_base + r * BK + (swiz_c << 3));
        }
    }

    // ---- Accumulators ---------------------------------------------------------
    float acc[WM_TILES][4][4];
    float acc_up[ACC_UP_M][4][4];
    #pragma unroll
    for (int mt = 0; mt < WM_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }
    if constexpr (Tile::FUSE_SWIGLU) {
        #pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc_up[mt][nt][0] = 0.0f;
                acc_up[mt][nt][1] = 0.0f;
                acc_up[mt][nt][2] = 0.0f;
                acc_up[mt][nt][3] = 0.0f;
            }
        }
    }

    // ---- Prologue: fill STAGES-1 pipeline slots -------------------------------
    const int num_k_tiles = size_k / BK;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < num_k_tiles) issue_stage(st);
        cp_async_commit();
    }

    int cur_stage = 0;
    int wr_stage = STAGES - 1;
    #pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + (STAGES - 1) < num_k_tiles) issue_stage(wr_stage);
        cp_async_commit();

        const uint32_t ao = static_cast<uint32_t>(cur_stage * A_STAGE_BYTES);
        const uint4* s_B = s_B_base + cur_stage * B_STAGE_U4;
        const uint8_t* s_S = s_S_base + cur_stage * S_STAGE_BYTES;

        #pragma unroll
        for (int step = 0; step < K_STEPS; ++step) {
            const int ks = step >> 1;

            uint32_t a0[WM_TILES], a1[WM_TILES], a2[WM_TILES], a3[WM_TILES];
            #pragma unroll
            for (int mt = 0; mt < WM_TILES; ++mt) {
                ldmatrix_x4(
                    a0[mt], a1[mt], a2[mt], a3[mt],
                    ld_a_off[mt][step] + ao);
            }

            if constexpr (Tile::FUSE_SWIGLU) {
                const uint32_t sc_g = *reinterpret_cast<const uint32_t*>(
                    s_S + ((ks * 2 + 0) * 64) + (n_lo << 3) + (my_nhalf << 2));
                const uint32_t sc_u = *reinterpret_cast<const uint32_t*>(
                    s_S + ((ks * 2 + 1) * 64) + (n_lo << 3) + (my_nhalf << 2));
                const uint4 qw_g = s_B[((step * 2 + 0) * 64) + b_lane_off];
                const uint4 qw_u = s_B[((step * 2 + 1) * 64) + b_lane_off];
                const uint32_t wg[4] = {qw_g.x, qw_g.y, qw_g.z, qw_g.w};
                const uint32_t wu[4] = {qw_u.x, qw_u.y, qw_u.z, qw_u.w};

                const bool any_hi = __any_sync(
                    0xffffffffu, sc_word_has_hi(sc_g) || sc_word_has_hi(sc_u));
                if (__builtin_expect(!any_hi, 1)) {
                    const uint32_t bg = sc_g + 0x78787878u;
                    const uint32_t bu = sc_u + 0x78787878u;
                    const uint32_t scvg[4] = {
                        broadcast_scale<0>(bg), broadcast_scale<2>(bg),
                        broadcast_scale<1>(bg), broadcast_scale<3>(bg),
                    };
                    const uint32_t scvu[4] = {
                        broadcast_scale<0>(bu), broadcast_scale<2>(bu),
                        broadcast_scale<1>(bu), broadcast_scale<3>(bu),
                    };
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t g0, g1, u0, u1;
                        unpack_marlin_fp8_u32(wg[nt], scvg[nt], g0, g1);
                        unpack_marlin_fp8_u32(wu[nt], scvu[nt], u0, u1);
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            mma_m16n8k16_bf16(
                                acc[mt][nt][0], acc[mt][nt][1],
                                acc[mt][nt][2], acc[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt], g0, g1);
                            mma_m16n8k16_bf16(
                                acc_up[mt][nt][0], acc_up[mt][nt][1],
                                acc_up[mt][nt][2], acc_up[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt], u0, u1);
                        }
                    }
                } else {
                    const uint32_t evg[4] = {
                        sc_g & 0xFFu, (sc_g >> 16) & 0xFFu,
                        (sc_g >> 8) & 0xFFu, (sc_g >> 24) & 0xFFu,
                    };
                    const uint32_t evu[4] = {
                        sc_u & 0xFFu, (sc_u >> 16) & 0xFFu,
                        (sc_u >> 8) & 0xFFu, (sc_u >> 24) & 0xFFu,
                    };
                    const uint32_t scvg[4] = {
                        e8m0_safe_mul_bf16x2(evg[0]), e8m0_safe_mul_bf16x2(evg[1]),
                        e8m0_safe_mul_bf16x2(evg[2]), e8m0_safe_mul_bf16x2(evg[3]),
                    };
                    const uint32_t scvu[4] = {
                        e8m0_safe_mul_bf16x2(evu[0]), e8m0_safe_mul_bf16x2(evu[1]),
                        e8m0_safe_mul_bf16x2(evu[2]), e8m0_safe_mul_bf16x2(evu[3]),
                    };
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t g0, g1, u0, u1;
                        unpack_marlin_fp8_u32(wg[nt], scvg[nt], g0, g1);
                        unpack_marlin_fp8_u32(wu[nt], scvu[nt], u0, u1);
                        apply_hi_e8m0(g0, g1, evg[nt]);
                        apply_hi_e8m0(u0, u1, evu[nt]);
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            mma_m16n8k16_bf16(
                                acc[mt][nt][0], acc[mt][nt][1],
                                acc[mt][nt][2], acc[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt], g0, g1);
                            mma_m16n8k16_bf16(
                                acc_up[mt][nt][0], acc_up[mt][nt][1],
                                acc_up[mt][nt][2], acc_up[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt], u0, u1);
                        }
                    }
                }
            } else {
                const uint32_t sc_word = *reinterpret_cast<const uint32_t*>(
                    s_S + ((ks * N_BLKS + my_nb) * 64) +
                    (n_lo << 3) + (my_nhalf << 2));
                const uint4 qw = s_B[((step * N_BLKS + my_nb) * 64) + b_lane_off];
                const uint32_t wv[4] = {qw.x, qw.y, qw.z, qw.w};

                if (__builtin_expect(
                        !__any_sync(0xffffffffu, sc_word_has_hi(sc_word)), 1)) {
                    const uint32_t biased = sc_word + 0x78787878u;
                    const uint32_t scv[4] = {
                        broadcast_scale<0>(biased), broadcast_scale<2>(biased),
                        broadcast_scale<1>(biased), broadcast_scale<3>(biased),
                    };
                    // Software-pipeline unpack(nt+1) with MMA(nt).
                    uint32_t b0_cur, b1_cur;
                    unpack_marlin_fp8_u32(wv[0], scv[0], b0_cur, b1_cur);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0_nxt = 0, b1_nxt = 0;
                        if (nt < 3) {
                            unpack_marlin_fp8_u32(
                                wv[nt + 1], scv[nt + 1], b0_nxt, b1_nxt);
                        }
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            mma_m16n8k16_bf16(
                                acc[mt][nt][0], acc[mt][nt][1],
                                acc[mt][nt][2], acc[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt],
                                b0_cur, b1_cur);
                        }
                        b0_cur = b0_nxt;
                        b1_cur = b1_nxt;
                    }
                } else {
                    const uint32_t ev[4] = {
                        sc_word & 0xFFu, (sc_word >> 16) & 0xFFu,
                        (sc_word >> 8) & 0xFFu, (sc_word >> 24) & 0xFFu,
                    };
                    const uint32_t scv[4] = {
                        e8m0_safe_mul_bf16x2(ev[0]),
                        e8m0_safe_mul_bf16x2(ev[1]),
                        e8m0_safe_mul_bf16x2(ev[2]),
                        e8m0_safe_mul_bf16x2(ev[3]),
                    };
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0, b1;
                        unpack_marlin_fp8_u32(wv[nt], scv[nt], b0, b1);
                        apply_hi_e8m0(b0, b1, ev[nt]);
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            mma_m16n8k16_bf16(
                                acc[mt][nt][0], acc[mt][nt][1],
                                acc[mt][nt][2], acc[mt][nt][3],
                                a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                        }
                    }
                }
            }
        }

        cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
        wr_stage = (wr_stage + 1 == STAGES) ? 0 : (wr_stage + 1);
    }

    cp_async_wait<0>();

    // ---- Epilogue: direct register -> global BF16 stores ----------------------
    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;

    if constexpr (Tile::FUSE_SWIGLU) {
        const int half_n = size_n >> 1;
        #pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 32 + nt * 8 + tid_in_g * 2;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row =
                        m0 + (wm * WM_TILES + mt) * 16 + gid + 8 * h;
                    if (row >= size_m) continue;
                    const float v0 = silu_mul_clamp(
                        acc[mt][nt][2 * h], acc_up[mt][nt][2 * h], swiglu_limit);
                    const float v1 = silu_mul_clamp(
                        acc[mt][nt][2 * h + 1], acc_up[mt][nt][2 * h + 1], swiglu_limit);
                    *reinterpret_cast<__nv_bfloat162*>(
                        C0 + static_cast<size_t>(row) * static_cast<size_t>(half_n) + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
    } else if constexpr (Tile::OUT_SPLIT) {
        const int size_n1 = size_n - size_n0;
        #pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 32 + nt * 8 + tid_in_g * 2;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row =
                        m0 + (wm * WM_TILES + mt) * 16 + gid + 8 * h;
                    if (row >= size_m) continue;
                    const float v0 = acc[mt][nt][2 * h];
                    const float v1 = acc[mt][nt][2 * h + 1];
                    if (col < size_n0) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C0 + static_cast<size_t>(row) *
                                     static_cast<size_t>(size_n0) + col) =
                            __floats2bfloat162_rn(v0, v1);
                    } else {
                        const int c1 = col - size_n0;
                        *reinterpret_cast<__nv_bfloat162*>(
                            C1 + static_cast<size_t>(row) *
                                     static_cast<size_t>(size_n1) + c1) =
                            __floats2bfloat162_rn(v0, v1);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < WM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 32 + nt * 8 + tid_in_g * 2;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row =
                        m0 + (wm * WM_TILES + mt) * 16 + gid + 8 * h;
                    if (row >= size_m) continue;
                    *reinterpret_cast<__nv_bfloat162*>(
                        C0 + static_cast<size_t>(row) *
                                 static_cast<size_t>(size_n) + col) =
                        __floats2bfloat162_rn(
                            acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Per-instantiation, per-device capture-safe SMEM attribute setup
// ---------------------------------------------------------------------------
template <typename Tile>
struct WideKernelState {
    static inline std::atomic<uint64_t> configured_mask{0};
};

template <typename Tile>
static int ensure_wide_attrs(int dev, bool stream_capturing) {
    auto& mask = WideKernelState<Tile>::configured_mask;
    const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
    if (mask.load(std::memory_order_acquire) & dev_bit) return 0;
    if (stream_capturing) return 0;
    if (cudaFuncSetAttribute(
            dense_wide_kernel<Tile>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            Tile::SHARED_BYTES) != cudaSuccess) {
        return -2;
    }
    if (cudaFuncSetAttribute(
            dense_wide_kernel<Tile>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100) != cudaSuccess) {
        return -2;
    }
    mask.fetch_or(dev_bit, std::memory_order_release);
    return 0;
}

static inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static int current_dev_and_capture(
    cudaStream_t stream, int& dev, bool& capturing) {
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return -3;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        cap = cudaStreamCaptureStatusNone;
    }
    capturing = (cap != cudaStreamCaptureStatusNone);
    return 0;
}

template <typename Tile>
static int launch_kernel(
    const void* A, const void* B_marlin, const void* S_marlin,
    void* C0, void* C1,
    int M, int N, int N0, int K, float swiglu_limit,
    int grid_x, int grid_y, cudaStream_t stream) {
    int dev = 0;
    bool capturing = false;
    const int drc = current_dev_and_capture(stream, dev, capturing);
    if (drc != 0) return drc;
    const int arc = ensure_wide_attrs<Tile>(dev, capturing);
    if (arc != 0) return arc;
    if (grid_x <= 0 || grid_y <= 0 || grid_y > 65535) return -1;
    dense_wide_kernel<Tile>
        <<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)),
           Tile::THREADS, Tile::SHARED_BYTES, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(A),
            reinterpret_cast<const uint4*>(B_marlin),
            reinterpret_cast<const uint8_t*>(S_marlin),
            reinterpret_cast<__nv_bfloat16*>(C0),
            reinterpret_cast<__nv_bfloat16*>(C1),
            M, N, N0, K, swiglu_limit);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -2;
}

static int auto_gemm_cfg(int M, int N) {
    if (M > 64 && N >= 4096) return 2;  // BM64xBN64 for wide N
    return 1;                           // BM32xBN64
}

static int auto_swiglu_cfg(int M, int N_full) {
    const int n_tiles = N_full / 128;
    if (M >= 96 && n_tiles <= 12) return 2;  // BM16xBN64 gives 2x CTAs
    return 1;                                // BM32xBN64
}

}  // namespace dense_wide

extern "C" {

int sm80_dense_mxfp8_wide_init(void) {
    using namespace dense_wide;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return -3;
    }
    int rc = 0;
    auto step = [&rc](int r) {
        if (r != 0 && rc == 0) rc = r;
    };
    step(ensure_wide_attrs<CfgGemm1>(dev, false));
    step(ensure_wide_attrs<CfgGemm2>(dev, false));
    step(ensure_wide_attrs<CfgGemm3>(dev, false));
    step(ensure_wide_attrs<CfgSplit1>(dev, false));
    step(ensure_wide_attrs<CfgSplit2>(dev, false));
    step(ensure_wide_attrs<CfgSplit3>(dev, false));
    step(ensure_wide_attrs<CfgSwi1>(dev, false));
    step(ensure_wide_attrs<CfgSwi2>(dev, false));
    return rc;
}

int sm80_dense_mxfp8_wide_gemm(
    const void* A, const void* B_marlin, const void* S_marlin, void* C,
    int M, int N, int K, int tile_cfg, void* stream_ptr) {
    using namespace dense_wide;
    if (A == nullptr || B_marlin == nullptr || S_marlin == nullptr ||
        C == nullptr) {
        return -1;
    }
    if (!aligned16(A) || !aligned16(B_marlin) || !aligned16(S_marlin) ||
        !aligned16(C)) {
        return -1;
    }
    if (M < 1 || N <= 0 || K <= 0 || (N & 63) != 0 || (K & 63) != 0) {
        return -1;
    }
    if (tile_cfg == 0) tile_cfg = auto_gemm_cfg(M, N);
    if (tile_cfg < 1 || tile_cfg > 3) return -1;
    if (tile_cfg == 3 && (N & 127) != 0) return -1;
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int bm = 32;
    int bn = 64;
    if (tile_cfg == 1) { bm = CfgGemm1::BM; bn = CfgGemm1::BN; }
    if (tile_cfg == 2) { bm = CfgGemm2::BM; bn = CfgGemm2::BN; }
    if (tile_cfg == 3) { bm = CfgGemm3::BM; bn = CfgGemm3::BN; }
    const int grid_x = N / bn;
    const int grid_y = (M + bm - 1) / bm;
    switch (tile_cfg) {
        case 1:
            return launch_kernel<CfgGemm1>(
                A, B_marlin, S_marlin, C, nullptr,
                M, N, N, K, 0.0f, grid_x, grid_y, stream);
        case 2:
            return launch_kernel<CfgGemm2>(
                A, B_marlin, S_marlin, C, nullptr,
                M, N, N, K, 0.0f, grid_x, grid_y, stream);
        default:
            return launch_kernel<CfgGemm3>(
                A, B_marlin, S_marlin, C, nullptr,
                M, N, N, K, 0.0f, grid_x, grid_y, stream);
    }
}

int sm80_dense_mxfp8_wide_swiglu(
    const void* A, const void* B_marlin, const void* S_marlin, void* C,
    int M, int N_full, int K, float limit, int tile_cfg, void* stream_ptr) {
    using namespace dense_wide;
    if (A == nullptr || B_marlin == nullptr || S_marlin == nullptr ||
        C == nullptr) {
        return -1;
    }
    if (!aligned16(A) || !aligned16(B_marlin) || !aligned16(S_marlin) ||
        !aligned16(C)) {
        return -1;
    }
    if (M < 1 || N_full <= 0 || (N_full & 127) != 0 || K <= 0 ||
        (K & 63) != 0) {
        return -1;
    }
    if (tile_cfg == 0) tile_cfg = auto_swiglu_cfg(M, N_full);
    if (tile_cfg < 1 || tile_cfg > 2) return -1;
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int bm = 32;
    if (tile_cfg == 1) bm = CfgSwi1::BM;
    if (tile_cfg == 2) bm = CfgSwi2::BM;
    const int grid_x = (N_full >> 1) / 64;
    const int grid_y = (M + bm - 1) / bm;
    if (tile_cfg == 1) {
        return launch_kernel<CfgSwi1>(
            A, B_marlin, S_marlin, C, nullptr,
            M, N_full, N_full >> 1, K, limit, grid_x, grid_y, stream);
    }
    return launch_kernel<CfgSwi2>(
        A, B_marlin, S_marlin, C, nullptr,
        M, N_full, N_full >> 1, K, limit, grid_x, grid_y, stream);
}

int sm80_dense_mxfp8_wide_split(
    const void* A, const void* B_marlin, const void* S_marlin,
    void* C0, void* C1,
    int M, int N0, int N1, int K, int tile_cfg, void* stream_ptr) {
    using namespace dense_wide;
    if (A == nullptr || B_marlin == nullptr || S_marlin == nullptr ||
        C0 == nullptr || C1 == nullptr) {
        return -1;
    }
    if (!aligned16(A) || !aligned16(B_marlin) || !aligned16(S_marlin) ||
        !aligned16(C0) || !aligned16(C1)) {
        return -1;
    }
    if (M < 1 || N0 <= 0 || N1 <= 0 || (N0 & 63) != 0 || (N1 & 63) != 0 ||
        K <= 0 || (K & 63) != 0) {
        return -1;
    }
    const long long total_n_ll =
        static_cast<long long>(N0) + static_cast<long long>(N1);
    if (total_n_ll <= 0 || total_n_ll > static_cast<long long>(INT_MAX)) {
        return -1;
    }
    const int N = static_cast<int>(total_n_ll);
    if (tile_cfg == 0) tile_cfg = auto_gemm_cfg(M, N);
    if (tile_cfg < 1 || tile_cfg > 3) return -1;
    if (tile_cfg == 3 && (N & 127) != 0) return -1;
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int bm = 32;
    int bn = 64;
    if (tile_cfg == 1) { bm = CfgSplit1::BM; bn = CfgSplit1::BN; }
    if (tile_cfg == 2) { bm = CfgSplit2::BM; bn = CfgSplit2::BN; }
    if (tile_cfg == 3) { bm = CfgSplit3::BM; bn = CfgSplit3::BN; }
    const int grid_x = N / bn;
    const int grid_y = (M + bm - 1) / bm;
    switch (tile_cfg) {
        case 1:
            return launch_kernel<CfgSplit1>(
                A, B_marlin, S_marlin, C0, C1,
                M, N, N0, K, 0.0f, grid_x, grid_y, stream);
        case 2:
            return launch_kernel<CfgSplit2>(
                A, B_marlin, S_marlin, C0, C1,
                M, N, N0, K, 0.0f, grid_x, grid_y, stream);
        default:
            return launch_kernel<CfgSplit3>(
                A, B_marlin, S_marlin, C0, C1,
                M, N, N0, K, 0.0f, grid_x, grid_y, stream);
    }
}

}  // extern "C"
