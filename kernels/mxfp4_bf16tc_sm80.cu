// SPDX-License-Identifier: Apache-2.0
// Track B-v2: Zero-Spill Single-Accumulator Prescaled SM80 BF16-TC Grouped MoE
//
// Why BF16 mma.m16n8k16 beats INT8 mma.m16n8k32 for MXFP4 (group_size=32) on GA100:
//   Empirically proved in Track B v1: per-k32 I2F.F32.S32 rescale runs on GA100's
//   XU pipe (~32-48 cyc/warp), exceeding 2x BF16 m16n8k16 direct FP32 accumulation
//   (32 cyc/warp).
//
// How this original kernel beats hdlab's Marlin-exact BF16 MoE:
//   1. Single FP32 accumulator acc[M_TILES][4][4] (64 regs vs hdlab's dual-stripe
//      partial[2] = 128 regs) -> slashes reg pressure by 64 regs, enabling 3 CTAs/SM
//      for BM=64 (116 KiB <= 164 KiB SMEM carveout) and 4 CTAs/SM for BM=32/16
//      with 0 B local-memory spill.
//   2. Single-multiply prescaled UE8M0 dequant: folds 2^126 * 2^(e-127) = 2^(e-1)
//      directly into one BF16x2 scale ((e + 126) << 7) for all e <= 128 (100% exact
//      including e=0 without subnormal special cases), cutting dequant FMAs in half
//      (with exact 2-step fallback only when e > 128).
//   3. Zero reference-tail overhead: drops hdlab's reference_m_tiles scan and
//      second reference_tail kernel launch completely.
//   4. Adaptive BM in {16, 32, 64} with dynamic active_mt skipping of empty 16-row
//      sub-tiles inside every expert block.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <climits>
#include <type_traits>

#ifndef OPT_BF16TC_BM64_CTAS
#define OPT_BF16TC_BM64_CTAS 4
#endif
static_assert(OPT_BF16TC_BM64_CTAS == 3 || OPT_BF16TC_BM64_CTAS == 4,
              "OPT_BF16TC_BM64_CTAS must be 3 or 4");

namespace opt_bf16tc {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(
    uint32_t dst, const void* src, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_full(
    uint32_t dst, const void* src) {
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

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t x, uint32_t y) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;"
        : "=r"(r) : "r"(x), "r"(y), "r"(0x80008000u));
    return r;
}

// Fast single-multiply prescaled BF16x2 scale for UE8M0 e in [0, 128]:
//   raw = val * 2^-126; prescaled = 2^(e - 1) = (e + 126) << 7 (exact normal BF16 even for e=0!).
__device__ __forceinline__ uint32_t e8m0_prescaled_bf16x2(uint32_t e) {
    const uint32_t bits = (e + 126u) << 7;
    return bits | (bits << 16);
}

// General fallback scale when Prescaled==false (handles e > 128).
__device__ __forceinline__ uint32_t e8m0_raw_bf16x2(uint32_t e) {
    const uint32_t bits = (e == 0u) ? 0x40u : ((e == 255u) ? 0x7fc0u : (e << 7));
    return bits | (bits << 16);
}

template <bool Prescaled>
__device__ __forceinline__ void unpack_fp4_pairs(
    uint32_t w, uint32_t sc0, uint32_t sc1,
    uint32_t& b0_0, uint32_t& b1_0, uint32_t& b0_1, uint32_t& b1_1) {
    const uint32_t r0 = lop3_ea(w << 6, 0x01C001C0u, (w << 12) & 0x80008000u);
    const uint32_t r1 = lop3_ea(w << 2, 0x01C001C0u, (w << 8)  & 0x80008000u);
    const uint32_t r2 = lop3_ea(w >> 2, 0x01C001C0u, (w << 4)  & 0x80008000u);
    const uint32_t r3 = lop3_ea(w >> 6, 0x01C001C0u, w         & 0x80008000u);
    if constexpr (Prescaled) {
        b0_0 = mul_bf16x2(r0, sc0);
        b1_0 = mul_bf16x2(r1, sc0);
        b0_1 = mul_bf16x2(r2, sc1);
        b1_1 = mul_bf16x2(r3, sc1);
    } else {
        b0_0 = mul_bf16x2(mul_bf16x2(r0, 0x7e807e80u), sc0);
        b1_0 = mul_bf16x2(mul_bf16x2(r1, 0x7e807e80u), sc0);
        b0_1 = mul_bf16x2(mul_bf16x2(r2, 0x7e807e80u), sc1);
        b1_1 = mul_bf16x2(mul_bf16x2(r3, 0x7e807e80u), sc1);
    }
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// SM80-legal BF16x2 global reduction-add. Hardware red.global.add.noftz.bf16x2
// needs sm_90+, so on sm_80 fall back to an atomicCAS loop over __hadd2.
__device__ __forceinline__ void bf16x2_atomic_add(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "red.global.add.noftz.bf16x2 [%0], %1;\n"
        :: "l"(addr), "r"(val) : "memory");
#else
    uint32_t old = *addr;
    for (;;) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&old);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&val);
        const __nv_bfloat162 sum = __hadd2(a, b);
        const uint32_t sum_bits = *reinterpret_cast<const uint32_t*>(&sum);
        const uint32_t prev = atomicCAS(addr, old, sum_bits);
        if (prev == old) break;
        old = prev;
    }
#endif
}

__device__ __forceinline__ float silu_mul_clamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

template <int BM, bool FUSE_SWIGLU = false>
struct Bf16Tile {
    static_assert(BM == 16 || BM == 32 || BM == 64);
    static constexpr int threads = 128;
    // BM=64 w13 (FUSE_SWIGLU=true, K=5120 -> 80 K-tiles): keep a_ptrs in regs +
    // 3 CTAs/SM (48 KiB L1) to avoid 320 IMADs/thread in the long K-loop;
    // BM=64 w2 (FUSE_SWIGLU=false, K=512 -> 8 K-tiles): squeeze to <=128 regs
    // for 4 CTAs/SM (150.5 KiB <= 164 KiB SMEM), beating 3 CTAs/SM across M=256..4096!
    static constexpr int min_ctas =
        (BM == 64) ? (FUSE_SWIGLU ? 3 : OPT_BF16TC_BM64_CTAS) : 4;
    static constexpr int stages = (BM == 64) ? 3 : 4;
    static constexpr int meta_bytes = ((BM * 12 + (BM / 16) * 4 + 127) / 128) * 128;
    static constexpr int a_bytes = BM * 64 * 2;        // bf16[BM][64]
    static constexpr int b_bytes = 4 * 2 * 32 * 16;    // uint4[4][2][32] = 4096 B
    static constexpr int scale_bytes = 2 * 128;        // uint8[2][128]   = 256 B
    static constexpr int stage_bytes = a_bytes + b_bytes + scale_bytes;
    static constexpr int shared_bytes = meta_bytes + stages * stage_bytes;
};

template <int BM, bool FUSE_SWIGLU, bool Prescaled = true, int REDUCE_MODE = 0>
__global__ __launch_bounds__(
    Bf16Tile<BM, FUSE_SWIGLU>::threads,
    (BM == 64 && REDUCE_MODE == 1) ? 3 : Bf16Tile<BM, FUSE_SWIGLU>::min_ctas)
void mxfp4_bf16tc_moe_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ B_marlin,
    const uint8_t* __restrict__ S_marlin,
    __nv_bfloat16* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int top_k,
    int a_div_topk,
    int mul_topk_weights,
    float swiglu_limit,
    int max_m_blocks,
    int num_experts) {
    static_assert(REDUCE_MODE >= 0 && REDUCE_MODE <= 2,
                  "REDUCE_MODE must be 0, 1 (bf16 red.add), or 2 (fp32 atomicAdd)");
    static_assert(REDUCE_MODE == 0 || !FUSE_SWIGLU,
                  "REDUCE_MODE is only supported for FUSE_SWIGLU=false (w2)");
    using Tile = Bf16Tile<BM, FUSE_SWIGLU>;
    constexpr bool kSqueezeAPtrs = (BM == 64) && (!FUSE_SWIGLU) && (OPT_BF16TC_BM64_CTAS == 4);
    constexpr int BK = 64;
    constexpr int M_TILES = BM / 16;
    constexpr int N_FRAGMENTS = 4;
    constexpr int STAGES = Tile::stages;
    constexpr int ROWS_PER_COPY = 16;  // 128 threads / 8 chunks of 16B per 128B row
    constexpr int A_CHUNKS = BM / ROWS_PER_COPY;
    constexpr int M_GROUP = 8;
    static_assert((ROWS_PER_COPY & 7) == 0 &&
                  ROWS_PER_COPY * BK * 2 == (1 << 11),
                  "s_A_dst stride invariant");

    const int num_n_tiles = size_n >> 7;
    const int n_pad = num_tokens_post_padded[0];
    const int valid_m_blocks = (n_pad + BM - 1) / BM;
    const int total_valid = valid_m_blocks * num_n_tiles;
    const int pid = blockIdx.x;
    if (pid >= total_valid) return;

    const int tiles_per_group = M_GROUP * num_n_tiles;
    const int group_id = pid / tiles_per_group;
    const int first_m = group_id * M_GROUP;
    const int group_m = min(M_GROUP, valid_m_blocks - first_m);
    const int in_group = pid - group_id * tiles_per_group;
    const int m_blk = first_m + (in_group % group_m);
    const int n_tile = in_group / group_m;

    // The grid is sized by max_m_blocks while valid_m_blocks comes from the
    // on-device n_pad, so the trailing M_GROUP group can address rows past
    // expert_ids[]: drop those blocks instead of reading out of bounds.
    if (m_blk >= max_m_blocks) return;

    const int expert_id = expert_ids[m_blk];
    if (expert_id < 0) return;
    if (static_cast<unsigned>(expert_id) >= static_cast<unsigned>(num_experts)) return;

    extern __shared__ uint8_t smem_raw[];
    int32_t* s_a_row = reinterpret_cast<int32_t*>(smem_raw);
    int32_t* s_c_row = s_a_row + BM;
    float* s_tw = reinterpret_cast<float*>(s_c_row + BM);
    int32_t* s_tile_valid = reinterpret_cast<int32_t*>(s_tw + BM);

    uint8_t* pipe_base = smem_raw + Tile::meta_bytes;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int valid_slots = size_m * top_k;
    const int base_row = m_blk * BM;

    if (tid < BM) {
        // Never read sorted_token_ids past n_pad: the trailing M_GROUP group can
        // address rows beyond the padded sort. Such slots are marked invalid.
        const int tok_slot = ((base_row + tid) < n_pad)
                                 ? sorted_token_ids[base_row + tid]
                                 : valid_slots;
        const bool ok = (static_cast<unsigned>(tok_slot) < static_cast<unsigned>(valid_slots));
        if (ok) {
            s_a_row[tid] = (a_div_topk > 1) ? (tok_slot / a_div_topk) : tok_slot;
            s_c_row[tid] = tok_slot;
            s_tw[tid] = (mul_topk_weights && topk_weights) ? topk_weights[tok_slot] : 1.0f;
        } else {
            s_a_row[tid] = -1;
            s_c_row[tid] = -1;
            s_tw[tid] = 0.0f;
        }
        if constexpr (BM > 16) {
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (lane == 0) {
                s_tile_valid[warp_id * 2] = (mask & 0xFFFFu) != 0;
                s_tile_valid[warp_id * 2 + 1] = (mask >> 16) != 0;
            }
        }
    }
    __syncthreads();

    int active_mt = 1;
    if constexpr (BM > 16) {
        active_mt = 0;
        #pragma unroll
        for (int t = M_TILES - 1; t >= 0; --t) {
            if (s_tile_valid[t]) {
                active_mt = t + 1;
                break;
            }
        }
        if (!active_mt) return;
    }

    const int num_k_tiles = size_k >> 6;
    const size_t w_row_stride_u4 = static_cast<size_t>(size_n >> 1);
    const size_t w_k64_stride_u4 = w_row_stride_u4 << 2;
    const size_t s_row_stride_u8 = static_cast<size_t>(size_n);
    const size_t s_k64_stride_u8 = s_row_stride_u8 << 1;

    const int a_r0 = tid >> 3;
    const int a_c8 = tid & 7;
    const int a_swiz = a_c8 ^ (a_r0 & 7);
    uint32_t a_valid_mask = 0u;
    [[maybe_unused]] const __nv_bfloat16* a_reg_ptrs[kSqueezeAPtrs ? 1 : A_CHUNKS];
    #pragma unroll
    for (int it = 0; it < A_CHUNKS; ++it) {
        const int ar = s_a_row[it * ROWS_PER_COPY + a_r0];
        if (ar >= 0) a_valid_mask |= (1u << it);
        if constexpr (!kSqueezeAPtrs) {
            a_reg_ptrs[it] = (ar >= 0) ? (A + static_cast<size_t>(ar) * static_cast<size_t>(size_k) + (a_c8 << 3)) : A;
        }
    }
    const uint32_t s_A_dst0 =
        smem_u32(reinterpret_cast<uint16_t*>(pipe_base) + a_r0 * BK + (a_swiz << 3));
    [[maybe_unused]] const __nv_bfloat16* A_k = A + (a_c8 << 3);

    const int b_kt_sub = warp_id >> 1;
    const int b_ns = warp_id & 1;
    const uint4* b_ptr;
    uint32_t s_B_dst;
    const uint8_t* s_ptr = nullptr;
    uint32_t s_S_dst = 0;
    {
        const uint4* B_exp =
            B_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 4) * w_row_stride_u4;
        const uint8_t* S_exp =
            S_marlin + static_cast<size_t>(expert_id) * static_cast<size_t>(size_k >> 5) * s_row_stride_u8;
        const int nt64_0 = FUSE_SWIGLU ? n_tile : (n_tile * 2);
        const int nt64_1 = FUSE_SWIGLU ? (n_tile + num_n_tiles) : (n_tile * 2 + 1);
        b_ptr = B_exp + static_cast<size_t>(b_kt_sub) * w_row_stride_u4 +
                static_cast<size_t>(b_ns ? nt64_1 : nt64_0) * 32 + lane;
        s_B_dst = smem_u32(
            reinterpret_cast<uint4*>(pipe_base + STAGES * Tile::a_bytes) +
            (b_kt_sub * 2 + b_ns) * 32 + lane);
        if (tid < 16) {
            const int ks = tid >> 3;
            const int ns = (tid >> 2) & 1;
            const int c16 = tid & 3;
            s_ptr = S_exp + static_cast<size_t>(ks) * s_row_stride_u8 +
                    static_cast<size_t>(ns ? nt64_1 : nt64_0) * 64 + (c16 << 4);
            s_S_dst = smem_u32(
                pipe_base + STAGES * (Tile::a_bytes + Tile::b_bytes) +
                (ks * 2 + ns) * 64 + (c16 << 4));
        }
    }

    // SINGLE FP32 accumulator (half the regs of hdlab's dual partial[2]!)
    float acc[M_TILES][N_FRAGMENTS][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < N_FRAGMENTS; ++n)
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                acc[m][n][h] = 0.0f;

    const int warp_j = warp_id;
    const int col = lane >> 2;
    const int ld_r = lane & 15;
    const int ld_cs = lane >> 4;
    const int s_off0 = col * 8 + ((warp_j & 2) << 1) + (warp_j & 1);

    auto run_mt = [&](auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int A_CH = MT;  // ROWS_PER_COPY == 16

        auto issue_next = [&](int stage) {
            const uint32_t ao = static_cast<uint32_t>(stage * Tile::a_bytes);
            #pragma unroll
            for (int it = 0; it < A_CH; ++it) {
                const int nbytes = ((a_valid_mask >> it) & 1u) ? 16 : 0;
                if constexpr (kSqueezeAPtrs) {
                    const int ar = s_a_row[it * ROWS_PER_COPY + a_r0];
                    const __nv_bfloat16* ap =
                        (ar >= 0) ? (A_k + static_cast<size_t>(ar) * static_cast<size_t>(size_k)) : A_k;
                    cp_async_cg_16(s_A_dst0 + static_cast<uint32_t>(it << 11) + ao, ap, nbytes);
                } else {
                    cp_async_cg_16(s_A_dst0 + static_cast<uint32_t>(it << 11) + ao, a_reg_ptrs[it], nbytes);
                    a_reg_ptrs[it] += BK;
                }
            }
            if constexpr (kSqueezeAPtrs) {
                A_k += BK;
            }
            cp_async_cg_16_full(s_B_dst + static_cast<uint32_t>(stage * Tile::b_bytes), b_ptr);
            cp_async_cg_16_full(
                s_B_dst + static_cast<uint32_t>(stage * Tile::b_bytes + Tile::b_bytes / 2),
                b_ptr + 2 * w_row_stride_u4);
            b_ptr += w_k64_stride_u4;
            if (tid < 16) {
                cp_async_cg_16_full(
                    s_S_dst + static_cast<uint32_t>(stage * Tile::scale_bytes), s_ptr);
                s_ptr += s_k64_stride_u8;
            }
        };

        #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            if (st < num_k_tiles) issue_next(st);
            cp_async_commit();
        }

        auto step = [&](int kt, int cur_stage, int wr_stage) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (kt + (STAGES - 1) < num_k_tiles) issue_next(wr_stage);
            cp_async_commit();

            const uint16_t* s_A =
                reinterpret_cast<const uint16_t*>(pipe_base) + cur_stage * (BM * BK);
            const uint4* s_B =
                reinterpret_cast<const uint4*>(pipe_base + STAGES * Tile::a_bytes) +
                cur_stage * (4 * 2 * 32);
            const uint8_t* s_S =
                pipe_base + STAGES * (Tile::a_bytes + Tile::b_bytes) +
                cur_stage * Tile::scale_bytes;

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint8_t* sp = s_S + ks * 128;
                uint32_t scales[N_FRAGMENTS];
                #pragma unroll
                for (int pair = 0; pair < N_FRAGMENTS / 2; ++pair) {
                    const uint32_t e0 = sp[pair * 64 + s_off0];
                    const uint32_t e1 = sp[pair * 64 + s_off0 + 2];
                    scales[2 * pair]     = Prescaled ? e8m0_prescaled_bf16x2(e0) : e8m0_raw_bf16x2(e0);
                    scales[2 * pair + 1] = Prescaled ? e8m0_prescaled_bf16x2(e1) : e8m0_raw_bf16x2(e1);
                }

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_step = (ks << 1) + sub;
                    const int swiz_c = ((k_step << 1) + ld_cs) ^ (ld_r & 7);
                    uint32_t a_buf[2][4];
                    ldmatrix_x4(
                        a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                        smem_u32(s_A + ld_r * BK + (swiz_c << 3)));

                    uint32_t b[N_FRAGMENTS][2];
                    #pragma unroll
                    for (int pair = 0; pair < N_FRAGMENTS / 2; ++pair) {
                        const uint4* words = s_B + (k_step * 2 + pair) * 32 + lane;
                        const uint32_t w = reinterpret_cast<const uint32_t*>(words)[warp_j];
                        unpack_fp4_pairs<Prescaled>(
                            w, scales[2 * pair], scales[2 * pair + 1],
                            b[2 * pair][0], b[2 * pair][1],
                            b[2 * pair + 1][0], b[2 * pair + 1][1]);
                    }

                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const int cur = m & 1;
                        if (m + 1 < MT) {
                            const int nxt = cur ^ 1;
                            ldmatrix_x4(
                                a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                                smem_u32(s_A + (((m + 1) << 4) + ld_r) * BK + (swiz_c << 3)));
                        }
                        #pragma unroll
                        for (int n = 0; n < N_FRAGMENTS; ++n) {
                            mma_m16n8k16_bf16(
                                acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                a_buf[cur][0], a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                                b[n][0], b[n][1]);
                        }
                    }
                }
            }
        };

        int kt = 0;
        #pragma unroll 1
        for (; kt + STAGES <= num_k_tiles; kt += STAGES) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st)
                step(kt + st, st, (st + STAGES - 1) % STAGES);
        }
        #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            if (kt + st < num_k_tiles)
                step(kt + st, st, (st + STAGES - 1) % STAGES);
        }
    };

    switch (active_mt) {
        case 4: if constexpr (M_TILES >= 4) run_mt(std::integral_constant<int, 4>{}); break;
        case 3: if constexpr (M_TILES >= 3) run_mt(std::integral_constant<int, 3>{}); break;
        case 2: if constexpr (M_TILES >= 2) run_mt(std::integral_constant<int, 2>{}); break;
        default: run_mt(std::integral_constant<int, 1>{}); break;
    }

    cp_async_wait<0>();
    __syncthreads();

    const int active_rows = active_mt * 16;
    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;
    constexpr int COLS = FUSE_SWIGLU ? 64 : 128;
    constexpr int STRIDE = COLS + 8;
    const int warp_col = warp_id * 16;

    if constexpr (REDUCE_MODE == 2) {
        // Fused direct FP32 reduction into zeroed scratch C_f32[M, K]: stage
        // FP32 outputs through pipe_base (s_c_row/s_tw live in meta_bytes before
        // it), then emit 100% coalesced warp-per-row RED.E.ADD.F32 atomics.
        float* __restrict__ out_f32 = reinterpret_cast<float*>(pipe_base);
        constexpr int STRIDE_F32 = 132;
        static_assert(BM * STRIDE_F32 * 4 <= Tile::stages * Tile::stage_bytes,
                      "FP32 staging buffer exceeds pipeline SMEM");
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            if (m >= active_mt) continue;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = (m << 4) + gid + (h << 3);
                const float tw = mul_topk_weights ? s_tw[row] : 1.0f;
                #pragma unroll
                for (int n = 0; n < N_FRAGMENTS; ++n) {
                    const int col_o = warp_col + (n & 1) * 8 + (n >> 1) * 64 + tid_in_g * 2;
                    float v0 = acc[m][n][2 * h];
                    float v1 = acc[m][n][2 * h + 1];
                    if (mul_topk_weights) {
                        v0 *= tw;
                        v1 *= tw;
                    }
                    *reinterpret_cast<float2*>(out_f32 + row * STRIDE_F32 + col_o) =
                        float2{v0, v1};
                }
            }
        }
        __syncthreads();
        float* __restrict__ C_f32 = reinterpret_cast<float*>(C);
        for (int r = warp_id; r < active_rows; r += 4) {
            const int tok_slot = s_c_row[r];
            if (tok_slot < 0) continue;
            const int tok_id = tok_slot / top_k;
            if (tok_id >= size_m) continue;
            float* dst = C_f32 + static_cast<size_t>(tok_id) * static_cast<size_t>(size_n) +
                         n_tile * COLS;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = c * 32 + lane;
                atomicAdd(dst + col, out_f32[r * STRIDE_F32 + col]);
            }
        }
        return;
    }

    uint16_t* out = reinterpret_cast<uint16_t*>(pipe_base);
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        if (m >= active_mt) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = (m << 4) + gid + (h << 3);
            const float tw = mul_topk_weights ? s_tw[row] : 1.0f;
            #pragma unroll
            for (int n = 0; n < (FUSE_SWIGLU ? 2 : N_FRAGMENTS); ++n) {
                const int col_o = warp_col + (n & 1) * 8 + (n >> 1) * 64 + tid_in_g * 2;
                float v0 = acc[m][n][2 * h];
                float v1 = acc[m][n][2 * h + 1];
                if constexpr (FUSE_SWIGLU) {
                    v0 = silu_mul_clamp(v0, acc[m][n + 2][2 * h], swiglu_limit);
                    v1 = silu_mul_clamp(v1, acc[m][n + 2][2 * h + 1], swiglu_limit);
                } else if (mul_topk_weights) {
                    v0 *= tw;
                    v1 *= tw;
                }
                *reinterpret_cast<uint32_t*>(out + row * STRIDE + col_o) = pack_bf16x2(v0, v1);
            }
        }
    }
    __syncthreads();

    if constexpr (REDUCE_MODE == 1) {
        // Fused direct BF16x2 reduction into zeroed C[M, K], 1 warp per row:
        // 64 uint32 = 128 BF16 elements, 100% coalesced per warp.
        const size_t row_stride_u32 = static_cast<size_t>(size_n) >> 1;
        const int n_col_u32 = (n_tile * COLS) >> 1;
        #pragma unroll 1
        for (int r = warp_id; r < active_rows; r += 4) {
            const int row = s_c_row[r];
            if (row >= 0) {
                const int tok_id = row / top_k;
                if (tok_id >= size_m) continue;
                const uint32_t* src =
                    reinterpret_cast<const uint32_t*>(out + r * STRIDE);
                uint32_t* dst =
                    reinterpret_cast<uint32_t*>(C) + static_cast<size_t>(tok_id) * row_stride_u32 +
                    n_col_u32;
                #pragma unroll 1
                for (int c = 0; c < 2; ++c) {
                    const int col_u32 = c * 32 + lane;
                    bf16x2_atomic_add(dst + col_u32, src[col_u32]);
                }
            }
        }
    } else {
        constexpr int THREADS_PER_ROW = COLS / 8;
        const int out_col = (tid % THREADS_PER_ROW) * 8;
        const int out_cols = FUSE_SWIGLU ? (size_n >> 1) : size_n;
        for (int r = tid / THREADS_PER_ROW; r < active_rows; r += Tile::threads / THREADS_PER_ROW) {
            const int row = s_c_row[r];
            if (row >= 0) {
                *reinterpret_cast<uint4*>(C + static_cast<size_t>(row) * out_cols + n_tile * COLS + out_col) =
                    *reinterpret_cast<const uint4*>(out + r * STRIDE + out_col);
            }
        }
    }
}

// Sticky "SMEM attributes configured" bit per CUDA device, per kernel
// instantiation. Per-instantiation because every instantiation needs its own
// cudaFuncSetAttribute calls; per-device because a process may use many GPUs and
// each device must be configured exactly once.
template <int BM, bool FUSE_SWIGLU, bool Prescaled, int REDUCE_MODE = 0>
struct Bf16KernelState {
    static inline std::atomic<uint64_t> configured_mask{0};
};

// Applies the dynamic-SMEM attributes for one kernel instantiation on `dev`.
// cudaFuncSetAttribute must not run while a stream is capturing, so the launch
// path skips it under capture; opt_mxfp4_bf16tc_init() pre-configures every
// instantiation outside capture instead.
// Returns 0 when already configured or newly configured, -2 on attribute failure.
template <int BM, bool FUSE_SWIGLU, bool Prescaled, int REDUCE_MODE = 0>
static int ensure_bf16tc_attrs(int dev, bool stream_capturing) {
    using State = Bf16KernelState<BM, FUSE_SWIGLU, Prescaled, REDUCE_MODE>;
    const uint64_t dev_bit = 1ULL << static_cast<unsigned>(dev);
    if (State::configured_mask.load(std::memory_order_acquire) & dev_bit) {
        return 0;
    }
    if (stream_capturing) return 0;
    constexpr int smem = Bf16Tile<BM, FUSE_SWIGLU>::shared_bytes;
    if (cudaFuncSetAttribute(
            mxfp4_bf16tc_moe_kernel<BM, FUSE_SWIGLU, Prescaled, REDUCE_MODE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        return -2;
    }
    if (cudaFuncSetAttribute(
            mxfp4_bf16tc_moe_kernel<BM, FUSE_SWIGLU, Prescaled, REDUCE_MODE>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
        return -2;
    }
    State::configured_mask.fetch_or(dev_bit, std::memory_order_release);
    return 0;
}

template <int BM, bool FUSE_SWIGLU, bool Prescaled, int REDUCE_MODE = 0>
static int launch_bf16tc_moe(
    const void* A, const void* B_marlin, const void* S_marlin, void* C,
    const void* sorted_token_ids, const void* expert_ids,
    const void* num_tokens_post_padded, const void* topk_weights,
    int size_m, int size_n, int size_k, int top_k, int a_div_topk,
    int mul_topk_weights, float swiglu_limit, int max_m_blocks,
    int num_experts, cudaStream_t stream) {
    // Reject anything that would make the kernel index out of bounds instead of
    // relying on silent divergence on the device.
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || top_k <= 0 ||
        max_m_blocks <= 0 || num_experts <= 0) {
        return -1;
    }
    if ((size_n & 127) != 0 || (size_k & 63) != 0) return -1;
    if (A == nullptr || B_marlin == nullptr || S_marlin == nullptr ||
        C == nullptr || sorted_token_ids == nullptr || expert_ids == nullptr ||
        num_tokens_post_padded == nullptr) {
        return -1;
    }
    if (mul_topk_weights != 0 && topk_weights == nullptr) return -1;
    if (((reinterpret_cast<uintptr_t>(A)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(B_marlin)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(S_marlin)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(C)) & 15u) != 0u) {
        return -1;
    }
    const int num_n_tiles = size_n >> 7;
    const int64_t grid64 =
        static_cast<int64_t>(max_m_blocks) * static_cast<int64_t>(num_n_tiles);
    if (grid64 <= 0 || grid64 > static_cast<int64_t>(INT_MAX)) return -1;
    const int grid = static_cast<int>(grid64);

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -3;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
        cap_status = cudaStreamCaptureStatusNone;
    }
    if (ensure_bf16tc_attrs<BM, FUSE_SWIGLU, Prescaled, REDUCE_MODE>(
            dev, cap_status != cudaStreamCaptureStatusNone) != 0) {
        return -2;
    }

    mxfp4_bf16tc_moe_kernel<BM, FUSE_SWIGLU, Prescaled, REDUCE_MODE>
        <<<grid, Bf16Tile<BM, FUSE_SWIGLU>::threads, Bf16Tile<BM, FUSE_SWIGLU>::shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(A),
            reinterpret_cast<const uint4*>(B_marlin),
            reinterpret_cast<const uint8_t*>(S_marlin),
            reinterpret_cast<__nv_bfloat16*>(C),
            reinterpret_cast<const int32_t*>(sorted_token_ids),
            reinterpret_cast<const int32_t*>(expert_ids),
            reinterpret_cast<const int32_t*>(num_tokens_post_padded),
            reinterpret_cast<const float*>(topk_weights),
            size_m, size_n, size_k, top_k, a_div_topk,
            mul_topk_weights, swiglu_limit, max_m_blocks, num_experts);
    // cudaPeekAtLastError (not cudaGetLastError) keeps sticky errors raised by
    // unrelated earlier ops visible to the caller.
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -2;
}

template <int BM, bool Prescaled>
static int launch_bf16tc_w2_reduce_impl(
    int reduce_mode, const void* Mid, const void* B_marlin, const void* S_marlin,
    void* C, const void* sorted_token_ids, const void* expert_ids,
    const void* num_tokens_post_padded, const void* topk_weights,
    int size_m, int size_n, int size_k, int top_k, int mul_topk_weights,
    int max_m_blocks, int num_experts, cudaStream_t stream) {
    if (reduce_mode == 1) {
        return launch_bf16tc_moe<BM, false, Prescaled, 1>(
            Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids,
            num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k,
            1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
    }
    return launch_bf16tc_moe<BM, false, Prescaled, 2>(
        Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids,
        num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k,
        1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
}

__device__ __forceinline__ int warp_inclusive_scan(int v) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// Vectorized FP32 -> BF16 cast for REDUCE_MODE=2 (4 floats per thread, 256
// threads/block). n is always a multiple of 4 for validated MoE shapes.
__global__ __launch_bounds__(256)
void f32_to_bf16_vec_kernel(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t base = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (base + 3 < n) {
        const float4 v = reinterpret_cast<const float4*>(in)[base >> 2];
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 p;
        p.x = *reinterpret_cast<const uint32_t*>(&a);
        p.y = *reinterpret_cast<const uint32_t*>(&b);
        reinterpret_cast<uint2*>(out)[base >> 2] = p;
    } else {
        for (int64_t i = base; i < n; ++i) out[i] = __float2bfloat16(in[i]);
    }
}

// Track #7: single-CTA CUDA-Graph-safe hybrid align for Pure TP=4.
// Splits slots per expert into `sm` (0 < cnt <= thresh, block size sm_bs) and
// `lg` (cnt > thresh, block size lg_bs). Intra-expert slot order is
// non-deterministic because Pass 3 scatters with cross-warp atomicAdd; the
// slot-major REDUCE_MODE=0 output is still bit-exact. Shared: 2*512+2 int32
// = 4104 B.
__global__ __launch_bounds__(512, 1)
void sm80_align_hybrid_tp4_kernel(
    const int32_t* __restrict__ topk_ids,
    int slots,
    int num_experts,
    int thresh,
    int sm_bs,
    int lg_bs,
    int32_t* __restrict__ sorted_sm,
    int32_t* __restrict__ eids_sm,
    int32_t* __restrict__ ntpp_sm,
    int32_t* __restrict__ sorted_lg,
    int32_t* __restrict__ eids_lg,
    int32_t* __restrict__ ntpp_lg) {
    __shared__ int32_t s_buf[2 * 512 + 2];
    int32_t* s_cnt = s_buf;
    int32_t* s_cur = s_buf + 512;
    int32_t* s_tot = s_buf + 1024;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    // Pass 1: count valid expert occurrences in shared memory.
    if (tid < num_experts) s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < slots; i += 512) {
        const int e = topk_ids[i];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(num_experts)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    // Pass 2: block-wide exclusive prefix over padded sm/lg token counts.
    const int c = (tid < num_experts) ? s_cnt[tid] : 0;
    const int sm_pad =
        (c > 0 && c <= thresh) ? (((c + sm_bs - 1) / sm_bs) * sm_bs) : 0;
    const int lg_pad =
        (c > thresh) ? (((c + lg_bs - 1) / lg_bs) * lg_bs) : 0;

    const int sm_inc = warp_inclusive_scan(sm_pad);
    if (lane == 31) s_cur[wid] = sm_inc;
    __syncthreads();
    if (wid == 0) {
        int w = (lane < 16) ? s_cur[lane] : 0;
        w = warp_inclusive_scan(w);
        if (lane < 16) s_cur[lane] = w;
        if (lane == 15) s_tot[0] = w;
    }
    __syncthreads();
    const int sm_excl = sm_inc - sm_pad + ((wid > 0) ? s_cur[wid - 1] : 0);
    __syncthreads();

    const int lg_inc = warp_inclusive_scan(lg_pad);
    if (lane == 31) s_cur[wid] = lg_inc;
    __syncthreads();
    if (wid == 0) {
        int w = (lane < 16) ? s_cur[lane] : 0;
        w = warp_inclusive_scan(w);
        if (lane < 16) s_cur[lane] = w;
        if (lane == 15) s_tot[1] = w;
    }
    __syncthreads();
    const int lg_excl = lg_inc - lg_pad + ((wid > 0) ? s_cur[wid - 1] : 0);
    __syncthreads();

    if (tid < num_experts) {
        if (c > 0 && c <= thresh) {
            const int blks = (c + sm_bs - 1) / sm_bs;
            const int b0 = sm_excl / sm_bs;
            for (int k = 0; k < blks; ++k) eids_sm[b0 + k] = tid;
            s_cur[tid] = sm_excl;
        } else if (c > thresh) {
            const int blks = (c + lg_bs - 1) / lg_bs;
            const int b0 = lg_excl / lg_bs;
            for (int k = 0; k < blks; ++k) eids_lg[b0 + k] = tid;
            s_cur[tid] = lg_excl;
        } else {
            s_cur[tid] = 0;
        }
    }
    __syncthreads();

    const int total_sm = s_tot[0];
    const int total_lg = s_tot[1];
    if (tid == 0) {
        *ntpp_sm = total_sm;
        *ntpp_lg = total_lg;
    }
    for (int i = tid; i < total_sm; i += 512) sorted_sm[i] = slots;
    for (int i = tid; i < total_lg; i += 512) sorted_lg[i] = slots;
    __syncthreads();

    // Pass 3: scatter slot indices into their bucket (valid values only).
    for (int i = tid; i < slots; i += 512) {
        const int e = topk_ids[i];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(num_experts)) {
            const int pos = atomicAdd(&s_cur[e], 1);
            if (s_cnt[e] <= thresh) {
                sorted_sm[pos] = i;
            } else {
                sorted_lg[pos] = i;
            }
        }
    }
}

// Half-open byte-range overlap test with uintptr_t overflow-safe arithmetic.
static inline bool ranges_overlap(const void* a, size_t a_bytes,
                                  const void* b, size_t b_bytes) {
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return !(ua + a_bytes <= ub || ub + b_bytes <= ua);
}

}  // namespace opt_bf16tc

extern "C" {

// Eagerly configures the dynamic-SMEM attributes of all 20 MoE kernel instantiations
// on the *current* CUDA device. Call this once per device outside graph capture
// (see patch_track_b_v2.py) so no cudaFuncSetAttribute call happens inside capture.
int opt_mxfp4_bf16tc_init(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -3;
    int rc = 0;
    auto step = [&rc](int r) {
        if (r != 0 && rc == 0) rc = r;
    };
    step(opt_bf16tc::ensure_bf16tc_attrs<16, true, true>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, true, true>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, true, true>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<16, true, false>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, true, false>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, true, false>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<16, false, true>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, false, true>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, false, true>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<16, false, false>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, false, false>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, false, false>(dev, false));
    // Fused w2 direct-reduction instantiations (BM in {32, 64}, both scale modes).
    step(opt_bf16tc::ensure_bf16tc_attrs<32, false, true, 1>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, false, true, 1>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, false, false, 1>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, false, false, 1>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, false, true, 2>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, false, true, 2>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<32, false, false, 2>(dev, false));
    step(opt_bf16tc::ensure_bf16tc_attrs<64, false, false, 2>(dev, false));
    return rc;
}

int opt_mxfp4_bf16tc_w13_swiglu(
    const void* A, const void* B_marlin, const void* S_marlin, void* Mid,
    const void* sorted_token_ids, const void* expert_ids,
    const void* num_tokens_post_padded,
    int size_m, int size_n, int size_k, int top_k,
    int bm, int max_m_blocks, int num_experts, int prescaled,
    float swiglu_limit, void* stream_ptr) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (prescaled) {
        switch (bm) {
            case 16: return opt_bf16tc::launch_bf16tc_moe<16, true, true>(A, B_marlin, S_marlin, Mid, sorted_token_ids, expert_ids, num_tokens_post_padded, nullptr, size_m, size_n, size_k, top_k, top_k, 0, swiglu_limit, max_m_blocks, num_experts, stream);
            case 32: return opt_bf16tc::launch_bf16tc_moe<32, true, true>(A, B_marlin, S_marlin, Mid, sorted_token_ids, expert_ids, num_tokens_post_padded, nullptr, size_m, size_n, size_k, top_k, top_k, 0, swiglu_limit, max_m_blocks, num_experts, stream);
            case 64: return opt_bf16tc::launch_bf16tc_moe<64, true, true>(A, B_marlin, S_marlin, Mid, sorted_token_ids, expert_ids, num_tokens_post_padded, nullptr, size_m, size_n, size_k, top_k, top_k, 0, swiglu_limit, max_m_blocks, num_experts, stream);
            default: return -3;
        }
    } else {
        switch (bm) {
            case 16: return opt_bf16tc::launch_bf16tc_moe<16, true, false>(A, B_marlin, S_marlin, Mid, sorted_token_ids, expert_ids, num_tokens_post_padded, nullptr, size_m, size_n, size_k, top_k, top_k, 0, swiglu_limit, max_m_blocks, num_experts, stream);
            case 32: return opt_bf16tc::launch_bf16tc_moe<32, true, false>(A, B_marlin, S_marlin, Mid, sorted_token_ids, expert_ids, num_tokens_post_padded, nullptr, size_m, size_n, size_k, top_k, top_k, 0, swiglu_limit, max_m_blocks, num_experts, stream);
            case 64: return opt_bf16tc::launch_bf16tc_moe<64, true, false>(A, B_marlin, S_marlin, Mid, sorted_token_ids, expert_ids, num_tokens_post_padded, nullptr, size_m, size_n, size_k, top_k, top_k, 0, swiglu_limit, max_m_blocks, num_experts, stream);
            default: return -3;
        }
    }
}

int opt_mxfp4_bf16tc_w2(
    const void* Mid, const void* B_marlin, const void* S_marlin, void* C,
    const void* sorted_token_ids, const void* expert_ids,
    const void* num_tokens_post_padded, const void* topk_weights,
    int size_m, int size_n, int size_k, int top_k,
    int mul_topk_weights, int bm, int max_m_blocks, int num_experts,
    int prescaled, void* stream_ptr) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (prescaled) {
        switch (bm) {
            case 16: return opt_bf16tc::launch_bf16tc_moe<16, false, true>(Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k, 1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
            case 32: return opt_bf16tc::launch_bf16tc_moe<32, false, true>(Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k, 1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
            case 64: return opt_bf16tc::launch_bf16tc_moe<64, false, true>(Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k, 1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
            default: return -3;
        }
    } else {
        switch (bm) {
            case 16: return opt_bf16tc::launch_bf16tc_moe<16, false, false>(Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k, 1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
            case 32: return opt_bf16tc::launch_bf16tc_moe<32, false, false>(Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k, 1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
            case 64: return opt_bf16tc::launch_bf16tc_moe<64, false, false>(Mid, B_marlin, S_marlin, C, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, size_m, size_n, size_k, top_k, 1, mul_topk_weights, 0.0f, max_m_blocks, num_experts, stream);
            default: return -3;
        }
    }
}

int opt_mxfp4_bf16tc_w2_reduce(
    const void* Mid, const void* B_marlin, const void* S_marlin,
    void* Out_bf16, void* Scratch_f32,
    const void* sorted_token_ids, const void* expert_ids,
    const void* num_tokens_post_padded, const void* topk_weights,
    int size_m, int size_n, int size_k, int top_k,
    int mul_topk_weights, int bm, int max_m_blocks, int num_experts,
    int prescaled, int reduce_mode, void* stream_ptr) {
    if (reduce_mode != 1 && reduce_mode != 2) return -1;
    if (bm != 32 && bm != 64) return -3;
    if (size_m <= 0 || size_n <= 0 || size_k <= 0 || top_k <= 0 ||
        max_m_blocks <= 0 || num_experts <= 0) {
        return -1;
    }
    if ((size_n & 127) != 0 || (size_k & 63) != 0) return -1;
    const int64_t grid64 = static_cast<int64_t>(max_m_blocks) *
                           static_cast<int64_t>(size_n >> 7);
    if (grid64 <= 0 || grid64 > static_cast<int64_t>(INT_MAX)) return -1;
    if (Mid == nullptr || B_marlin == nullptr || S_marlin == nullptr ||
        sorted_token_ids == nullptr || expert_ids == nullptr ||
        num_tokens_post_padded == nullptr) {
        return -1;
    }
    if (mul_topk_weights != 0 && topk_weights == nullptr) return -1;
    if (Out_bf16 == nullptr ||
        ((reinterpret_cast<uintptr_t>(Out_bf16)) & 15u) != 0u) {
        return -1;
    }
    if (reduce_mode == 2 &&
        (Scratch_f32 == nullptr ||
         ((reinterpret_cast<uintptr_t>(Scratch_f32)) & 15u) != 0u)) {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(Mid)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(B_marlin)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(S_marlin)) & 15u) != 0u) {
        return -1;
    }
    // Byte-range overlap validation must happen before any cudaMemsetAsync /
    // kernel launch mutates caller buffers.
    const size_t out_bytes = static_cast<size_t>(size_m) *
                             static_cast<size_t>(size_n) *
                             sizeof(__nv_bfloat16);
    const size_t mid_bytes = static_cast<size_t>(size_m) *
                             static_cast<size_t>(top_k) *
                             static_cast<size_t>(size_k) *
                             sizeof(__nv_bfloat16);
    const size_t f32_bytes = static_cast<size_t>(size_m) *
                             static_cast<size_t>(size_n) * sizeof(float);
    if (reduce_mode == 1) {
        if (opt_bf16tc::ranges_overlap(Out_bf16, out_bytes, Mid, mid_bytes)) {
            return -1;
        }
    } else {
        // REDUCE_MODE=2: w2 writes Scratch_f32, then the cast writes Out_bf16
        // after w2 finishes reading Mid, so Out_bf16 == Mid is safe on the
        // same stream; only reject Scratch_f32 overlapping Mid or Out_bf16.
        if (opt_bf16tc::ranges_overlap(Scratch_f32, f32_bytes, Mid, mid_bytes) ||
            opt_bf16tc::ranges_overlap(Scratch_f32, f32_bytes, Out_bf16, out_bytes)) {
            return -1;
        }
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -3;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
        cap_status = cudaStreamCaptureStatusNone;
    }
    const bool capturing = cap_status != cudaStreamCaptureStatusNone;
    int attr_rc = 0;
    if (prescaled) {
        if (reduce_mode == 1) {
            attr_rc = (bm == 32)
                ? opt_bf16tc::ensure_bf16tc_attrs<32, false, true, 1>(dev, capturing)
                : opt_bf16tc::ensure_bf16tc_attrs<64, false, true, 1>(dev, capturing);
        } else {
            attr_rc = (bm == 32)
                ? opt_bf16tc::ensure_bf16tc_attrs<32, false, true, 2>(dev, capturing)
                : opt_bf16tc::ensure_bf16tc_attrs<64, false, true, 2>(dev, capturing);
        }
    } else {
        if (reduce_mode == 1) {
            attr_rc = (bm == 32)
                ? opt_bf16tc::ensure_bf16tc_attrs<32, false, false, 1>(dev, capturing)
                : opt_bf16tc::ensure_bf16tc_attrs<64, false, false, 1>(dev, capturing);
        } else {
            attr_rc = (bm == 32)
                ? opt_bf16tc::ensure_bf16tc_attrs<32, false, false, 2>(dev, capturing)
                : opt_bf16tc::ensure_bf16tc_attrs<64, false, false, 2>(dev, capturing);
        }
    }
    if (attr_rc != 0) return attr_rc;
    auto run_kernel = [&]() -> int {
        if (reduce_mode == 1) {
            if (cudaMemsetAsync(Out_bf16, 0, out_bytes, stream) != cudaSuccess) return -2;
            if (prescaled) {
                if (bm == 32)
                    return opt_bf16tc::launch_bf16tc_w2_reduce_impl<32, true>(
                        reduce_mode, Mid, B_marlin, S_marlin, Out_bf16,
                        sorted_token_ids, expert_ids, num_tokens_post_padded,
                        topk_weights, size_m, size_n, size_k, top_k,
                        mul_topk_weights, max_m_blocks, num_experts, stream);
                return opt_bf16tc::launch_bf16tc_w2_reduce_impl<64, true>(
                    reduce_mode, Mid, B_marlin, S_marlin, Out_bf16,
                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                    topk_weights, size_m, size_n, size_k, top_k,
                    mul_topk_weights, max_m_blocks, num_experts, stream);
            }
            if (bm == 32)
                return opt_bf16tc::launch_bf16tc_w2_reduce_impl<32, false>(
                    reduce_mode, Mid, B_marlin, S_marlin, Out_bf16,
                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                    topk_weights, size_m, size_n, size_k, top_k,
                    mul_topk_weights, max_m_blocks, num_experts, stream);
            return opt_bf16tc::launch_bf16tc_w2_reduce_impl<64, false>(
                reduce_mode, Mid, B_marlin, S_marlin, Out_bf16,
                sorted_token_ids, expert_ids, num_tokens_post_padded,
                topk_weights, size_m, size_n, size_k, top_k,
                mul_topk_weights, max_m_blocks, num_experts, stream);
        }
        if (cudaMemsetAsync(Scratch_f32, 0, f32_bytes, stream) != cudaSuccess) return -2;
        if (prescaled) {
            if (bm == 32)
                return opt_bf16tc::launch_bf16tc_w2_reduce_impl<32, true>(
                    reduce_mode, Mid, B_marlin, S_marlin, Scratch_f32,
                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                    topk_weights, size_m, size_n, size_k, top_k,
                    mul_topk_weights, max_m_blocks, num_experts, stream);
            return opt_bf16tc::launch_bf16tc_w2_reduce_impl<64, true>(
                reduce_mode, Mid, B_marlin, S_marlin, Scratch_f32,
                sorted_token_ids, expert_ids, num_tokens_post_padded,
                topk_weights, size_m, size_n, size_k, top_k,
                mul_topk_weights, max_m_blocks, num_experts, stream);
        }
        if (bm == 32)
            return opt_bf16tc::launch_bf16tc_w2_reduce_impl<32, false>(
                reduce_mode, Mid, B_marlin, S_marlin, Scratch_f32,
                sorted_token_ids, expert_ids, num_tokens_post_padded,
                topk_weights, size_m, size_n, size_k, top_k,
                mul_topk_weights, max_m_blocks, num_experts, stream);
        return opt_bf16tc::launch_bf16tc_w2_reduce_impl<64, false>(
            reduce_mode, Mid, B_marlin, S_marlin, Scratch_f32,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            topk_weights, size_m, size_n, size_k, top_k,
            mul_topk_weights, max_m_blocks, num_experts, stream);
    };
    int rc = run_kernel();
    if (rc != 0) return rc;
    if (reduce_mode == 1) return 0;
    const int64_t n = static_cast<int64_t>(size_m) * static_cast<int64_t>(size_n);
    const int64_t cast_grid64 = (n + 1023) / 1024;
    if (cast_grid64 <= 0 || cast_grid64 > static_cast<int64_t>(INT_MAX)) return -1;
    opt_bf16tc::f32_to_bf16_vec_kernel<<<static_cast<int>(cast_grid64), 256, 0, stream>>>(
        reinterpret_cast<const float*>(Scratch_f32),
        reinterpret_cast<__nv_bfloat16*>(Out_bf16), n);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -2;
}

int sm80_align_hybrid_tp4(
    const int32_t* topk_ids,
    int slots,
    int num_experts,
    int thresh,
    int sm_bs,
    int lg_bs,
    int32_t* sorted_sm,
    int32_t* eids_sm,
    int32_t* ntpp_sm,
    int32_t* sorted_lg,
    int32_t* eids_lg,
    int32_t* ntpp_lg,
    int64_t stream_ptr) {
    if (topk_ids == nullptr || sorted_sm == nullptr || eids_sm == nullptr ||
        ntpp_sm == nullptr || sorted_lg == nullptr || eids_lg == nullptr ||
        ntpp_lg == nullptr) {
        return -1;
    }
    if (slots < 0 || slots > 4096) return -1;
    if (num_experts < 1 || num_experts > 512) return -1;
    if (thresh < 0) return -1;
    if (!(sm_bs == 8 || sm_bs == 16)) return -1;
    if (!(lg_bs == 16 || lg_bs == 32 || lg_bs == 64)) return -1;
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    opt_bf16tc::sm80_align_hybrid_tp4_kernel<<<1, 512, 0, stream>>>(
        topk_ids, slots, num_experts, thresh, sm_bs, lg_bs,
        sorted_sm, eids_sm, ntpp_sm, sorted_lg, eids_lg, ntpp_lg);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"
