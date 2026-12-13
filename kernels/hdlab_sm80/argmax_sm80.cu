// SPDX-License-Identifier: Apache-2.0
// HDLAB v10.1 (OPT-2): Fused SM80 TP-local greedy argmax + 16B packet pack + post-AllGather reduce.
// Compiled WITHOUT --use_fast_math (strict IEEE-754 NaN/Inf/tie semantics, 0 B register spill).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

namespace hdlab_argmax_sm80 {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float sanitize_logit(float x) {
    return isnan(x) ? -INFINITY : x;
}

__device__ __forceinline__ void update_best(
    float& best_val, int& best_idx, float val, int idx) {
    if (val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

template <int DTYPE>
__device__ __forceinline__ void scan_row(
    const void* __restrict__ row_ptr,
    int valid,
    int tid,
    float& best_val,
    int& best_idx) {
    if constexpr (DTYPE == 0) {
        // float32
        const float* p = static_cast<const float*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 2) : 0;
        if (vec_n > 0) {
            const float4* pv = reinterpret_cast<const float4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                float4 x = pv[v];
                int base = v << 2;
                update_best(best_val, best_idx, sanitize_logit(x.x), base);
                update_best(best_val, best_idx, sanitize_logit(x.y), base + 1);
                update_best(best_val, best_idx, sanitize_logit(x.z), base + 2);
                update_best(best_val, best_idx, sanitize_logit(x.w), base + 3);
            }
        }
        for (int i = (vec_n << 2) + tid; i < valid; i += kThreads) {
            update_best(best_val, best_idx, sanitize_logit(p[i]), i);
        }
    } else if constexpr (DTYPE == 1) {
        // bfloat16
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                int base = v << 3;
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu))), base);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x >> 16))), base + 1);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu))), base + 2);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y >> 16))), base + 3);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z & 0xFFFFu))), base + 4);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z >> 16))), base + 5);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w & 0xFFFFu))), base + 6);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w >> 16))), base + 7);
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            update_best(best_val, best_idx, sanitize_logit(__bfloat162float(p[i])), i);
        }
    } else {
        // float16
        const __half* p = static_cast<const __half*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                int base = v << 3;
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x & 0xFFFFu))), base);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x >> 16))), base + 1);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y & 0xFFFFu))), base + 2);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y >> 16))), base + 3);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z & 0xFFFFu))), base + 4);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z >> 16))), base + 5);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w & 0xFFFFu))), base + 6);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w >> 16))), base + 7);
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            update_best(best_val, best_idx, sanitize_logit(__half2float(p[i])), i);
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(kThreads) void tp_local_argmax_pack_kernel(
    const void* __restrict__ logits,
    float* __restrict__ pkt_out,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_val = -INFINITY;
    int best_idx = INT_MAX;

    if (valid > 0) {
        const uint8_t* row_ptr = static_cast<const uint8_t*>(logits) + int64_t(row) * row_stride_bytes;
        scan_row<DTYPE>(row_ptr, valid, tid, best_val, best_idx);
    }

    // Warp reduction: exact max with smallest-index tie breaking
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
        int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
        update_best(best_val, best_idx, ov, oi);
    }

    __shared__ float smem_val[kWarps];
    __shared__ int smem_idx[kWarps];
    if (lane == 0) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kWarps) ? smem_val[lane] : -INFINITY;
        int wi = (lane < kWarps) ? smem_idx[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
            int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            update_best(wv, wi, ov, oi);
        }
        if (lane == 0) {
            int local_id = (wi == INT_MAX) ? 0 : wi;
            int global_id = vocab_start + local_id;
            float4 pkt = make_float4(wv, __int_as_float(global_id), 0.0f, 0.0f);
            reinterpret_cast<float4*>(pkt_out)[row] = pkt;
        }
    }
}

__global__ __launch_bounds__(128) void tp_ag_reduce_argmax_kernel(
    const float* __restrict__ gathered,
    int64_t* __restrict__ out_ids,
    int M,
    int tp) {
    const int m = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (m >= M) return;
    const float* base = gathered + int64_t(m) * tp * 4;
    float best_v = base[0];
    int best_id = __float_as_int(base[1]);
    for (int r = 1; r < tp; ++r) {
        float v = base[r * 4];
        if (v > best_v) {
            best_v = v;
            best_id = __float_as_int(base[r * 4 + 1]);
        }
    }
    out_ids[m] = int64_t(best_id);
}

// ===========================================================================
// HDLAB v10.2 helpers: exact Triton-compatible Philox-4x32-10, Gumbel, online LSE
// ===========================================================================
__device__ __forceinline__ int64_t load_idx(const void* ptr, int idx, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ int64_t load_draft_tok(const void* ptr, int idx, int is_i32) {
    return is_i32 ? static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx])
                  : static_cast<const int64_t*>(ptr)[idx];
}

__device__ __forceinline__ float load_elem_dyn(const void* row_ptr, int col, int dtype_code) {
    if (dtype_code == 0) {
        return static_cast<const float*>(row_ptr)[col];
    } else if (dtype_code == 1) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(row_ptr)[col]);
    } else {
        return __half2float(static_cast<const __half*>(row_ptr)[col]);
    }
}

__device__ __forceinline__ int64_t dtype_elem_bytes(int dtype_code) {
    return (dtype_code == 0) ? 4LL : 2LL;
}

__device__ __forceinline__ uint32_t philox4x32_10_first(uint64_t seed, uint64_t offset) {
    uint32_t c0 = static_cast<uint32_t>(offset);
    uint32_t c1 = static_cast<uint32_t>(offset >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t A = 0xD2511F53u;
    constexpr uint32_t B = 0xCD9E8D57u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t oc0 = c0;
        uint32_t oc2 = c2;
        c0 = __umulhi(B, oc2) ^ c1 ^ k0;
        c2 = __umulhi(A, oc0) ^ c3 ^ k1;
        c1 = B * oc2;
        c3 = A * oc0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ float philox_u32_to_uniform_f32(uint32_t raw) {
    // Two's complement: ~raw == -int32(raw) - 1 for all negative int32 values including INT32_MIN.
    uint32_t x = (raw & 0x80000000u) ? (~raw) : raw;
    return fmaxf(static_cast<float>(x) * 4.6566127342e-10f, 4.6566127342e-10f);
}

__device__ __forceinline__ float gumbel_noise_f32(uint64_t gumbel_seed_u64, uint32_t global_tok_id) {
    float u = philox_u32_to_uniform_f32(
        philox4x32_10_first(gumbel_seed_u64, static_cast<uint64_t>(global_tok_id)));
    return -logf(-log1pf(-u));
}

__device__ __forceinline__ uint64_t make_gumbel_seed(int64_t seed_i64, int64_t pos_i64, int is_drafting) {
    int64_t off = pos_i64 + (is_drafting ? (1LL << 30) : 0LL);
    int32_t gs_i32 = static_cast<int32_t>(
        philox4x32_10_first(static_cast<uint64_t>(seed_i64), static_cast<uint64_t>(off)));
    return static_cast<uint64_t>(static_cast<int64_t>(gs_i32));
}

__device__ __forceinline__ void online_lse_add(float& mx, float& se, float x) {
    if (x == -INFINITY) return;
    if (mx == -INFINITY) {
        mx = x;
        se = 1.0f;
    } else if (isinf(mx) && mx > 0.0f) {
        se = 1.0f;
    } else if (x > mx) {
        se = se * expf(mx - x) + 1.0f;
        mx = x;
    } else {
        se += expf(x - mx);
    }
}

__device__ __forceinline__ void online_lse_merge(float& mx, float& se, float omx, float ose) {
    if (omx == -INFINITY) return;
    if (mx == -INFINITY) {
        mx = omx;
        se = ose;
    } else if (isinf(mx) && mx > 0.0f) {
        se = 1.0f;
    } else if (isinf(omx) && omx > 0.0f) {
        mx = omx;
        se = 1.0f;
    } else if (omx > mx) {
        se = se * expf(mx - omx) + ose;
        mx = omx;
    } else {
        se += ose * expf(omx - mx);
    }
}

__device__ __forceinline__ float cta_reduce_lse(float mx, float se, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float omx = __shfl_xor_sync(0xffffffffu, mx, offset);
        float ose = __shfl_xor_sync(0xffffffffu, se, offset);
        online_lse_merge(mx, se, omx, ose);
    }
    __shared__ float smem_mx[kWarps];
    __shared__ float smem_se[kWarps];
    if (lane == 0) {
        smem_mx[warp] = mx;
        smem_se[warp] = se;
    }
    __syncthreads();
    float out_lse = -INFINITY;
    if (warp == 0) {
        float wmx = (lane < kWarps) ? smem_mx[lane] : -INFINITY;
        float wse = (lane < kWarps) ? smem_se[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float omx = __shfl_xor_sync(0xffffffffu, wmx, offset);
            float ose = __shfl_xor_sync(0xffffffffu, wse, offset);
            online_lse_merge(wmx, wse, omx, ose);
        }
        if (lane == 0) {
            out_lse = (wmx == -INFINITY) ? -INFINITY : (isinf(wmx) ? wmx : (wmx + logf(wse)));
        }
    }
    __syncthreads();
    return out_lse;
}

template <int DTYPE>
__device__ __forceinline__ void scan_lse_row(
    const void* __restrict__ row_ptr,
    int valid,
    int tid,
    float temp,
    float& mx,
    float& se) {
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 2) : 0;
        if (vec_n > 0) {
            const float4* pv = reinterpret_cast<const float4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                float4 x = pv[v];
                float a0 = sanitize_logit(x.x);
                if (a0 != -INFINITY) online_lse_add(mx, se, a0 / temp);
                float a1 = sanitize_logit(x.y);
                if (a1 != -INFINITY) online_lse_add(mx, se, a1 / temp);
                float a2 = sanitize_logit(x.z);
                if (a2 != -INFINITY) online_lse_add(mx, se, a2 / temp);
                float a3 = sanitize_logit(x.w);
                if (a3 != -INFINITY) online_lse_add(mx, se, a3 / temp);
            }
        }
        for (int i = (vec_n << 2) + tid; i < valid; i += kThreads) {
            float a = sanitize_logit(p[i]);
            if (a != -INFINITY) online_lse_add(mx, se, a / temp);
        }
    } else if constexpr (DTYPE == 1) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                #pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                    uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                    float a0 = sanitize_logit(__bfloat162float(__ushort_as_bfloat16(w & 0xFFFFu)));
                    if (a0 != -INFINITY) online_lse_add(mx, se, a0 / temp);
                    float a1 = sanitize_logit(__bfloat162float(__ushort_as_bfloat16(w >> 16)));
                    if (a1 != -INFINITY) online_lse_add(mx, se, a1 / temp);
                }
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            float a = sanitize_logit(__bfloat162float(p[i]));
            if (a != -INFINITY) online_lse_add(mx, se, a / temp);
        }
    } else {
        const __half* p = static_cast<const __half*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                #pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                    uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                    float a0 = sanitize_logit(__half2float(__ushort_as_half(w & 0xFFFFu)));
                    if (a0 != -INFINITY) online_lse_add(mx, se, a0 / temp);
                    float a1 = sanitize_logit(__half2float(__ushort_as_half(w >> 16)));
                    if (a1 != -INFINITY) online_lse_add(mx, se, a1 / temp);
                }
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            float a = sanitize_logit(__half2float(p[i]));
            if (a != -INFINITY) online_lse_add(mx, se, a / temp);
        }
    }
}

__device__ __forceinline__ int64_t reduce_ag_row_greedy(
    const float* __restrict__ gathered, int row, int tp) {
    const float* base = gathered + int64_t(row) * tp * 4;
    float best_v = base[0];
    int best_id = __float_as_int(base[1]);
    for (int rk = 1; rk < tp; ++rk) {
        float v = base[rk * 4];
        if (v > best_v) {
            best_v = v;
            best_id = __float_as_int(base[rk * 4 + 1]);
        }
    }
    return int64_t(best_id);
}

// ===========================================================================
// (A) [OPT-R2-2] Fused post-AG reduce + greedy verify
// ===========================================================================
__global__ __launch_bounds__(128) void tp_ag_reduce_and_greedy_verify_kernel(
    const float* __restrict__ gathered,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    int64_t* __restrict__ sampled_out,
    int32_t* __restrict__ num_sampled_out,
    int num_reqs,
    int tp,
    int width) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= num_reqs) return;

    int64_t* out_row = sampled_out + int64_t(r) * width;
    for (int k = 0; k < width; ++k) {
        out_row[k] = -1LL;
    }

    const int start_idx = cu_num_logits[r];
    const int end_idx = cu_num_logits[r + 1];
    if (end_idx <= start_idx) {
        num_sampled_out[r] = 0;
        return;
    }

    const int num_draft = end_idx - start_idx - 1;
    int accepted = 0;
    bool verifying = true;
    const int limit = (num_draft < width) ? num_draft : width;
    for (int i = 0; i < limit; ++i) {
        const int64_t t_tok = reduce_ag_row_greedy(gathered, start_idx + i, tp);
        const int64_t d_tok = load_draft_tok(draft_sampled, start_idx + i + 1, draft_is_i32);
        out_row[i] = t_tok;
        if (d_tok >= 0 && t_tok == d_tok) {
            ++accepted;
        } else {
            verifying = false;
            break;
        }
    }
    if (verifying && num_draft >= 0 && num_draft < width) {
        out_row[num_draft] = reduce_ag_row_greedy(gathered, start_idx + num_draft, tp);
    }
    num_sampled_out[r] = accepted + 1;
}

// ===========================================================================
// (B) [R-1] Single-CTA adaptive budget ranker + offsets
// ===========================================================================
__global__ __launch_bounds__(256) void adaptive_budget_and_offsets_kernel(
    const float* __restrict__ conf_probs,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const int32_t* __restrict__ packed_meta,
    int32_t* __restrict__ out_capacities,
    int32_t* __restrict__ out_cu_num_logits,
    int32_t* __restrict__ out_query_start_loc,
    int num_reqs,
    int max_num_reqs,
    int num_steps,
    int draft_budget,
    int num_bonus_tokens,
    int num_tokens_total) {
    __shared__ float s_surv[256];
    __shared__ uint8_t s_admit[256];
    const int tid = threadIdx.x;
    const int total_slots = num_reqs * num_steps;

    float my_val = -INFINITY;
    if (tid < total_slots) {
        const int r = tid / num_steps;
        const int s = tid - r * num_steps;
        const int cap = packed_meta[r];
        if (s < cap && draft_budget > 0) {
            const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
            if (st >= 0) {
                float prod = 1.0f;
                const float* row = conf_probs + st * int64_t(num_steps);
                for (int k = 0; k <= s; ++k) {
                    prod *= row[k];
                }
                my_val = isnan(prod) ? INFINITY : prod;
            }
        }
    }
    s_surv[tid] = my_val;
    __syncthreads();

    if (tid < total_slots) {
        if (draft_budget > 0 && my_val > -INFINITY) {
            int rank = 0;
            for (int j = 0; j < total_slots; ++j) {
                const float vj = s_surv[j];
                if (vj > my_val || (vj == my_val && j < tid)) {
                    ++rank;
                }
            }
            s_admit[tid] = (rank < draft_budget) ? 1u : 0u;
        } else {
            s_admit[tid] = 0u;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t cu_log = 0;
        int32_t q_loc = 0;
        out_cu_num_logits[0] = 0;
        out_query_start_loc[0] = 0;
        for (int r = 0; r < num_reqs; ++r) {
            int adm = 0;
            const int base = r * num_steps;
            for (int s = 0; s < num_steps; ++s) {
                adm += static_cast<int>(s_admit[base + s]);
            }
            const int non_draft = packed_meta[num_reqs + r];
            out_capacities[r] = adm;
            cu_log += adm + num_bonus_tokens;
            q_loc += adm + non_draft;
            out_cu_num_logits[r + 1] = cu_log;
            out_query_start_loc[r + 1] = q_loc;
        }
    }
    __syncthreads();

    const int32_t tail_val = num_tokens_total;
    for (int i = num_reqs + 1 + tid; i <= max_num_reqs; i += 256) {
        out_query_start_loc[i] = tail_val;
    }
}

// ===========================================================================
// (C.1) [R-2](a) TP-Local Gumbel Argmax + optional raw logits cache copy
// ===========================================================================
__device__ __forceinline__ float score_gumbel_elem(
    float x,
    int local_col,
    bool use_gumbel,
    float temp,
    int apply_temperature,
    uint64_t gumbel_seed_u64,
    int vocab_start) {
    const float sx = sanitize_logit(x);
    if (!use_gumbel) return sx;
    if (sx == -INFINITY) return -INFINITY;
    const float v = apply_temperature ? (sx / temp) : sx;
    return v + gumbel_noise_f32(gumbel_seed_u64, static_cast<uint32_t>(vocab_start + local_col));
}

template <int DTYPE>
__global__ __launch_bounds__(kThreads) void tp_local_gumbel_argmax_pack_kernel(
    const void* __restrict__ logits,
    float* __restrict__ pkt_out,
    void* __restrict__ logits_cache_opt,
    int64_t cache_stride0_elems,
    int64_t cache_stride1_elems,
    int cache_col,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const float* __restrict__ temp,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start,
    int is_drafting,
    int apply_temperature) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t st = load_idx(idx_mapping, row, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;
    const bool use_gumbel = (t > 0.0f);
    uint64_t gumbel_seed_u64 = 0ULL;
    if (use_gumbel) {
        const int64_t seed_i64 = seeds[st];
        const int64_t pos_i64 = pos[row];
        gumbel_seed_u64 = make_gumbel_seed(seed_i64, pos_i64, is_drafting);
    }

    float best_val = -INFINITY;
    int best_idx = INT_MAX;

    if (valid > 0) {
        const uint8_t* row_ptr = static_cast<const uint8_t*>(logits) + int64_t(row) * row_stride_bytes;
        uint8_t* cache_ptr = nullptr;
        if (logits_cache_opt != nullptr && st >= 0) {
            const int64_t elem_b = (DTYPE == 0) ? 4LL : 2LL;
            cache_ptr = static_cast<uint8_t*>(logits_cache_opt) +
                (st * cache_stride0_elems + int64_t(cache_col) * cache_stride1_elems) * elem_b;
        }

        if constexpr (DTYPE == 0) {
            const float* p = reinterpret_cast<const float*>(row_ptr);
            float* cp = reinterpret_cast<float*>(cache_ptr);
            const bool p_aligned = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
            const bool cp_aligned = (cp != nullptr) && ((reinterpret_cast<uintptr_t>(cp) & 15) == 0);
            const int vec_n = p_aligned ? (valid >> 2) : 0;
            if (vec_n > 0) {
                const float4* pv = reinterpret_cast<const float4*>(p);
                float4* cpv = cp_aligned ? reinterpret_cast<float4*>(cp) : nullptr;
                for (int v = tid; v < vec_n; v += kThreads) {
                    float4 x = pv[v];
                    int base = v << 2;
                    if (cpv != nullptr) {
                        cpv[v] = x;
                    } else if (cp != nullptr) {
                        cp[base] = x.x;
                        cp[base + 1] = x.y;
                        cp[base + 2] = x.z;
                        cp[base + 3] = x.w;
                    }
                    if (!use_gumbel) {
                        update_best(best_val, best_idx, sanitize_logit(x.x), base);
                        update_best(best_val, best_idx, sanitize_logit(x.y), base + 1);
                        update_best(best_val, best_idx, sanitize_logit(x.z), base + 2);
                        update_best(best_val, best_idx, sanitize_logit(x.w), base + 3);
                    } else {
                        #pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            float xv = (k == 0) ? x.x : ((k == 1) ? x.y : ((k == 2) ? x.z : x.w));
                            float sv = score_gumbel_elem(
                                xv, base + k, true, t, apply_temperature, gumbel_seed_u64, vocab_start);
                            update_best(best_val, best_idx, sv, base + k);
                        }
                    }
                }
            }
            for (int i = (vec_n << 2) + tid; i < valid; i += kThreads) {
                float xv = p[i];
                if (cp != nullptr) cp[i] = xv;
                float sv = score_gumbel_elem(
                    xv, i, use_gumbel, t, apply_temperature, gumbel_seed_u64, vocab_start);
                update_best(best_val, best_idx, sv, i);
            }
        } else if constexpr (DTYPE == 1) {
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(row_ptr);
            __nv_bfloat16* cp = reinterpret_cast<__nv_bfloat16*>(cache_ptr);
            const bool p_aligned = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
            const bool cp_aligned = (cp != nullptr) && ((reinterpret_cast<uintptr_t>(cp) & 15) == 0);
            const int vec_n = p_aligned ? (valid >> 3) : 0;
            if (vec_n > 0) {
                const uint4* pv = reinterpret_cast<const uint4*>(p);
                uint4* cpv = cp_aligned ? reinterpret_cast<uint4*>(cp) : nullptr;
                for (int v = tid; v < vec_n; v += kThreads) {
                    uint4 raw = pv[v];
                    int base = v << 3;
                    if (cpv != nullptr) {
                        cpv[v] = raw;
                    } else if (cp != nullptr) {
                        cp[base + 0] = __ushort_as_bfloat16(raw.x & 0xFFFFu);
                        cp[base + 1] = __ushort_as_bfloat16(raw.x >> 16);
                        cp[base + 2] = __ushort_as_bfloat16(raw.y & 0xFFFFu);
                        cp[base + 3] = __ushort_as_bfloat16(raw.y >> 16);
                        cp[base + 4] = __ushort_as_bfloat16(raw.z & 0xFFFFu);
                        cp[base + 5] = __ushort_as_bfloat16(raw.z >> 16);
                        cp[base + 6] = __ushort_as_bfloat16(raw.w & 0xFFFFu);
                        cp[base + 7] = __ushort_as_bfloat16(raw.w >> 16);
                    }
                    if (!use_gumbel) {
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu))), base);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x >> 16))), base + 1);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu))), base + 2);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y >> 16))), base + 3);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z & 0xFFFFu))), base + 4);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z >> 16))), base + 5);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w & 0xFFFFu))), base + 6);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w >> 16))), base + 7);
                    } else {
                        #pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                            float x0 = __bfloat162float(__ushort_as_bfloat16(w & 0xFFFFu));
                            float x1 = __bfloat162float(__ushort_as_bfloat16(w >> 16));
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x0, base + 2 * k, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k);
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x1, base + 2 * k + 1, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k + 1);
                        }
                    }
                }
            }
            for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
                __nv_bfloat16 b = p[i];
                if (cp != nullptr) cp[i] = b;
                float sv = score_gumbel_elem(
                    __bfloat162float(b), i, use_gumbel, t, apply_temperature, gumbel_seed_u64, vocab_start);
                update_best(best_val, best_idx, sv, i);
            }
        } else {
            const __half* p = reinterpret_cast<const __half*>(row_ptr);
            __half* cp = reinterpret_cast<__half*>(cache_ptr);
            const bool p_aligned = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
            const bool cp_aligned = (cp != nullptr) && ((reinterpret_cast<uintptr_t>(cp) & 15) == 0);
            const int vec_n = p_aligned ? (valid >> 3) : 0;
            if (vec_n > 0) {
                const uint4* pv = reinterpret_cast<const uint4*>(p);
                uint4* cpv = cp_aligned ? reinterpret_cast<uint4*>(cp) : nullptr;
                for (int v = tid; v < vec_n; v += kThreads) {
                    uint4 raw = pv[v];
                    int base = v << 3;
                    if (cpv != nullptr) {
                        cpv[v] = raw;
                    } else if (cp != nullptr) {
                        cp[base + 0] = __ushort_as_half(raw.x & 0xFFFFu);
                        cp[base + 1] = __ushort_as_half(raw.x >> 16);
                        cp[base + 2] = __ushort_as_half(raw.y & 0xFFFFu);
                        cp[base + 3] = __ushort_as_half(raw.y >> 16);
                        cp[base + 4] = __ushort_as_half(raw.z & 0xFFFFu);
                        cp[base + 5] = __ushort_as_half(raw.z >> 16);
                        cp[base + 6] = __ushort_as_half(raw.w & 0xFFFFu);
                        cp[base + 7] = __ushort_as_half(raw.w >> 16);
                    }
                    if (!use_gumbel) {
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x & 0xFFFFu))), base);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x >> 16))), base + 1);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y & 0xFFFFu))), base + 2);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y >> 16))), base + 3);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z & 0xFFFFu))), base + 4);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z >> 16))), base + 5);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w & 0xFFFFu))), base + 6);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w >> 16))), base + 7);
                    } else {
                        #pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                            float x0 = __half2float(__ushort_as_half(w & 0xFFFFu));
                            float x1 = __half2float(__ushort_as_half(w >> 16));
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x0, base + 2 * k, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k);
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x1, base + 2 * k + 1, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k + 1);
                        }
                    }
                }
            }
            for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
                __half h = p[i];
                if (cp != nullptr) cp[i] = h;
                float sv = score_gumbel_elem(
                    __half2float(h), i, use_gumbel, t, apply_temperature, gumbel_seed_u64, vocab_start);
                update_best(best_val, best_idx, sv, i);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
        int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
        update_best(best_val, best_idx, ov, oi);
    }

    __shared__ float smem_val[kWarps];
    __shared__ int smem_idx[kWarps];
    if (lane == 0) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kWarps) ? smem_val[lane] : -INFINITY;
        int wi = (lane < kWarps) ? smem_idx[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
            int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            update_best(wv, wi, ov, oi);
        }
        if (lane == 0) {
            int local_id = (wi == INT_MAX) ? 0 : wi;
            int global_id = vocab_start + local_id;
            reinterpret_cast<float4*>(pkt_out)[row] = make_float4(
                wv, __int_as_float(global_id), 0.0f, 0.0f);
        }
    }
}

// ===========================================================================
// (C.2) [R-2](a) TP-Sharded Leviathan Rejection Verify Pack (16B/row)
// ===========================================================================
template <int T_DTYPE>
__global__ __launch_bounds__(kThreads) void tp_prob_verify_pack_kernel(
    const void* __restrict__ target_logits,
    int64_t t_row_stride_bytes,
    const void* __restrict__ draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const float* __restrict__ temp,
    const uint8_t* __restrict__ suffix_override_u8_opt,
    float* __restrict__ pkt_out,
    int num_reqs,
    int valid,
    int vocab_start) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (num_reqs <= 0 || m >= cu_num_logits[num_reqs]) {
        if (tid == 0) {
            reinterpret_cast<float4*>(pkt_out)[m] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        }
        return;
    }

    // Binary search largest r in [0, num_reqs) such that cu_num_logits[r] <= m.
    int lo = 0;
    int hi = num_reqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_num_logits[mid] <= m) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int r = lo;
    const int start_r = cu_num_logits[r];
    const int end_r = cu_num_logits[r + 1];
    const int num_draft = end_r - start_r - 1;
    const int step_i = m - start_r;

    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;
    const uint8_t* target_row = static_cast<const uint8_t*>(target_logits) + int64_t(m) * t_row_stride_bytes;

    if (!(t > 0.0f)) {
        float best_val = -INFINITY;
        int best_idx = INT_MAX;
        if (valid > 0) {
            scan_row<T_DTYPE>(target_row, valid, tid, best_val, best_idx);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
            update_best(best_val, best_idx, ov, oi);
        }
        __shared__ float smem_val[kWarps];
        __shared__ int smem_idx[kWarps];
        if (lane == 0) {
            smem_val[warp] = best_val;
            smem_idx[warp] = best_idx;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < kWarps) ? smem_val[lane] : -INFINITY;
            int wi = (lane < kWarps) ? smem_idx[lane] : INT_MAX;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
                int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                update_best(wv, wi, ov, oi);
            }
            if (lane == 0) {
                int local_id = (wi == INT_MAX) ? 0 : wi;
                reinterpret_cast<float4*>(pkt_out)[m] = make_float4(
                    wv, __int_as_float(vocab_start + local_id), 0.0f, 0.0f);
            }
        }
        return;
    }

    const bool has_draft = (step_i < num_draft);
    const int64_t d_tok = (has_draft && draft_sampled != nullptr)
        ? load_draft_tok(draft_sampled, m + 1, draft_is_i32)
        : -1LL;
    const bool is_suffix = (suffix_override_u8_opt != nullptr && st >= 0 && suffix_override_u8_opt[st] != 0u);
    const bool use_q = has_draft && (d_tok >= 0) && !is_suffix && (draft_logits != nullptr) && (st >= 0);

    float mx_p = -INFINITY;
    float se_p = 0.0f;
    if (valid > 0) {
        scan_lse_row<T_DTYPE>(target_row, valid, tid, t, mx_p, se_p);
    }
    const float local_lse_p = cta_reduce_lse(mx_p, se_p, tid);

    float local_lse_q = -INFINITY;
    const uint8_t* draft_row = nullptr;
    if (use_q) {
        draft_row = static_cast<const uint8_t*>(draft_logits) +
            st * d_stride0_bytes + int64_t(step_i) * d_stride1_bytes;
        float mx_q = -INFINITY;
        float se_q = 0.0f;
        if (valid > 0) {
            if (d_dtype_code == 0) {
                scan_lse_row<0>(draft_row, valid, tid, t, mx_q, se_q);
            } else if (d_dtype_code == 1) {
                scan_lse_row<1>(draft_row, valid, tid, t, mx_q, se_q);
            } else {
                scan_lse_row<2>(draft_row, valid, tid, t, mx_q, se_q);
            }
        }
        local_lse_q = cta_reduce_lse(mx_q, se_q, tid);
    }

    if (tid == 0) {
        float zp_at_d = -INFINITY;
        float zq_at_d = -INFINITY;
        if (has_draft && d_tok >= int64_t(vocab_start) && d_tok < int64_t(vocab_start + valid)) {
            const int c = static_cast<int>(d_tok - int64_t(vocab_start));
            const float zp_raw = sanitize_logit(load_elem_dyn(target_row, c, T_DTYPE));
            zp_at_d = (zp_raw == -INFINITY) ? -INFINITY : (zp_raw / t);
            if (is_suffix || !use_q) {
                zq_at_d = 0.0f;
            } else {
                const float zq_raw = sanitize_logit(load_elem_dyn(draft_row, c, d_dtype_code));
                zq_at_d = (zq_raw == -INFINITY) ? -INFINITY : (zq_raw / t);
            }
        }
        reinterpret_cast<float4*>(pkt_out)[m] = make_float4(local_lse_p, local_lse_q, zp_at_d, zq_at_d);
    }
}

// ===========================================================================
// (C.3) [R-2](a) TP-Sharded Leviathan Rejection Decision (post-AG)
// ===========================================================================
__device__ __forceinline__ float reduce_ag_lse(
    const float* __restrict__ gathered_pkt, int row, int tp, int col) {
    const float* base = gathered_pkt + int64_t(row) * tp * 4;
    float mx = -INFINITY;
    for (int rk = 0; rk < tp; ++rk) {
        float v = base[rk * 4 + col];
        if (v > mx) mx = v;
    }
    if (mx == -INFINITY) return -INFINITY;
    if (isinf(mx)) return mx;
    float sum_e = 0.0f;
    for (int rk = 0; rk < tp; ++rk) {
        float v = base[rk * 4 + col];
        if (v > -INFINITY) {
            sum_e += expf(v - mx);
        }
    }
    return mx + logf(sum_e);
}

__device__ __forceinline__ float reduce_ag_owner_val(
    const float* __restrict__ gathered_pkt, int row, int tp, int col) {
    const float* base = gathered_pkt + int64_t(row) * tp * 4;
    float mx = -INFINITY;
    for (int rk = 0; rk < tp; ++rk) {
        float v = base[rk * 4 + col];
        if (v > mx) mx = v;
    }
    return mx;
}

__global__ __launch_bounds__(128) void tp_prob_verify_decide_kernel(
    const float* __restrict__ gathered_pkt,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const float* __restrict__ temp,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    const uint8_t* __restrict__ suffix_override_u8_opt,
    int64_t* __restrict__ sampled_out,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ rejected_step_out,
    float* __restrict__ target_lse_out,
    float* __restrict__ draft_lse_out,
    int num_reqs,
    int tp,
    int width) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= num_reqs) return;

    int64_t* out_row = sampled_out + int64_t(r) * width;
    for (int k = 0; k < width; ++k) {
        out_row[k] = -1LL;
    }

    const int start_r = cu_num_logits[r];
    const int end_r = cu_num_logits[r + 1];
    if (end_r <= start_r) {
        num_sampled_out[r] = 0;
        rejected_step_out[r] = -1;
        target_lse_out[r] = 0.0f;
        draft_lse_out[r] = 0.0f;
        return;
    }

    const int num_draft = end_r - start_r - 1;
    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;

    if (!(t > 0.0f)) {
        int accepted = 0;
        bool verifying = true;
        const int limit = (num_draft < width) ? num_draft : width;
        for (int i = 0; i < limit; ++i) {
            const int64_t t_tok = reduce_ag_row_greedy(gathered_pkt, start_r + i, tp);
            const int64_t d_tok = (draft_sampled != nullptr)
                ? load_draft_tok(draft_sampled, start_r + i + 1, draft_is_i32)
                : -1LL;
            out_row[i] = t_tok;
            if (d_tok >= 0 && t_tok == d_tok) {
                ++accepted;
            } else {
                verifying = false;
                break;
            }
        }
        if (verifying && num_draft >= 0 && num_draft < width) {
            out_row[num_draft] = reduce_ag_row_greedy(gathered_pkt, start_r + num_draft, tp);
        }
        num_sampled_out[r] = accepted + 1;
        rejected_step_out[r] = -1;
        target_lse_out[r] = 0.0f;
        draft_lse_out[r] = 0.0f;
        return;
    }

    const bool is_suffix = (suffix_override_u8_opt != nullptr && st >= 0 && suffix_override_u8_opt[st] != 0u);
    const int64_t seed = (st >= 0) ? seeds[st] : 0LL;

    int accepted = 0;
    float rej_tlse = 0.0f;
    float rej_dlse = 0.0f;

    for (int i = 0; i < num_draft; ++i) {
        const int m = start_r + i;
        const int64_t d_tok = (draft_sampled != nullptr)
            ? load_draft_tok(draft_sampled, m + 1, draft_is_i32)
            : -1LL;
        const float tlse = reduce_ag_lse(gathered_pkt, m, tp, 0);
        if (d_tok < 0) {
            rej_tlse = tlse;
            rej_dlse = 0.0f;
            break;
        }
        const float raw_dlse = is_suffix ? -INFINITY : reduce_ag_lse(gathered_pkt, m, tp, 1);
        const bool one_hot_q = is_suffix || (raw_dlse == -INFINITY);
        const float dlse = one_hot_q ? 0.0f : raw_dlse;
        const float zp = reduce_ag_owner_val(gathered_pkt, m, tp, 2);
        const float zq = one_hot_q ? 0.0f : reduce_ag_owner_val(gathered_pkt, m, tp, 3);
        const float log_p = (zp == -INFINITY || tlse == -INFINITY) ? -INFINITY : (zp - tlse);
        const float log_q = one_hot_q ? 0.0f : ((zq == -INFINITY) ? -INFINITY : (zq - dlse));
        const float u = philox_u32_to_uniform_f32(
            philox4x32_10_first(static_cast<uint64_t>(seed), static_cast<uint64_t>(pos[m])));
        if (log_p > logf(u) + log_q) {
            if (i < width) out_row[i] = d_tok;
            ++accepted;
        } else {
            rej_tlse = tlse;
            rej_dlse = one_hot_q ? -INFINITY : dlse;
            break;
        }
    }

    if (accepted == num_draft) {
        rej_tlse = reduce_ag_lse(gathered_pkt, start_r + num_draft, tp, 0);
        rej_dlse = -INFINITY;
    }

    rejected_step_out[r] = accepted;
    target_lse_out[r] = rej_tlse;
    draft_lse_out[r] = rej_dlse;
    num_sampled_out[r] = accepted + 1;
}

// ===========================================================================
// (C.4) [R-2](a) TP-Sharded Residual/Bonus Resample Pack (1 CTA per request)
// ===========================================================================
__global__ __launch_bounds__(kThreads) void tp_prob_resample_pack_kernel(
    const void* __restrict__ target_logits,
    int64_t t_row_stride_bytes,
    int t_dtype_code,
    const void* __restrict__ draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const int32_t* __restrict__ rejected_step,
    const float* __restrict__ target_lse,
    const float* __restrict__ draft_lse,
    const float* __restrict__ temp,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    const uint8_t* __restrict__ suffix_override_u8_opt,
    float* __restrict__ pkt_out,
    int valid,
    int vocab_start) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int tau = rejected_step[r];
    if (tau < 0) {
        if (tid == 0) {
            reinterpret_cast<float4*>(pkt_out)[r] = make_float4(
                -INFINITY, __int_as_float(vocab_start),
                -INFINITY, __int_as_float(vocab_start));
        }
        return;
    }

    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;
    if (st < 0 || !(t > 0.0f)) {
        if (tid == 0) {
            reinterpret_cast<float4*>(pkt_out)[r] = make_float4(
                -INFINITY, __int_as_float(vocab_start),
                -INFINITY, __int_as_float(vocab_start));
        }
        return;
    }

    const int start_r = cu_num_logits[r];
    const int end_r = cu_num_logits[r + 1];
    const int num_draft = end_r - start_r - 1;
    const int m_star = start_r + tau;
    const int64_t seed = seeds[st];
    const int64_t p_pos = pos[m_star];
    const bool is_bonus = (tau >= num_draft);
    const int64_t d_tok = (!is_bonus && draft_sampled != nullptr)
        ? load_draft_tok(draft_sampled, m_star + 1, draft_is_i32)
        : -1LL;
    const bool is_suffix = (suffix_override_u8_opt != nullptr && suffix_override_u8_opt[st] != 0u);
    const uint64_t gumbel_seed_u64 = make_gumbel_seed(seed, p_pos, /*is_drafting=*/0);

    const float tlse = target_lse[r];
    const float dlse = draft_lse[r];
    const uint8_t* target_row = static_cast<const uint8_t*>(target_logits) + int64_t(m_star) * t_row_stride_bytes;
    const uint8_t* draft_row = (!is_bonus && d_tok >= 0 && !is_suffix && draft_logits != nullptr && dlse > -INFINITY)
        ? (static_cast<const uint8_t*>(draft_logits) + st * d_stride0_bytes + int64_t(tau) * d_stride1_bytes)
        : nullptr;

    float best_res_val = -INFINITY;
    int best_res_idx = INT_MAX;
    float best_tgt_val = -INFINITY;
    int best_tgt_idx = INT_MAX;

    for (int c = tid; c < valid; c += kThreads) {
        const float zp_raw = sanitize_logit(load_elem_dyn(target_row, c, t_dtype_code));
        const float zpt = (zp_raw == -INFINITY) ? -INFINITY : (zp_raw / t);
        if (zpt > -INFINITY) {
            const float g = gumbel_noise_f32(gumbel_seed_u64, static_cast<uint32_t>(vocab_start + c));
            update_best(best_tgt_val, best_tgt_idx, zpt + g, c);
            float s_v;
            if (is_bonus || d_tok < 0) {
                s_v = zpt;
            } else if (draft_row == nullptr) {
                s_v = (int64_t(vocab_start + c) == d_tok) ? -INFINITY : zpt;
            } else {
                const float log_p = zpt - tlse;
                const float zq_raw = sanitize_logit(load_elem_dyn(draft_row, c, d_dtype_code));
                if (zq_raw == -INFINITY) {
                    s_v = log_p;
                } else {
                    const float log_q = (zq_raw / t) - dlse;
                    const float ratio = expf(log_q - log_p);
                    s_v = (ratio < 1.0f) ? (log_p + log1pf(-ratio)) : -INFINITY;
                }
            }
            if (s_v > -INFINITY) {
                update_best(best_res_val, best_res_idx, s_v + g, c);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov_r = __shfl_xor_sync(0xffffffffu, best_res_val, offset);
        int oi_r = __shfl_xor_sync(0xffffffffu, best_res_idx, offset);
        update_best(best_res_val, best_res_idx, ov_r, oi_r);
        float ov_t = __shfl_xor_sync(0xffffffffu, best_tgt_val, offset);
        int oi_t = __shfl_xor_sync(0xffffffffu, best_tgt_idx, offset);
        update_best(best_tgt_val, best_tgt_idx, ov_t, oi_t);
    }

    __shared__ float smem_res_val[kWarps];
    __shared__ int smem_res_idx[kWarps];
    __shared__ float smem_tgt_val[kWarps];
    __shared__ int smem_tgt_idx[kWarps];
    if (lane == 0) {
        smem_res_val[warp] = best_res_val;
        smem_res_idx[warp] = best_res_idx;
        smem_tgt_val[warp] = best_tgt_val;
        smem_tgt_idx[warp] = best_tgt_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv_r = (lane < kWarps) ? smem_res_val[lane] : -INFINITY;
        int wi_r = (lane < kWarps) ? smem_res_idx[lane] : INT_MAX;
        float wv_t = (lane < kWarps) ? smem_tgt_val[lane] : -INFINITY;
        int wi_t = (lane < kWarps) ? smem_tgt_idx[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov_r = __shfl_xor_sync(0xffffffffu, wv_r, offset);
            int oi_r = __shfl_xor_sync(0xffffffffu, wi_r, offset);
            update_best(wv_r, wi_r, ov_r, oi_r);
            float ov_t = __shfl_xor_sync(0xffffffffu, wv_t, offset);
            int oi_t = __shfl_xor_sync(0xffffffffu, wi_t, offset);
            update_best(wv_t, wi_t, ov_t, oi_t);
        }
        if (lane == 0) {
            int id_res = (wi_r == INT_MAX) ? 0 : wi_r;
            int id_tgt = (wi_t == INT_MAX) ? 0 : wi_t;
            reinterpret_cast<float4*>(pkt_out)[r] = make_float4(
                wv_r, __int_as_float(vocab_start + id_res),
                wv_t, __int_as_float(vocab_start + id_tgt));
        }
    }
}

// ===========================================================================
// (C.5) [R-2](a) Post-AG Resample Insert
// ===========================================================================
__global__ __launch_bounds__(128) void tp_prob_resample_insert_kernel(
    const float* __restrict__ gathered_pkt,
    const int32_t* __restrict__ rejected_step,
    int64_t* __restrict__ sampled_out,
    int num_reqs,
    int tp,
    int width) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= num_reqs) return;
    const int tau = rejected_step[r];
    if (tau >= 0 && tau < width) {
        const float* base = gathered_pkt + int64_t(r) * tp * 4;
        float best_v_res = base[0];
        int best_id_res = __float_as_int(base[1]);
        for (int rk = 1; rk < tp; ++rk) {
            float v = base[rk * 4];
            if (v > best_v_res) {
                best_v_res = v;
                best_id_res = __float_as_int(base[rk * 4 + 1]);
            }
        }
        if (best_v_res > -INFINITY) {
            sampled_out[int64_t(r) * width + tau] = int64_t(best_id_res);
        } else {
            float best_v_tgt = base[2];
            int best_id_tgt = __float_as_int(base[3]);
            for (int rk = 1; rk < tp; ++rk) {
                float v = base[rk * 4 + 2];
                if (v > best_v_tgt) {
                    best_v_tgt = v;
                    best_id_tgt = __float_as_int(base[rk * 4 + 3]);
                }
            }
            sampled_out[int64_t(r) * width + tau] = int64_t(best_id_tgt);
        }
    }
}

// ===========================================================================
// (D) [R-3] GPU/UVA Suffix / PLD Override Kernel (1 CTA per request)
// ===========================================================================
__global__ __launch_bounds__(kThreads) void pld_suffix_override_kernel(
    const int32_t* __restrict__ all_token_ids,
    int64_t all_tok_stride,
    const int32_t* __restrict__ total_len,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    int64_t* __restrict__ draft_tokens,
    float* __restrict__ conf_probs,
    uint8_t* __restrict__ override_flags_u8_opt,
    int max_scan_window,
    float min_conf_for_4gram) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    if (st < 0) return;

    const int L = total_len[st];
    if (L < 10 || int64_t(L) > all_tok_stride) {
        if (tid == 0 && override_flags_u8_opt != nullptr) {
            override_flags_u8_opt[st] = 0u;
        }
        return;
    }

    const int32_t* seq = all_token_ids + st * all_tok_stride;
    const int32_t p0 = seq[L - 4];
    const int32_t p1 = seq[L - 3];
    const int32_t p2 = seq[L - 2];
    const int32_t p3 = seq[L - 1];

    const int search_end = L - 6;
    const int win = (max_scan_window > 0) ? max_scan_window : 4096;
    const int search_beg = (L - win > 3) ? (L - win) : 3;

    uint32_t best_score = 0u;
    for (int pos = search_end - tid; pos >= search_beg; pos -= kThreads) {
        if (seq[pos] == p3 && seq[pos - 1] == p2 && seq[pos - 2] == p1 && seq[pos - 3] == p0) {
            int mlen = 4;
            while (mlen < 8 && (pos - mlen) >= 0 && (L - 1 - mlen) >= 0 &&
                   seq[pos - mlen] == seq[L - 1 - mlen]) {
                ++mlen;
            }
            const uint32_t sc = (static_cast<uint32_t>(mlen) << 24) | (static_cast<uint32_t>(pos) & 0x00FFFFFFu);
            if (sc > best_score) best_score = sc;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t ov = __shfl_xor_sync(0xffffffffu, best_score, offset);
        if (ov > best_score) best_score = ov;
    }

    __shared__ uint32_t smem_sc[kWarps];
    if (lane == 0) smem_sc[warp] = best_score;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < kWarps) ? smem_sc[lane] : 0u;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            uint32_t ov = __shfl_xor_sync(0xffffffffu, ws, offset);
            if (ov > ws) ws = ov;
        }
        if (lane == 0) {
            const int best_mlen = static_cast<int>(ws >> 24);
            const int best_pos = static_cast<int>(ws & 0x00FFFFFFu);
            const bool do_override = (best_mlen >= 6) ||
                (best_mlen >= 4 && conf_probs[int64_t(r) * 5] < min_conf_for_4gram);
            if (do_override && (best_pos + 5 < L)) {
                int64_t* dt_row = draft_tokens + int64_t(r) * 5;
                float* cp_row = conf_probs + int64_t(r) * 5;
                const float c = (best_mlen >= 6) ? 0.92f : 0.84f;
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    dt_row[k] = static_cast<int64_t>(seq[best_pos + 1 + k]);
                    cp_row[k] = c;
                }
                if (override_flags_u8_opt != nullptr) {
                    override_flags_u8_opt[st] = 1u;
                }
            } else {
                if (override_flags_u8_opt != nullptr) {
                    override_flags_u8_opt[st] = 0u;
                }
            }
        }
    }
}

}  // namespace

extern "C" int sm80_tp_local_argmax_pack(
    const void* logits,
    void* pkt_out,
    int M,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start,
    int dtype_code,
    void* stream_ptr) {
    if (M < 0 || valid < 0 || row_stride_bytes < 0) return -1;
    if (M == 0) return 0;
    if (!pkt_out || (valid > 0 && !logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_code == 0) {
        tp_local_argmax_pack_kernel<0><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), valid, row_stride_bytes, vocab_start);
    } else if (dtype_code == 1) {
        tp_local_argmax_pack_kernel<1><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), valid, row_stride_bytes, vocab_start);
    } else if (dtype_code == 2) {
        tp_local_argmax_pack_kernel<2><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), valid, row_stride_bytes, vocab_start);
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_ag_reduce_argmax(
    const void* gathered,
    void* out_ids,
    int M,
    int tp,
    void* stream_ptr) {
    if (M < 0 || tp <= 0) return -1;
    if (M == 0) return 0;
    if (!gathered || !out_ids) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (M + 127) / 128;
    tp_ag_reduce_argmax_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered), static_cast<int64_t*>(out_ids), M, tp);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_ag_reduce_and_greedy_verify(
    const void* gathered,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    void* sampled_out,
    void* num_sampled_out,
    int num_reqs,
    int tp,
    int width,
    void* stream_ptr) {
    if (num_reqs < 0 || tp <= 0 || width < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!gathered || !draft_sampled || !cu_num_logits || !sampled_out || !num_sampled_out) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (num_reqs + 127) / 128;
    tp_ag_reduce_and_greedy_verify_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered),
        draft_sampled,
        draft_is_i32,
        static_cast<const int32_t*>(cu_num_logits),
        static_cast<int64_t*>(sampled_out),
        static_cast<int32_t*>(num_sampled_out),
        num_reqs,
        tp,
        width);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_adaptive_budget_and_offsets(
    const void* conf_probs,
    const void* idx_mapping,
    int idx_is_i64,
    const void* packed_meta,
    void* out_capacities,
    void* out_cu_num_logits,
    void* out_query_start_loc,
    int num_reqs,
    int max_num_reqs,
    int num_steps,
    int draft_budget,
    int num_bonus_tokens,
    int num_tokens_total,
    void* stream_ptr) {
    if (num_reqs < 0 || num_steps <= 0 || num_reqs * num_steps > 256 || max_num_reqs < num_reqs) return -1;
    if (!out_cu_num_logits || !out_query_start_loc) return -1;
    if (num_reqs > 0 && (!conf_probs || !idx_mapping || !packed_meta || !out_capacities)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    adaptive_budget_and_offsets_kernel<<<1, 256, 0, stream>>>(
        static_cast<const float*>(conf_probs),
        idx_mapping,
        idx_is_i64,
        static_cast<const int32_t*>(packed_meta),
        static_cast<int32_t*>(out_capacities),
        static_cast<int32_t*>(out_cu_num_logits),
        static_cast<int32_t*>(out_query_start_loc),
        num_reqs,
        max_num_reqs,
        num_steps,
        draft_budget,
        num_bonus_tokens,
        num_tokens_total);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_local_gumbel_argmax_pack(
    const void* logits,
    void* pkt_out,
    void* logits_cache_opt,
    int64_t cache_stride0_elems,
    int64_t cache_stride1_elems,
    int cache_col,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* seeds,
    const void* pos,
    int M,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start,
    int dtype_code,
    int is_drafting,
    int apply_temperature,
    void* stream_ptr) {
    if (M < 0 || valid < 0 || row_stride_bytes < 0) return -1;
    if (M == 0) return 0;
    if (!pkt_out || (valid > 0 && !logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    if (!idx_mapping || !temp || !seeds || !pos) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_code == 0) {
        tp_local_gumbel_argmax_pack_kernel<0><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), logits_cache_opt,
            cache_stride0_elems, cache_stride1_elems, cache_col,
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp), static_cast<const int64_t*>(seeds),
            static_cast<const int64_t*>(pos),
            valid, row_stride_bytes, vocab_start, is_drafting, apply_temperature);
    } else if (dtype_code == 1) {
        tp_local_gumbel_argmax_pack_kernel<1><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), logits_cache_opt,
            cache_stride0_elems, cache_stride1_elems, cache_col,
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp), static_cast<const int64_t*>(seeds),
            static_cast<const int64_t*>(pos),
            valid, row_stride_bytes, vocab_start, is_drafting, apply_temperature);
    } else if (dtype_code == 2) {
        tp_local_gumbel_argmax_pack_kernel<2><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), logits_cache_opt,
            cache_stride0_elems, cache_stride1_elems, cache_col,
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp), static_cast<const int64_t*>(seeds),
            static_cast<const int64_t*>(pos),
            valid, row_stride_bytes, vocab_start, is_drafting, apply_temperature);
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_verify_pack(
    const void* target_logits,
    int64_t t_row_stride_bytes,
    int t_dtype_code,
    const void* draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* suffix_override_u8_opt,
    void* pkt_out,
    int M,
    int num_reqs,
    int valid,
    int vocab_start,
    void* stream_ptr) {
    if (M < 0 || num_reqs < 0 || valid < 0 || t_row_stride_bytes < 0) return -1;
    if (M == 0) return 0;
    if (!pkt_out || (valid > 0 && !target_logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    if (!cu_num_logits || !idx_mapping || !temp) return -1;
    if (draft_logits != nullptr && (d_dtype_code < 0 || d_dtype_code > 2)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (t_dtype_code == 0) {
        tp_prob_verify_pack_kernel<0><<<M, kThreads, 0, stream>>>(
            target_logits, t_row_stride_bytes,
            draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
            draft_sampled, draft_is_i32,
            static_cast<const int32_t*>(cu_num_logits),
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp),
            static_cast<const uint8_t*>(suffix_override_u8_opt),
            static_cast<float*>(pkt_out),
            num_reqs, valid, vocab_start);
    } else if (t_dtype_code == 1) {
        tp_prob_verify_pack_kernel<1><<<M, kThreads, 0, stream>>>(
            target_logits, t_row_stride_bytes,
            draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
            draft_sampled, draft_is_i32,
            static_cast<const int32_t*>(cu_num_logits),
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp),
            static_cast<const uint8_t*>(suffix_override_u8_opt),
            static_cast<float*>(pkt_out),
            num_reqs, valid, vocab_start);
    } else if (t_dtype_code == 2) {
        tp_prob_verify_pack_kernel<2><<<M, kThreads, 0, stream>>>(
            target_logits, t_row_stride_bytes,
            draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
            draft_sampled, draft_is_i32,
            static_cast<const int32_t*>(cu_num_logits),
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp),
            static_cast<const uint8_t*>(suffix_override_u8_opt),
            static_cast<float*>(pkt_out),
            num_reqs, valid, vocab_start);
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_verify_decide(
    const void* gathered_pkt,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* seeds,
    const void* pos,
    const void* suffix_override_u8_opt,
    void* sampled_out,
    void* num_sampled_out,
    void* rejected_step_out,
    void* target_lse_out,
    void* draft_lse_out,
    int num_reqs,
    int tp,
    int width,
    void* stream_ptr) {
    if (num_reqs < 0 || tp <= 0 || width < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!gathered_pkt || !cu_num_logits || !idx_mapping || !temp || !seeds || !pos ||
        !sampled_out || !num_sampled_out || !rejected_step_out || !target_lse_out || !draft_lse_out) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (num_reqs + 127) / 128;
    tp_prob_verify_decide_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered_pkt),
        draft_sampled, draft_is_i32,
        static_cast<const int32_t*>(cu_num_logits),
        idx_mapping, idx_is_i64,
        static_cast<const float*>(temp),
        static_cast<const int64_t*>(seeds),
        static_cast<const int64_t*>(pos),
        static_cast<const uint8_t*>(suffix_override_u8_opt),
        static_cast<int64_t*>(sampled_out),
        static_cast<int32_t*>(num_sampled_out),
        static_cast<int32_t*>(rejected_step_out),
        static_cast<float*>(target_lse_out),
        static_cast<float*>(draft_lse_out),
        num_reqs, tp, width);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_resample_pack(
    const void* target_logits,
    int64_t t_row_stride_bytes,
    int t_dtype_code,
    const void* draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* rejected_step,
    const void* target_lse,
    const void* draft_lse,
    const void* temp,
    const void* seeds,
    const void* pos,
    const void* suffix_override_u8_opt,
    void* pkt_out,
    int num_reqs,
    int valid,
    int vocab_start,
    void* stream_ptr) {
    if (num_reqs < 0 || valid < 0 || t_row_stride_bytes < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!pkt_out || (valid > 0 && !target_logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    if (!cu_num_logits || !idx_mapping || !rejected_step || !target_lse || !draft_lse ||
        !temp || !seeds || !pos) {
        return -1;
    }
    if (t_dtype_code < 0 || t_dtype_code > 2) return -1;
    if (draft_logits != nullptr && (d_dtype_code < 0 || d_dtype_code > 2)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    tp_prob_resample_pack_kernel<<<num_reqs, kThreads, 0, stream>>>(
        target_logits, t_row_stride_bytes, t_dtype_code,
        draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
        draft_sampled, draft_is_i32,
        static_cast<const int32_t*>(cu_num_logits),
        idx_mapping, idx_is_i64,
        static_cast<const int32_t*>(rejected_step),
        static_cast<const float*>(target_lse),
        static_cast<const float*>(draft_lse),
        static_cast<const float*>(temp),
        static_cast<const int64_t*>(seeds),
        static_cast<const int64_t*>(pos),
        static_cast<const uint8_t*>(suffix_override_u8_opt),
        static_cast<float*>(pkt_out),
        valid, vocab_start);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_resample_insert(
    const void* gathered_pkt,
    const void* rejected_step,
    void* sampled_out,
    int num_reqs,
    int tp,
    int width,
    void* stream_ptr) {
    if (num_reqs < 0 || tp <= 0 || width < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!gathered_pkt || !rejected_step || !sampled_out) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (num_reqs + 127) / 128;
    tp_prob_resample_insert_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered_pkt),
        static_cast<const int32_t*>(rejected_step),
        static_cast<int64_t*>(sampled_out),
        num_reqs, tp, width);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_pld_suffix_override(
    const void* all_token_ids,
    int64_t all_tok_stride,
    const void* total_len,
    const void* idx_mapping,
    int idx_is_i64,
    void* draft_tokens,
    void* conf_probs,
    void* override_flags_u8_opt,
    int num_reqs,
    int max_scan_window,
    float min_conf_for_4gram,
    void* stream_ptr) {
    if (num_reqs < 0 || all_tok_stride < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!all_token_ids || !total_len || !idx_mapping || !draft_tokens || !conf_probs) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    pld_suffix_override_kernel<<<num_reqs, kThreads, 0, stream>>>(
        static_cast<const int32_t*>(all_token_ids),
        all_tok_stride,
        static_cast<const int32_t*>(total_len),
        idx_mapping, idx_is_i64,
        static_cast<int64_t*>(draft_tokens),
        static_cast<float*>(conf_probs),
        static_cast<uint8_t*>(override_flags_u8_opt),
        max_scan_window,
        min_conf_for_4gram);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace hdlab_argmax_sm80
