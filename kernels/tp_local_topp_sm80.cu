// SPDX-License-Identifier: Apache-2.0
// Exact certified TP-local top_p / top_k sampling and speculative verification.
//
// Two-stage pipeline:
//   1) sm80_tp_local_topk64_lse: per rank / per row, reduce the local vocab
//      shard to an exact local log-sum-exp plus the exact local top-64 pairs
//      and a fail-closed cut_val certificate (every omitted column <= cut_val).
//      Packet: 132 float32 = 528 B, 16 B aligned.
//   2) sm80_tp_topk_topp_sample / sm80_tp_topk_topp_verify_spec: merge the
//      tp_size x 64 pairs, prove that the nucleus cutoff lies strictly above the
//      certificate cut (or fail closed), and sample / verify + residual-sample.
//
// Compile (sm_80, zero stack / zero spill):
//   nvcc -O3 -arch=sm_80 --use_fast_math=false -Xptxas -v -shared \
//        -Xcompiler -fPIC -o libtp_local_topp_sm80.so tp_local_topp_sm80.cu
//
// Note: do NOT enable --use_fast_math; expf/logf accuracy is part of the
// certificate and the deterministic probability math.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define TOPP_LOCAL_K 64
#define TOPP_PKT_FLOATS 132
#define TOPP_MAX_TP 8
#define TOPP_MAX_SLOTS (TOPP_MAX_TP * TOPP_LOCAL_K)

// ---------------------------------------------------------------------------
// small device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool pair_better(
    float av, int ai, float bv, int bi
) {
    // Invalid / padding entries (ai < 0) always sort last.
    if (ai < 0) return false;
    if (bi < 0) return true;
    if (av > bv) return true;
    if (av < bv) return false;
    return ai < bi;
}

__device__ __forceinline__ void bitonic_sort_desc(
    float* vals, int* ids, int n, int tid
) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool sw;
                    if ((i & k) == 0) {
                        // descending direction: better goes to lower index
                        sw = pair_better(vals[ixj], ids[ixj], vals[i], ids[i]);
                    } else {
                        // ascending direction: better goes to higher index
                        sw = pair_better(vals[i], ids[i], vals[ixj], ids[ixj]);
                    }
                    if (sw) {
                        float tv = vals[i];
                        vals[i] = vals[ixj];
                        vals[ixj] = tv;
                        int ti = ids[i];
                        ids[i] = ids[ixj];
                        ids[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float load_logit(
    const char* rowp, int col, int dtype_code
) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(rowp)[col];
    }
    if (dtype_code == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(rowp)[col]);
    }
    return __half2float(reinterpret_cast<const __half*>(rowp)[col]);
}

__device__ __forceinline__ int64_t load_idx_slot(
    const void* ptr, int idx, int idx_is_i64
) {
    if (idx_is_i64) return reinterpret_cast<const int64_t*>(ptr)[idx];
    return (int64_t)reinterpret_cast<const int32_t*>(ptr)[idx];
}

__device__ __forceinline__ int64_t load_draft_id(
    const void* ptr, int idx, int draft_is_i32
) {
    if (draft_is_i32) return (int64_t)reinterpret_cast<const int32_t*>(ptr)[idx];
    return reinterpret_cast<const int64_t*>(ptr)[idx];
}

__device__ __forceinline__ int resolve_slot_for_row(
    int row, const int32_t* cu_opt, int num_reqs,
    const void* idx_mapping, int idx_is_i64
) {
    if (cu_opt == nullptr) {
        return (int)load_idx_slot(idx_mapping, row, idx_is_i64);
    }
    int hi = num_reqs - 1;
    if (hi <= 0) {
        return (int)load_idx_slot(idx_mapping, 0, idx_is_i64);
    }
    int lo = 0;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_opt[mid] <= row) lo = mid;
        else hi = mid - 1;
    }
    return (int)load_idx_slot(idx_mapping, lo, idx_is_i64);
}

__device__ __forceinline__ void combine_lse_pair(
    float& m, float& s, float om, float os
) {
    if (om == -INFINITY || isnan(om)) return;
    if (m == -INFINITY) {
        m = om;
        s = os;
    } else if (om > m) {
        s = s * expf(m - om) + os;
        m = om;
    } else {
        s += os * expf(om - m);
    }
}

__device__ __forceinline__ int hist_bin_of(float gmax, float z) {
    if (z == -INFINITY) return 127;
    float diff = gmax - z;
    if (!(diff > 0.0f)) return 0;
    if (diff >= 31.75f) return 127;
    int b = (int)(diff * 4.0f);
    if (b < 0) b = 0;
    if (b > 127) b = 127;
    return b;
}

// Philox 4x32-10 -> uniform float in (0, 1), clamped.
__device__ __forceinline__ uint32_t mulhi32(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

__device__ __forceinline__ float philox_u01(
    int64_t seed, int64_t pos, uint32_t salt
) {
    uint32_t c0 = (uint32_t)((uint64_t)pos);
    uint32_t c1 = (uint32_t)((uint64_t)pos >> 32);
    uint32_t c2 = salt;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)((uint64_t)seed);
    uint32_t k1 = (uint32_t)((uint64_t)seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = mulhi32(0xD2511F53u, c0);
        uint32_t lo0 = 0xD2511F53u * c0;
        uint32_t hi1 = mulhi32(0xCD9E8D57u, c2);
        uint32_t lo1 = 0xCD9E8D57u * c2;
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    float u = (float)(c0 >> 8) * (1.0f / 16777216.0f);
    if (u < 1e-7f) u = 1e-7f;
    const float hi_clamp = 1.0f - 1e-7f;
    if (u > hi_clamp) u = hi_clamp;
    return u;
}

__device__ __forceinline__ int inverse_cdf(
    const float* probs, const int* ids, int n, float u
) {
    float cum = 0.0f;
    for (int i = 0; i < n; ++i) {
        cum += probs[i];
        if (cum >= u) return ids[i];
    }
    return ids[n - 1];
}

// ---------------------------------------------------------------------------
// Kernel 1: exact local top-64 + exact local LSE + fail-closed cut_val
// ---------------------------------------------------------------------------
__global__ void sm80_tp_local_topk64_lse_kernel(
    const void* logits,
    int64_t row_stride_bytes,
    int dtype_code,
    const int32_t* cu_num_logits_opt,
    const void* idx_mapping,
    int idx_is_i64,
    const float* temp,
    float* pkt_out,
    int M,
    int num_reqs,
    int valid_cols,
    int vocab_offset
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = (int)blockIdx.x;

    __shared__ float s_vals[512];
    __shared__ int s_ids[512];
    __shared__ int s_hist[128];
    __shared__ float s_wmax[8];
    __shared__ float s_wsum[8];
    __shared__ float s_gmax;
    __shared__ float s_gsum;
    __shared__ int s_meta[8];  // bcut, strict, cnt_strict, eqcnt

    const char* rowp =
        reinterpret_cast<const char*>(logits) + (int64_t)row * row_stride_bytes;
    float* pkt = pkt_out + (int64_t)row * TOPP_PKT_FLOATS;

    int slot = resolve_slot_for_row(
        row, cu_num_logits_opt, num_reqs, idx_mapping, idx_is_i64
    );
    float T = (temp != nullptr) ? temp[slot] : 1.0f;
    bool apply_temp = (T > 0.0f);

    // ---- Pass 1: (local_max, local_sumexp) + finite check ---------------
    float lmax = -INFINITY;
    float lsum = 0.0f;
    int local_bad = 0;
    for (int col = tid; col < valid_cols; col += 256) {
        float z = load_logit(rowp, col, dtype_code);
        if (apply_temp) z /= T;
        if (isnan(z) || (isinf(z) && z > 0.0f)) {
            local_bad = 1;
            continue;
        }
        if (z == -INFINITY) continue;
        if (z > lmax) {
            if (lmax == -INFINITY) lsum = 1.0f;
            else lsum = lsum * expf(lmax - z) + 1.0f;
            lmax = z;
        } else {
            lsum += expf(z - lmax);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffffu, lmax, off);
        float os = __shfl_down_sync(0xffffffffu, lsum, off);
        if (lane + off < 32) combine_lse_pair(lmax, lsum, om, os);
    }
    if (lane == 0) {
        s_wmax[warp] = lmax;
        s_wsum[warp] = lsum;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_wmax[lane] : -INFINITY;
        float s = (lane < 8) ? s_wsum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, off);
            float os = __shfl_down_sync(0xffffffffu, s, off);
            if (lane + off < 8) combine_lse_pair(m, s, om, os);
        }
        if (lane == 0) {
            s_gmax = m;
            s_gsum = s;
        }
    }
    __syncthreads();
    int any_bad = __syncthreads_or(local_bad);
    const float gmax = s_gmax;
    const float gsum = s_gsum;

    if (any_bad) {
        // Fail closed: cut_val = +INFINITY makes the certificate fail.
        for (int i = tid; i < TOPP_LOCAL_K; i += 256) {
            pkt[i] = -INFINITY;
            pkt[TOPP_LOCAL_K + i] = __int_as_float(-1);
        }
        if (tid == 0) {
            pkt[128] = gmax;
            pkt[129] = 0.0f;
            pkt[130] = INFINITY;
            pkt[131] = 0.0f;
        }
        return;
    }

    if (valid_cols <= TOPP_LOCAL_K) {
        for (int i = tid; i < TOPP_LOCAL_K; i += 256) {
            if (i < valid_cols) {
                float z = load_logit(rowp, i, dtype_code);
                if (apply_temp) z /= T;
                s_vals[i] = z;
                s_ids[i] = vocab_offset + i;
            } else {
                s_vals[i] = -INFINITY;
                s_ids[i] = -1;
            }
        }
        __syncthreads();
        bitonic_sort_desc(s_vals, s_ids, TOPP_LOCAL_K, tid);
        for (int i = tid; i < TOPP_LOCAL_K; i += 256) {
            if (i < valid_cols) {
                pkt[i] = s_vals[i];
                pkt[TOPP_LOCAL_K + i] = __int_as_float(s_ids[i]);
            } else {
                pkt[i] = -INFINITY;
                pkt[TOPP_LOCAL_K + i] = __int_as_float(-1);
            }
        }
        if (tid == 0) {
            pkt[128] = gmax;
            pkt[129] = gsum;
            pkt[130] = -INFINITY;
            pkt[131] = 0.0f;
        }
        return;
    }

    // ---- Pass 2: 128-bin histogram over [gmax - 32, gmax] ---------------
    for (int i = tid; i < 128; i += 256) s_hist[i] = 0;
    __syncthreads();
    for (int col = tid; col < valid_cols; col += 256) {
        float z = load_logit(rowp, col, dtype_code);
        if (apply_temp) z /= T;
        int b = hist_bin_of(gmax, z);
        atomicAdd(&s_hist[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cum = 0;
        int bcut = 127;
        int strict = 0;
        for (int b = 0; b < 128; ++b) {
            int h = s_hist[b];
            if (cum + h >= TOPP_LOCAL_K) {
                bcut = b;
                strict = cum;
                break;
            }
            cum += h;
        }
        s_meta[0] = bcut;
        s_meta[1] = strict;
        s_meta[2] = 0;  // strict collected counter
        s_meta[3] = 0;  // eq total counter
    }
    __syncthreads();

    for (int i = tid; i < 512; i += 256) {
        s_vals[i] = -INFINITY;
        s_ids[i] = -1;
    }
    __syncthreads();

    const int bcut = s_meta[0];
    const int strict = s_meta[1];

    // ---- Pass 3: collect all strict items + up to 512-strict eq items ---
    for (int col = tid; col < valid_cols; col += 256) {
        float z = load_logit(rowp, col, dtype_code);
        if (apply_temp) z /= T;
        int b = hist_bin_of(gmax, z);
        if (b < bcut) {
            int pos = atomicAdd(&s_meta[2], 1);
            if (pos < 512) {
                s_vals[pos] = z;
                s_ids[pos] = vocab_offset + col;
            }
        } else if (b == bcut) {
            int pos = atomicAdd(&s_meta[3], 1);
            int dst = strict + pos;
            if (dst < 512) {
                s_vals[dst] = z;
                s_ids[dst] = vocab_offset + col;
            }
        }
    }
    __syncthreads();

    const int eq_total = s_meta[3];
    const int overflow = (strict + eq_total > 512) ? 1 : 0;
    bitonic_sort_desc(s_vals, s_ids, 512, tid);

    float cut_val;
    if (overflow) {
        // Conservative upper edge of the cutoff bin: every omitted column is
        // still <= cut_val, so the certificate never lies.
        float base_cut = gmax - (float)bcut * 0.25f;
        cut_val = isfinite(base_cut) ? nextafterf(base_cut, INFINITY) : base_cut;
    } else {
        cut_val = s_vals[TOPP_LOCAL_K - 1];
    }
    for (int i = tid; i < TOPP_LOCAL_K; i += 256) {
        pkt[i] = s_vals[i];
        pkt[TOPP_LOCAL_K + i] = __int_as_float(s_ids[i]);
    }
    if (tid == 0) {
        pkt[128] = gmax;
        pkt[129] = gsum;
        pkt[130] = cut_val;
        pkt[131] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Global merge + certificate + exact nucleus builder (shared by both kernels)
// ---------------------------------------------------------------------------
template <bool kAllowFallback>
__device__ bool certify_and_build_nucleus(
    const float* row_pkt,
    int tp_size,
    int vocab_size,
    float T,
    float top_p,
    int top_k,
    float* sv,
    int* si,
    int* out_nuc_len,
    int* out_certified
) {
    __syncthreads();
    const int tid = (int)threadIdx.x;
    __shared__ float s_lmax[TOPP_MAX_TP];
    __shared__ float s_lsum[TOPP_MAX_TP];
    __shared__ float s_cut[TOPP_MAX_TP];
    __shared__ float s_glse;
    __shared__ float s_theta;
    __shared__ int s_fail;
    __shared__ int s_meta[4];
    __shared__ float sp[TOPP_MAX_SLOTS];

    if (tid < tp_size) {
        s_lmax[tid] = row_pkt[tid * TOPP_PKT_FLOATS + 128];
        s_lsum[tid] = row_pkt[tid * TOPP_PKT_FLOATS + 129];
        s_cut[tid] = row_pkt[tid * TOPP_PKT_FLOATS + 130];
    }
    __syncthreads();

    if (tid == 0) {
        bool bad = false;
        float gm = -INFINITY;
        for (int r = 0; r < tp_size; ++r) {
            float lm = s_lmax[r];
            if (isnan(lm) || (isinf(lm) && lm > 0.0f)) bad = true;
            else if (lm > gm) gm = lm;
        }
        float gs = 0.0f;
        if (gm != -INFINITY && isfinite(gm)) {
            for (int r = 0; r < tp_size; ++r) {
                float lm = s_lmax[r];
                float ls = s_lsum[r];
                if (lm != -INFINITY && !isnan(lm) && ls > 0.0f) {
                    gs += ls * expf(lm - gm);
                }
            }
        }
        float glse;
        if (!isfinite(gm)) glse = gm;
        else glse = gm + logf(gs);
        float th = -INFINITY;
        for (int r = 0; r < tp_size; ++r) {
            float c = s_cut[r];
            if (isnan(c)) bad = true;
            else if (c > th) th = c;
        }
        if (bad || !isfinite(glse) || isnan(th) || th == INFINITY) {
            s_fail = 1;
        } else {
            s_fail = 0;
            s_glse = glse;
            s_theta = th;
        }
        s_meta[1] = 0;
    }
    __syncthreads();
    const int n_slots = tp_size * TOPP_LOCAL_K;
    if (s_fail) {
        if constexpr (!kAllowFallback) {
            if (tid == 0) *out_certified = 0;
            return false;
        }
    }

    int local_bad = 0;
    for (int i = tid; i < n_slots; i += blockDim.x) {
        int r = i >> 6;
        int k = i & 63;
        float v = row_pkt[r * TOPP_PKT_FLOATS + k];
        int gid = __float_as_int(row_pkt[r * TOPP_PKT_FLOATS + TOPP_LOCAL_K + k]);
        if (isnan(v) || (isinf(v) && v > 0.0f)) local_bad = 1;
        sv[i] = v;
        si[i] = gid;
    }
    int any_bad = __syncthreads_or(local_bad);
    if (s_fail || any_bad) {
        if constexpr (!kAllowFallback) {
            if (tid == 0) *out_certified = 0;
            return false;
        } else {
            if (tid == 0) {
                int best_gid = 0;
                float best_v = -INFINITY;
                for (int i = 0; i < n_slots; ++i) {
                    float v = sv[i];
                    int gid = si[i];
                    if (gid >= 0 && gid < vocab_size && isfinite(v) && v > best_v) {
                        best_v = v;
                        best_gid = gid;
                    }
                }
                sv[0] = 1.0f;
                si[0] = best_gid;
                s_meta[0] = 1;
                s_meta[1] = 1;
                s_meta[2] = 0;
                *out_nuc_len = 1;
                *out_certified = 0;
            }
            __syncthreads();
            return true;
        }
    }

    bitonic_sort_desc(sv, si, n_slots, tid);

    if (tid == 0) {
        const float theta = s_theta;
        const float glse = s_glse;
        int N_cert = 0;
        for (int i = 0; i < n_slots; ++i) {
            if (si[i] >= 0 && sv[i] > theta) ++N_cert;
        }
        bool ok = true;
        int nuc_len = 0;

        if (T == 0.0f) {
            if (si[0] >= 0 && isfinite(sv[0]) &&
                (sv[0] > theta || theta == -INFINITY)) {
                sv[0] = 1.0f;
                nuc_len = 1;
            } else {
                ok = false;
            }
        } else {
            int k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
            if (k < vocab_size) {
                if (k > N_cert || k <= 0) {
                    ok = false;
                } else {
                    float k_max = sv[0];
                    float k_sum = 0.0f;
                    for (int i = 0; i < k; ++i) {
                        float p = expf(sv[i] - k_max);
                        sp[i] = p;
                        k_sum += p;
                    }
                    if (!(k_sum > 0.0f) || !isfinite(k_sum)) {
                        ok = false;
                    } else {
                        for (int i = 0; i < k; ++i) sp[i] /= k_sum;
                        if (top_p < 1.0f) {
                            float cum = 0.0f;
                            int m = k - 1;
                            for (int i = 0; i < k; ++i) {
                                cum += sp[i];
                                if (cum >= top_p) {
                                    m = i;
                                    break;
                                }
                            }
                            if (!(cum > 0.0f)) {
                                ok = false;
                            } else {
                                for (int i = 0; i <= m; ++i) sv[i] = sp[i] / cum;
                                nuc_len = m + 1;
                            }
                        } else {
                            for (int i = 0; i < k; ++i) sv[i] = sp[i];
                            nuc_len = k;
                        }
                    }
                }
            } else {
                if (top_p >= 1.0f) {
                    if (N_cert <= 0) {
                        ok = false;
                    } else {
                        float sum = 0.0f;
                        for (int i = 0; i < N_cert; ++i) {
                            float p = expf(sv[i] - glse);
                            sp[i] = p;
                            sum += p;
                        }
                        if (!(sum >= 0.999999f)) {
                            ok = false;
                        } else {
                            for (int i = 0; i < N_cert; ++i) sv[i] = sp[i] / sum;
                            nuc_len = N_cert;
                        }
                    }
                } else {
                    float cum = 0.0f;
                    int m = -1;
                    for (int i = 0; i < N_cert; ++i) {
                        float p = expf(sv[i] - glse);
                        sp[i] = p;
                        cum += p;
                        if (cum >= top_p) {
                            m = i;
                            break;
                        }
                    }
                    if (m < 0 || !(cum > 0.0f)) {
                        ok = false;
                    } else {
                        for (int i = 0; i <= m; ++i) sv[i] = sp[i] / cum;
                        nuc_len = m + 1;
                    }
                }
            }
        }
        int cert = ok ? 1 : 0;
        if (!ok) {
            if constexpr (kAllowFallback) {
                int n_valid = 0;
                for (int i = 0; i < n_slots; ++i) {
                    if (si[i] >= 0 && si[i] < vocab_size && isfinite(sv[i])) {
                        sv[n_valid] = sv[i];
                        si[n_valid] = si[i];
                        ++n_valid;
                    }
                }
                if (n_valid <= 0) {
                    sv[0] = 1.0f;
                    si[0] = 0;
                    nuc_len = 1;
                } else if (T == 0.0f) {
                    sv[0] = 1.0f;
                    nuc_len = 1;
                } else {
                    int lim = (top_k > 0 && top_k < n_valid) ? top_k : n_valid;
                    float vmax = sv[0];
                    float fsum = 0.0f;
                    for (int i = 0; i < lim; ++i) {
                        float p = expf(sv[i] - vmax);
                        sv[i] = p;
                        fsum += p;
                    }
                    if (!(fsum > 0.0f)) {
                        sv[0] = 1.0f;
                        nuc_len = 1;
                    } else {
                        for (int i = 0; i < lim; ++i) sv[i] /= fsum;
                        if (top_p < 1.0f) {
                            float cum = 0.0f;
                            int m = lim - 1;
                            for (int i = 0; i < lim; ++i) {
                                cum += sv[i];
                                if (cum >= top_p) {
                                    m = i;
                                    break;
                                }
                            }
                            if (!(cum > 0.0f)) {
                                sv[0] = 1.0f;
                                nuc_len = 1;
                            } else {
                                for (int i = 0; i <= m; ++i) sv[i] /= cum;
                                nuc_len = m + 1;
                            }
                        } else {
                            nuc_len = lim;
                        }
                    }
                }
                ok = true;
            } else {
                nuc_len = 0;
            }
        }
        s_meta[0] = nuc_len;
        s_meta[1] = ok ? 1 : 0;
        s_meta[2] = cert;
        *out_nuc_len = nuc_len;
        *out_certified = cert;
    }
    __syncthreads();
    return s_meta[1] != 0;
}

// ---------------------------------------------------------------------------
// Kernel 2a: non-spec exact top_p/top_k sampling
// ---------------------------------------------------------------------------
template <bool kAllowFallback>
__global__ void sm80_tp_topk_topp_sample_kernel(
    const float* gathered_pkt,
    const void* idx_mapping,
    int idx_is_i64,
    const float* temp,
    const float* top_p,
    const int* top_k,
    const int64_t* seeds,
    const int64_t* pos,
    int64_t* sampled_out,
    int* all_certified,
    int M,
    int tp_size,
    int vocab_size
) {
    __shared__ float sv[TOPP_MAX_SLOTS];
    __shared__ int si[TOPP_MAX_SLOTS];
    __shared__ int s_nuc;

    const int tid = (int)threadIdx.x;
    const int m = (int)blockIdx.x;
    int slot = (int)load_idx_slot(idx_mapping, m, idx_is_i64);
    if (slot < 0) slot = 0;
    const float T = temp[slot];
    const float top_p_v = top_p[slot];
    const int top_k_v = top_k[slot];
    const int64_t seed = seeds[slot];

    const float* row_pkt =
        gathered_pkt + (size_t)m * (size_t)tp_size * TOPP_PKT_FLOATS;
    int cert = 1;
    bool ok = certify_and_build_nucleus<kAllowFallback>(
        row_pkt, tp_size, vocab_size, T, top_p_v, top_k_v, sv, si, &s_nuc, &cert
    );
    if (tid == 0 && !cert && all_certified != nullptr) {
        atomicAnd(all_certified, 0);
    }
    if (!ok) {
        return;
    }
    if (tid == 0) {
        int nuc = s_nuc;
        int64_t out_id;
        if (T == 0.0f) {
            out_id = (int64_t)si[0];
        } else {
            float u = philox_u01(seed, pos[m], 0u);
            out_id = (int64_t)inverse_cdf(sv, si, nuc, u);
        }
        sampled_out[m] = out_id;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernel 2b: speculative decode verification + exact residual resampling
// ---------------------------------------------------------------------------
template <bool kAllowFallback>
__global__ void sm80_tp_topk_topp_verify_spec_kernel(
    const float* gathered_pkt,
    const void* draft_sampled,
    int draft_is_i32,
    const int32_t* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const float* temp,
    const float* top_p,
    const int* top_k,
    const int64_t* seeds,
    const int64_t* pos,
    int64_t* sampled_out,
    int32_t* out_num_sampled,
    int* all_certified,
    int num_reqs,
    int tp_size,
    int width,
    int vocab_size
) {
    __shared__ float sv[TOPP_MAX_SLOTS];
    __shared__ int si[TOPP_MAX_SLOTS];
    __shared__ int s_nuc;
    __shared__ int s_accept;

    const int tid = (int)threadIdx.x;
    const int r = (int)blockIdx.x;
    if (r >= num_reqs) return;

    const int start = cu_num_logits[r];
    const int end = cu_num_logits[r + 1];
    const int n_rows = end - start;
    if (n_rows <= 0) {
        if (tid == 0) out_num_sampled[r] = 0;
        return;
    }

    int slot = (int)load_idx_slot(idx_mapping, r, idx_is_i64);
    if (slot < 0) slot = 0;
    const float T = temp[slot];
    const float top_p_v = top_p[slot];
    const int top_k_v = top_k[slot];
    const int64_t seed = seeds[slot];

    for (int j = 0; j < n_rows; ++j) {
        const int m = start + j;
        const float* row_pkt =
            gathered_pkt + (size_t)m * (size_t)tp_size * TOPP_PKT_FLOATS;
        int cert = 1;
        bool ok = certify_and_build_nucleus<kAllowFallback>(
            row_pkt, tp_size, vocab_size, T, top_p_v, top_k_v, sv, si, &s_nuc, &cert
        );
        if (tid == 0 && !cert && all_certified != nullptr) {
            atomicAnd(all_certified, 0);
        }
        if (!ok) {
            return;
        }
        const int nuc = s_nuc;

        if (j < n_rows - 1) {
            if (tid == 0) {
                // gather_draft_sampled stores the draft token proposed for
                // logit row `m` at `draft_sampled[m + 1]` (matching vLLM
                // rejection_sampler_utils.py:600); row `start` holds the
                // previous accepted token. Negative entries are prefill
                // placeholders and must always reject.
                int64_t d = load_draft_id(draft_sampled, m + 1, draft_is_i32);
                int d_pos = -1;
                if (d >= 0) {
                    for (int i = 0; i < nuc; ++i) {
                        if ((int64_t)si[i] == d) {
                            d_pos = i;
                            break;
                        }
                    }
                }
                float p_d = (d_pos >= 0) ? sv[d_pos] : 0.0f;
                float u = philox_u01(seed, pos[m], 1u);
                bool accept = (d >= 0) && ((T == 0.0f)
                    ? (d == (int64_t)si[0])
                    : (u < p_d));
                if (accept) {
                    sampled_out[(size_t)r * (size_t)width + j] = d;
                    s_accept = 1;
                } else {
                    int64_t res_id;
                    if (T == 0.0f) {
                        res_id = (int64_t)si[0];
                    } else {
                        float rem_mass = 1.0f - p_d;
                        if (rem_mass <= 1e-12f) {
                            res_id = (int64_t)si[0];
                        } else {
                            float u2 = philox_u01(seed, pos[m], 2u) * rem_mass;
                            float cum = 0.0f;
                            int found = -1;
                            for (int i = 0; i < nuc; ++i) {
                                if (i == d_pos) continue;
                                cum += sv[i];
                                if (cum >= u2) {
                                    found = i;
                                    break;
                                }
                            }
                            if (found < 0) {
                                found = (d_pos == nuc - 1)
                                    ? ((nuc > 1) ? nuc - 2 : 0)
                                    : (nuc - 1);
                            }
                            res_id = (int64_t)si[found];
                        }
                    }
                    sampled_out[(size_t)r * (size_t)width + j] = res_id;
                    out_num_sampled[r] = j + 1;
                    s_accept = 0;
                }
            }
            __syncthreads();
            if (!s_accept) return;
            __syncthreads();
        } else {
            if (tid == 0) {
                int64_t bonus;
                if (T == 0.0f) {
                    bonus = (int64_t)si[0];
                } else {
                    float ub = philox_u01(seed, pos[m], 0u);
                    bonus = (int64_t)inverse_cdf(sv, si, nuc, ub);
                }
                sampled_out[(size_t)r * (size_t)width + j] = bonus;
                out_num_sampled[r] = n_rows;
            }
            __syncthreads();
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Exported C ABI (all return 0 on success, nonzero on launch failure)
// ---------------------------------------------------------------------------
extern "C" int sm80_tp_local_topk64_lse(
    const void* logits,
    int64_t row_stride_bytes,
    int dtype_code,
    const void* cu_num_logits_opt,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    void* pkt_out,
    int M,
    int num_reqs,
    int valid_cols,
    int vocab_offset,
    void* stream_ptr
) {
    if (M <= 0 || valid_cols <= 0) return 0;
    if (logits == nullptr || idx_mapping == nullptr || temp == nullptr ||
        pkt_out == nullptr) {
        return 1;
    }
    if (dtype_code < 0 || dtype_code > 2) return 1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    sm80_tp_local_topk64_lse_kernel<<<M, 256, 0, stream>>>(
        logits,
        row_stride_bytes,
        dtype_code,
        reinterpret_cast<const int32_t*>(cu_num_logits_opt),
        idx_mapping,
        idx_is_i64,
        reinterpret_cast<const float*>(temp),
        reinterpret_cast<float*>(pkt_out),
        M,
        num_reqs,
        valid_cols,
        vocab_offset
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int sm80_tp_topk_topp_sample(
    const void* gathered_pkt,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* top_p,
    const void* top_k,
    const void* seeds,
    const void* pos,
    void* sampled_out,
    void* all_certified,
    int M,
    int tp_size,
    int vocab_size,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if (tp_size <= 0 || tp_size > TOPP_MAX_TP ||
        (tp_size & (tp_size - 1)) != 0) {
        return 1;
    }
    if (gathered_pkt == nullptr || idx_mapping == nullptr ||
        temp == nullptr || top_p == nullptr || top_k == nullptr ||
        seeds == nullptr || pos == nullptr || sampled_out == nullptr ||
        all_certified == nullptr) {
        return 1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    sm80_tp_topk_topp_sample_kernel<false><<<M, 256, 0, stream>>>(
        reinterpret_cast<const float*>(gathered_pkt),
        idx_mapping,
        idx_is_i64,
        reinterpret_cast<const float*>(temp),
        reinterpret_cast<const float*>(top_p),
        reinterpret_cast<const int*>(top_k),
        reinterpret_cast<const int64_t*>(seeds),
        reinterpret_cast<const int64_t*>(pos),
        reinterpret_cast<int64_t*>(sampled_out),
        reinterpret_cast<int*>(all_certified),
        M,
        tp_size,
        vocab_size
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int sm80_tp_topk_topp_verify_spec(
    const void* gathered_pkt,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* top_p,
    const void* top_k,
    const void* seeds,
    const void* pos,
    void* sampled_out,
    void* out_num_sampled,
    void* all_certified,
    int num_reqs,
    int tp_size,
    int width,
    int vocab_size,
    void* stream_ptr
) {
    if (num_reqs <= 0) return 0;
    if (tp_size <= 0 || tp_size > TOPP_MAX_TP ||
        (tp_size & (tp_size - 1)) != 0) {
        return 1;
    }
    if (width <= 0) return 1;
    if (gathered_pkt == nullptr || draft_sampled == nullptr ||
        cu_num_logits == nullptr || idx_mapping == nullptr ||
        temp == nullptr || top_p == nullptr || top_k == nullptr ||
        seeds == nullptr || pos == nullptr || sampled_out == nullptr ||
        out_num_sampled == nullptr || all_certified == nullptr) {
        return 1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    sm80_tp_topk_topp_verify_spec_kernel<false><<<num_reqs, 256, 0, stream>>>(
        reinterpret_cast<const float*>(gathered_pkt),
        draft_sampled,
        draft_is_i32,
        reinterpret_cast<const int32_t*>(cu_num_logits),
        idx_mapping,
        idx_is_i64,
        reinterpret_cast<const float*>(temp),
        reinterpret_cast<const float*>(top_p),
        reinterpret_cast<const int*>(top_k),
        reinterpret_cast<const int64_t*>(seeds),
        reinterpret_cast<const int64_t*>(pos),
        reinterpret_cast<int64_t*>(sampled_out),
        reinterpret_cast<int32_t*>(out_num_sampled),
        reinterpret_cast<int*>(all_certified),
        num_reqs,
        tp_size,
        width,
        vocab_size
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int sm80_tp_topk_topp_sample_async(
    const void* gathered_pkt,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* top_p,
    const void* top_k,
    const void* seeds,
    const void* pos,
    void* sampled_out,
    void* all_certified,
    int M,
    int tp_size,
    int vocab_size,
    void* stream_ptr
) {
    if (M <= 0) return 0;
    if (tp_size <= 0 || tp_size > TOPP_MAX_TP ||
        (tp_size & (tp_size - 1)) != 0) {
        return 1;
    }
    if (gathered_pkt == nullptr || idx_mapping == nullptr ||
        temp == nullptr || top_p == nullptr || top_k == nullptr ||
        seeds == nullptr || pos == nullptr || sampled_out == nullptr) {
        return 1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    sm80_tp_topk_topp_sample_kernel<true><<<M, 256, 0, stream>>>(
        reinterpret_cast<const float*>(gathered_pkt),
        idx_mapping,
        idx_is_i64,
        reinterpret_cast<const float*>(temp),
        reinterpret_cast<const float*>(top_p),
        reinterpret_cast<const int*>(top_k),
        reinterpret_cast<const int64_t*>(seeds),
        reinterpret_cast<const int64_t*>(pos),
        reinterpret_cast<int64_t*>(sampled_out),
        reinterpret_cast<int*>(all_certified),
        M,
        tp_size,
        vocab_size
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int sm80_tp_topk_topp_verify_spec_async(
    const void* gathered_pkt,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* top_p,
    const void* top_k,
    const void* seeds,
    const void* pos,
    void* sampled_out,
    void* out_num_sampled,
    void* all_certified,
    int num_reqs,
    int tp_size,
    int width,
    int vocab_size,
    void* stream_ptr
) {
    if (num_reqs <= 0) return 0;
    if (tp_size <= 0 || tp_size > TOPP_MAX_TP ||
        (tp_size & (tp_size - 1)) != 0) {
        return 1;
    }
    if (width <= 0) return 1;
    if (gathered_pkt == nullptr || draft_sampled == nullptr ||
        cu_num_logits == nullptr || idx_mapping == nullptr ||
        temp == nullptr || top_p == nullptr || top_k == nullptr ||
        seeds == nullptr || pos == nullptr || sampled_out == nullptr ||
        out_num_sampled == nullptr) {
        return 1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    sm80_tp_topk_topp_verify_spec_kernel<true><<<num_reqs, 256, 0, stream>>>(
        reinterpret_cast<const float*>(gathered_pkt),
        draft_sampled,
        draft_is_i32,
        reinterpret_cast<const int32_t*>(cu_num_logits),
        idx_mapping,
        idx_is_i64,
        reinterpret_cast<const float*>(temp),
        reinterpret_cast<const float*>(top_p),
        reinterpret_cast<const int*>(top_k),
        reinterpret_cast<const int64_t*>(seeds),
        reinterpret_cast<const int64_t*>(pos),
        reinterpret_cast<int64_t*>(sampled_out),
        reinterpret_cast<int32_t*>(out_num_sampled),
        reinterpret_cast<int*>(all_certified),
        num_reqs,
        tp_size,
        width,
        vocab_size
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}
