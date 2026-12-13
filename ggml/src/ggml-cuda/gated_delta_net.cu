#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>
#include <cstdlib>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// Wave32 float4 coalesced decode kernel for S_v == 128, !KDA, !keep_rs_t, !replay:
// 1 column per 32-lane warp (32 lanes x float4 = 128 floats = 512B coalesced transaction).
__global__ void __launch_bounds__(128, 4)
gated_delta_net_f4_128_cuda(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x; // 0..31
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_off = (int64_t)(sequence * H + h_idx) * 16384 + (int64_t)col * 128;
    float4 s = reinterpret_cast<const float4 *>(curr_state + state_off)[lane];

    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * 128;

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_off = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_off];
        const float g_val    = expf(g[gb_off]);

        const float4 kr = reinterpret_cast<const float4 *>(k_t)[lane];
        const float4 qr = reinterpret_cast<const float4 *>(q_t)[lane];

        const float kv_partial = s.x * kr.x + s.y * kr.y + s.z * kr.z + s.w * kr.w;
        const float kv_col     = warp_reduce_sum<32>(kv_partial);
        const float delta_col  = (v_t[col] - g_val * kv_col) * beta_val;

        s.x = g_val * s.x + kr.x * delta_col;
        s.y = g_val * s.y + kr.y * delta_col;
        s.z = g_val * s.z + kr.z * delta_col;
        s.w = g_val * s.w + kr.w * delta_col;

        const float attn_partial = s.x * qr.x + s.y * qr.y + s.z * qr.z + s.w * qr.w;
        const float attn_col     = warp_reduce_sum<32, true>(attn_partial);

        if (lane == 0) {
            attn_data[col] = attn_col * scale;
        }
        attn_data += 128 * H;
    }

    reinterpret_cast<float4 *>(state + state_off)[lane] = s;
}

// Fused Wave32 float4 decode/MTP GDN + post-GDN gated RMSNorm for S_v == 128, !KDA, !keep_rs_t, n_tokens <= 4:
// 1 block per (head, seq), 16 warps (512 threads), each warp streams 8 columns one at a time (4 VGPRs for s),
// stores attn_col*scale into 2 KB shared memory, then computes rms_norm(out, eps) * w * sigmoid(gate) -> norm_dst.
template <bool replay>
static __global__ void __launch_bounds__(512, 2)
gated_delta_net_f4_128_norm_cuda(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__       state,
        const float * __restrict__ norm_w,
        const float * __restrict__ norm_gate,
        float * __restrict__       norm_dst,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        int64_t                    sg1,
        int64_t                    sg2,
        int64_t                    sg3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale,
        float                      norm_eps,
        const gdn_replay_args      rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x; // 0..31
    const int      wid      = threadIdx.y; // 0..15

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_base = (int64_t)(sequence * H + h_idx) * 16384;

    __shared__ float smem_attn[4][128];
    __shared__ float smem_sq[4];

    for (int col = wid; col < 128; col += 16) {
        const int64_t state_off = state_base + (int64_t)col * 128;
        float4 s = reinterpret_cast<const float4 *>(curr_state + state_off)[lane];

        if constexpr (replay) {
            const int     n_r = rep.n_rep[sequence];
            const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
            const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
            const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;
            for (int rt = 0; rt < n_r; rt++) {
                const float4 kr       = reinterpret_cast<const float4 *>(pk + rt * rep.sk2)[lane];
                const float  v_col    = pv[rt * rep.sv2 + col];
                const float  g_val    = expf(pgb[rt * rep.sg2]);
                const float  beta_val = pgb[(rep.n_pend + rt) * rep.sg2];

                const float kv_partial = s.x * kr.x + s.y * kr.y + s.z * kr.z + s.w * kr.w;
                const float kv_col     = warp_reduce_sum<32>(kv_partial);
                const float delta_col  = (v_col - g_val * kv_col) * beta_val;

                s.x = g_val * s.x + kr.x * delta_col;
                s.y = g_val * s.y + kr.y * delta_col;
                s.z = g_val * s.z + kr.z * delta_col;
                s.w = g_val * s.w + kr.w * delta_col;
            }
            if (rep.keep) {
                reinterpret_cast<float4 *>(state + state_off)[lane] = s;
            }
        }

        for (int t = 0; t < n_tokens; t++) {
            const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
            const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
            const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

            const int64_t gb_off   = sequence * sb3 + t * sb2 + h_idx * sb1;
            const float   beta_val = beta[gb_off];
            const float   g_raw    = g[gb_off];
            const float   g_val    = expf(g_raw);

            const float4 kr = reinterpret_cast<const float4 *>(k_t)[lane];
            const float4 qr = reinterpret_cast<const float4 *>(q_t)[lane];

            if constexpr (replay) {
                if (rep.st[0] != nullptr) {
                    if (col == 0 && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * 128;
                        reinterpret_cast<float4 *>(dk)[lane] = kr;
                    }
                    if (lane == 0) {
                        rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * 128 + col] = v_t[col];
                    }
                    if (col == 0 && lane == 0) {
                        rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_raw;
                        rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }

            const float kv_partial = s.x * kr.x + s.y * kr.y + s.z * kr.z + s.w * kr.w;
            const float kv_col     = warp_reduce_sum<32>(kv_partial);
            const float delta_col  = (v_t[col] - g_val * kv_col) * beta_val;

            s.x = g_val * s.x + kr.x * delta_col;
            s.y = g_val * s.y + kr.y * delta_col;
            s.z = g_val * s.z + kr.z * delta_col;
            s.w = g_val * s.w + kr.w * delta_col;

            const float attn_partial = s.x * qr.x + s.y * qr.y + s.z * qr.z + s.w * qr.w;
            const float attn_col     = warp_reduce_sum<32, true>(attn_partial);

            if (lane == 0) {
                smem_attn[t][col] = attn_col * scale;
            }
        }

        if (!(replay && rep.keep)) {
            reinterpret_cast<float4 *>(state + state_off)[lane] = s;
        }
    }

    __syncthreads();

    const int tid = wid * 32 + lane;
    for (int t = 0; t < n_tokens; t++) {
        float val = 0.0f;
        if (tid < 128) {
            val = smem_attn[t][tid];
            const float wsum = warp_reduce_sum<32>(val * val);
            if (lane == 0) {
                smem_sq[wid] = wsum;
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sum_sq  = smem_sq[0] + smem_sq[1] + smem_sq[2] + smem_sq[3];
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + norm_eps);
            const float g_val   = norm_gate[sequence * sg3 + t * sg2 + h_idx * sg1 + tid];
            const float sig     = 1.0f / (1.0f + expf(-g_val));
            float *     out_t   = norm_dst + ((sequence * n_tokens + t) * H + h_idx) * 128;
            out_t[tid] = val * inv_rms * norm_w[tid] * sig;
        }
        if (t + 1 < n_tokens) {
            __syncthreads();
        }
    }
}

// Clean-room MIT WY-form chunked GDN prefill kernel (C=16, S_v=128, Wave32 RDNA2, FP32 exact, 0 VGPR spills).
// Grid: (H, n_seqs, 128/16 = 8), Block: (32, 4, 1) = 128 threads. Each CTA owns 16 state columns (16 VGPRs/thread).
static __global__ __launch_bounds__(128, 2) void gated_delta_net_wy16_128_cuda(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float *       __restrict__ dst,
        float *       __restrict__ state,
        int64_t                    H,
        int64_t                    n_tokens,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale) {
    constexpr int C = 16;
    constexpr int D = 128;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      col_base = (int) blockIdx.z * C;

    const int lane        = threadIdx.x;                  // 0..31
    const int warp        = threadIdx.y;                  // 0..3
    const int tid         = warp * 32 + lane;             // 0..127
    const int col_in_warp = lane >> 3;                    // 0..3
    const int lane_in_col = lane & 7;                     // 0..7
    const int col_local   = warp * 4 + col_in_warp;       // 0..15
    const int col         = col_base + col_local;         // 0..127

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_offset = (sequence * H + h_idx) * (D * D);
    const float * s_in  = curr_state + state_offset + col * D;
    float *       s_out = state      + state_offset + col * D;
    float *       o_out = dst        + (sequence * n_tokens * H + h_idx) * D;

    float s_shard[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_shard[r] = s_in[r * 8 + lane_in_col];
    }

    __shared__ float K_sh[C][D];
    __shared__ float Q_sh[C][D];
    __shared__ float W_sh[C][D];
    __shared__ float M_sh[C][C];
    __shared__ float QK_sh[C][C];
    __shared__ float V_sh[C][C];
    __shared__ float D_sh[C][C];
    __shared__ float QS_sh[C][C];
    __shared__ float G_sh[C];
    __shared__ float B_sh[C];
    __shared__ float ExpG_sh[C];
    __shared__ float BExpG_sh[C];

    const float * q_base = q    + iq3 * sq3 + iq1 * sq1;
    const float * k_base = k    + iq3 * sq3 + iq1 * sq1;
    const float * v_base = v    + sequence * sv3 + h_idx * sv1;
    const float * g_base = g    + sequence * sb3 + h_idx * sb1;
    const float * b_base = beta + sequence * sb3 + h_idx * sb1;

    for (int64_t c0 = 0; c0 < n_tokens; c0 += C) {
        const int clen = (n_tokens - c0 < C) ? (int)(n_tokens - c0) : C;

        // 1. Load K, Q, V_block, G, beta for this chunk
        for (int t = 0; t < clen; ++t) {
            const int64_t tt = c0 + t;
            K_sh[t][tid] = k_base[tt * sq2 + tid];
            Q_sh[t][tid] = q_base[tt * sq2 + tid];
            if (lane_in_col == 0) {
                V_sh[t][col_local] = v_base[tt * sv2 + col];
            }
        }
        if (tid < clen) {
            G_sh[tid] = g_base[(c0 + tid) * sb2];
            B_sh[tid] = b_base[(c0 + tid) * sb2];
        }
        __syncthreads();

        // Prefix sum G_sh[0..clen-1] and precompute exp(G_sh) & beta*exp(G_sh)
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < clen; ++t) {
                acc += G_sh[t];
                G_sh[t] = acc;
            }
        }
        __syncthreads();
        if (tid < clen) {
            const float eg = expf(G_sh[tid]);
            ExpG_sh[tid]  = eg;
            BExpG_sh[tid] = B_sh[tid] * eg;
        }
        __syncthreads();

        // 2. Compute strictly lower-triangular L in M_sh and causal QK_sh (2 pairs per thread)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int p = tid + pass * 128;
            const int t = p >> 4;
            const int j = p & 15;
            if (t < clen && j < clen) {
                const float g_diff = (j <= t) ? expf(G_sh[t] - G_sh[j]) : 0.0f;
                if (j < t) {
                    float kk = 0.0f;
                    float qk = 0.0f;
#pragma unroll 4
                    for (int d = 0; d < D; ++d) {
                        const float kj = K_sh[j][d];
                        kk = fmaf(K_sh[t][d], kj, kk);
                        qk = fmaf(Q_sh[t][d], kj, qk);
                    }
                    M_sh[t][j]  = B_sh[t] * g_diff * kk;
                    QK_sh[t][j] = g_diff * qk;
                } else if (j == t) {
                    float qk = 0.0f;
#pragma unroll 4
                    for (int d = 0; d < D; ++d) {
                        qk = fmaf(Q_sh[t][d], K_sh[t][d], qk);
                    }
                    M_sh[t][j]  = 1.0f;
                    QK_sh[t][j] = qk;
                } else {
                    M_sh[t][j]  = 0.0f;
                    QK_sh[t][j] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 3. Invert unit lower-triangular (I + L) in-place in M_sh
        for (int row = 1; row < clen; ++row) {
            float acc = 0.0f;
            if (tid < row) {
                for (int m = tid; m < row; ++m) {
                    acc -= M_sh[row][m] * M_sh[m][tid];
                }
            }
            __syncthreads();
            if (tid < row) {
                M_sh[row][tid] = acc;
            }
            __syncthreads();
        }

        // 4. Compute W_sh[t][tid] = sum_{j<=t} M_sh[t][j] * (BExpG_sh[j] * K_sh[j][tid])
        for (int t = 0; t < clen; ++t) {
            float w_val = 0.0f;
            for (int j = 0; j <= t; ++j) {
                w_val = fmaf(M_sh[t][j] * BExpG_sh[j], K_sh[j][tid], w_val);
            }
            W_sh[t][tid] = w_val;
        }
        __syncthreads();

        // 5. Compute WS = W @ S and QS = Q @ S using resident s_shard[0..15]
        for (int t = 0; t < clen; ++t) {
            float ws_part = 0.0f;
            float qs_part = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int idx = r * 8 + lane_in_col;
                const float s_val = s_shard[r];
                ws_part = fmaf(s_val, W_sh[t][idx], ws_part);
                qs_part = fmaf(s_val, Q_sh[t][idx], qs_part);
            }
            const float ws = warp_reduce_sum<8, true>(ws_part);
            const float qs = warp_reduce_sum<8, true>(qs_part);
            if (lane_in_col == 0) {
                float u_val = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    u_val = fmaf(M_sh[t][j] * B_sh[j], V_sh[j][col_local], u_val);
                }
                D_sh[t][col_local]  = u_val - ws;
                QS_sh[t][col_local] = qs;
            }
        }
        __syncthreads();

        // 6. Write outputs O[t][col] = scale * (ExpG_sh[t] * QS[t][col] + sum_{j<=t} QK[t][j] * Delta[j][col])
        if (lane_in_col == 0) {
            for (int t = 0; t < clen; ++t) {
                float acc = ExpG_sh[t] * QS_sh[t][col_local];
                for (int j = 0; j <= t; ++j) {
                    acc = fmaf(QK_sh[t][j], D_sh[j][col_local], acc);
                }
                o_out[(c0 + t) * H * D + col] = acc * scale;
            }
        }
        __syncthreads();

        // 7. Scale Delta by exp(G_end - G_j) and update S_block in pure FMA outer product
        const float g_end   = G_sh[clen - 1];
        const float g_decay = expf(g_end);
        if (lane_in_col == 0) {
            for (int j = 0; j < clen; ++j) {
                D_sh[j][col_local] *= expf(g_end - G_sh[j]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float acc = g_decay * s_shard[r];
            const int row_i = r * 8 + lane_in_col;
            for (int j = 0; j < clen; ++j) {
                acc = fmaf(K_sh[j][row_i], D_sh[j][col_local], acc);
            }
            s_shard[r] = acc;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_out[r * 8 + lane_in_col] = s_shard[r];
    }
}

#ifdef GGML_USE_HIP
typedef _Float16 gdn_f16x2_t __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ float gdn_fdot2(uint32_t a, uint32_t b, float acc) {
    union { uint32_t u; gdn_f16x2_t v; } ua{a}, ub{b};
#if !defined(__gfx1010__) && !defined(__gfx1011__) && !defined(__gfx1012__) && !defined(__gfx900__) && !defined(__gfx906__)
    return __builtin_amdgcn_fdot2(ua.v, ub.v, acc, false);
#else
    return fmaf((float)ua.v[0], (float)ub.v[0], fmaf((float)ua.v[1], (float)ub.v[1], acc));
#endif
}
#else
static __device__ __forceinline__ float gdn_fdot2(uint32_t a, uint32_t b, float acc) {
    __half2 ha, hb;
    memcpy(&ha, &a, 4);
    memcpy(&hb, &b, 4);
    float2 fa = __half22float2(ha);
    float2 fb = __half22float2(hb);
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
}
#endif

static __device__ __forceinline__ uint32_t gdn_pack_h2(float a, float b) {
    __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    uint32_t u;
    memcpy(&u, &h2, 4);
    return u;
}

static __device__ __forceinline__ float2 gdn_unpack_h2(uint32_t u) {
    __half2 h2;
    memcpy(&h2, &u, 4);
    return __half22float2(h2);
}

// Phase 2.2: Packed-FP16 v_dot2_f32_f16 Chunkwise WY-GDN (C=32, D=128) with 16x16 Schur-complement solve
// LDS = 30.5 KiB (<32 KiB => 2 CTAs/CU = 8 Wave32 waves/CU), FP32 state S (zero long-context drift), 0 VGPR spills.
__global__ void __launch_bounds__(128, 2)
gated_delta_net_wy32_f16_128_cuda(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float *       __restrict__ dst,
        float *       __restrict__ state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale) {
    constexpr int D = 128;
    constexpr int C = 32;
    constexpr int D2 = D / 2; // 64 half2 pairs

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t col_blk  = blockIdx.z; // 0..7 (16 columns per CTA)

    const int lane        = threadIdx.x; // 0..31
    const int warp        = threadIdx.y; // 0..3
    const int tid         = warp * 32 + lane; // 0..127
    const int col_in_warp = lane >> 3;   // 0..3
    const int lane_in_col = lane & 7;    // 0..7
    const int col_local   = warp * 4 + col_in_warp; // 0..15
    const int col         = col_blk * 16 + col_local;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset  = (sequence * H + h_idx) * D * D + col * D;
    const int64_t state_out_offset = (sequence * H + h_idx) * D * D + col * D;
    const float * s_in  = curr_state + state_in_offset;
    float *       s_out = state + state_out_offset;
    float *       o_out = dst + (sequence * n_tokens * H + h_idx) * D;

    // FP32 state shard: 8 consecutive pairs (16 floats) per lane => matches half2 layout in LDS!
    float2 s_shard[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = r * 16 + lane_in_col * 2;
        s_shard[r] = make_float2(s_in[i], s_in[i + 1]);
    }

    // 30.5 KiB total LDS (< 32 KiB => 2 CTAs/CU on RDNA2):
    // QW_h2 holds Q_h2 in Steps 1-3, then W_h2 in Steps 5-6 (zero extra 8 KiB!).
    __shared__ uint32_t K_h2[C][D2];
    __shared__ uint32_t QW_h2[C][D2];
    __shared__ float    M_sh[C][C];
    __shared__ float    QK_sh[C][C];
    __shared__ float    V_sh[C][16];
    __shared__ float    D_sh[C][16];
    __shared__ float    QS_sh[C][16];
    __shared__ float    G_sh[C];
    __shared__ float    B_sh[C];
    __shared__ float    ExpG_sh[C];
    __shared__ float    BExpG_sh[C];

    const float * q_base = q    + iq3 * sq3 + iq1 * sq1;
    const float * k_base = k    + iq3 * sq3 + iq1 * sq1;
    const float * v_base = v    + sequence * sv3 + h_idx * sv1;
    const float * g_base = g    + sequence * sb3 + h_idx * sb1;
    const float * b_base = beta + sequence * sb3 + h_idx * sb1;

    const int t_hi  = tid >> 6; // 0 or 1
    const int p_col = tid & 63; // 0..63

    for (int64_t c0 = 0; c0 < n_tokens; c0 += C) {
        const int clen = (n_tokens - c0 < C) ? (int)(n_tokens - c0) : C;

        // 1. Load K, Q (packed half2), V, G, beta
        for (int t = t_hi; t < clen; t += 2) {
            const int64_t tt = c0 + t;
            const float * kt = k_base + tt * sq2 + p_col * 2;
            const float * qt = q_base + tt * sq2 + p_col * 2;
            K_h2[t][p_col]  = gdn_pack_h2(kt[0], kt[1]);
            QW_h2[t][p_col] = gdn_pack_h2(qt[0], qt[1]);
        }
        if (lane_in_col == 0) {
            for (int t = 0; t < clen; ++t) {
                V_sh[t][col_local] = v_base[(c0 + t) * sv2 + col];
            }
        }
        if (tid < clen) {
            G_sh[tid] = g_base[(c0 + tid) * sb2];
            B_sh[tid] = b_base[(c0 + tid) * sb2];
        }
        __syncthreads();

        // 2. Warp-0 inclusive prefix sum of G_sh[0..clen-1]
        if (warp == 0) {
            float g_val = (lane < clen) ? G_sh[lane] : 0.0f;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
#ifdef GGML_USE_HIP
                float up = __shfl_up(g_val, off, 32);
#else
                float up = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
#endif
                if (lane >= off) g_val += up;
            }
            if (lane < clen) {
                G_sh[lane] = g_val;
                const float eg = expf(g_val);
                ExpG_sh[lane]  = eg;
                BExpG_sh[lane] = B_sh[lane] * eg;
            }
        }
        __syncthreads();

        // Pack state shard to half2 ONCE per chunk for v_dot2_f32_f16
        uint32_t s_h2[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_h2[r] = gdn_pack_h2(s_shard[r].x, s_shard[r].y);
        }

        // 3a. Compute QS = Q @ S while QW_h2 holds Q_h2
        for (int t = 0; t < clen; ++t) {
            float qs_part = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                qs_part = gdn_fdot2(s_h2[r], QW_h2[t][r * 8 + lane_in_col], qs_part);
            }
            const float qs = warp_reduce_sum<8, true>(qs_part);
            if (lane_in_col == 0) {
                QS_sh[t][col_local] = qs;
            }
        }

        // 3b. Compute M_sh = I + L and causal QK_sh using v_dot2_f32_f16
        for (int idx = tid; idx < C * C; idx += 128) {
            const int t = idx >> 5;
            const int j = idx & 31;
            if (t < clen && j < clen) {
                if (j < t) {
                    float kk = 0.0f;
                    float qk = 0.0f;
#pragma unroll 4
                    for (int p = 0; p < D2; ++p) {
                        const uint32_t kj = K_h2[j][p];
                        kk = gdn_fdot2(K_h2[t][p], kj, kk);
                        qk = gdn_fdot2(QW_h2[t][p], kj, qk);
                    }
                    const float g_diff = expf(G_sh[t] - G_sh[j]);
                    M_sh[t][j]  = B_sh[t] * g_diff * kk;
                    QK_sh[t][j] = g_diff * qk;
                } else if (j == t) {
                    float qk = 0.0f;
#pragma unroll 4
                    for (int p = 0; p < D2; ++p) {
                        qk = gdn_fdot2(QW_h2[t][p], K_h2[t][p], qk);
                    }
                    M_sh[t][j]  = 1.0f;
                    QK_sh[t][j] = qk;
                } else {
                    M_sh[t][j]  = 0.0f;
                    QK_sh[t][j] = 0.0f;
                }
            } else {
                M_sh[t][j]  = (t == j) ? 1.0f : 0.0f;
                QK_sh[t][j] = 0.0f;
            }
        }
        __syncthreads();

        // 4. Invert 32x32 unit lower-triangular M_sh via 16x16 Schur complement (4 barriers total!)
        // Warp 0 inverts A = M[0..15][0..15] in registers; Warp 1 simultaneously inverts B = M[16..31][16..31].
        if ((warp == 0 || (warp == 1 && clen > 16)) && lane < 16) {
            const int base = warp * 16;
            const int mlen = (warp == 0) ? ((clen < 16) ? clen : 16) : (clen - 16);
            const int c = lane;
            float inv[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) inv[r] = (r == c) ? 1.0f : 0.0f;
            for (int r = c + 1; r < mlen; ++r) {
                float acc = 0.0f;
                for (int m = c; m < r; ++m) {
                    acc = fmaf(-M_sh[base + r][base + m], inv[m], acc);
                }
                inv[r] = acc;
            }
            for (int r = c + 1; r < mlen; ++r) {
                M_sh[base + r][base + c] = inv[r];
            }
        }
        __syncthreads();

        if (clen > 16) {
            const int blen = clen - 16;
            // T = C @ A^{-1} (blen x 16), 2 elements per thread
            float t_val[2];
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int p = tid + pass * 128;
                const int r = p >> 4;
                const int c = p & 15;
                float acc = 0.0f;
                if (r < blen) {
                    for (int m = c; m < 16; ++m) {
                        acc = fmaf(M_sh[16 + r][m], M_sh[m][c], acc);
                    }
                }
                t_val[pass] = acc;
            }
            __syncthreads();
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int p = tid + pass * 128;
                const int r = p >> 4;
                const int c = p & 15;
                if (r < blen) M_sh[16 + r][c] = t_val[pass];
            }
            __syncthreads();

            // M_bottom_left = -B^{-1} @ T
            float u_val[2];
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int p = tid + pass * 128;
                const int r = p >> 4;
                const int c = p & 15;
                float acc = 0.0f;
                if (r < blen) {
                    for (int m = 0; m <= r; ++m) {
                        acc = fmaf(-M_sh[16 + r][16 + m], M_sh[16 + m][c], acc);
                    }
                }
                u_val[pass] = acc;
            }
            __syncthreads();
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int p = tid + pass * 128;
                const int r = p >> 4;
                const int c = p & 15;
                if (r < blen) M_sh[16 + r][c] = u_val[pass];
            }
            __syncthreads();
        }

        // 5. Compute W_h2[t][p_col] in-place inside QW_h2[t][p_col]
        for (int t = t_hi; t < clen; t += 2) {
            float w0 = 0.0f, w1 = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const float coeff = M_sh[t][j] * BExpG_sh[j];
                const float2 kf = gdn_unpack_h2(K_h2[j][p_col]);
                w0 = fmaf(coeff, kf.x, w0);
                w1 = fmaf(coeff, kf.y, w1);
            }
            QW_h2[t][p_col] = gdn_pack_h2(w0, w1);
        }
        __syncthreads();

        // 6. Compute WS = W @ S (v_dot2_f32_f16) and D_sh = U - WS
        for (int t = 0; t < clen; ++t) {
            float ws_part = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                ws_part = gdn_fdot2(s_h2[r], QW_h2[t][r * 8 + lane_in_col], ws_part);
            }
            const float ws = warp_reduce_sum<8, true>(ws_part);
            if (lane_in_col == 0) {
                float u_val = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    u_val = fmaf(M_sh[t][j] * B_sh[j], V_sh[j][col_local], u_val);
                }
                D_sh[t][col_local] = u_val - ws;
            }
        }
        __syncthreads();

        // 7. Write outputs O and scale D_sh for state update
        const float g_end   = G_sh[clen - 1];
        const float g_decay = expf(g_end);
        if (lane_in_col == 0) {
            for (int t = 0; t < clen; ++t) {
                float acc = ExpG_sh[t] * QS_sh[t][col_local];
                for (int j = 0; j <= t; ++j) {
                    acc = fmaf(QK_sh[t][j], D_sh[j][col_local], acc);
                }
                o_out[(c0 + t) * H * D + col] = acc * scale;
            }
            for (int j = 0; j < clen; ++j) {
                D_sh[j][col_local] *= expf(g_end - G_sh[j]);
            }
        }
        __syncthreads();

        // 8. Update FP32 state S = g_decay * S + K^T @ Delta
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a0 = g_decay * s_shard[r].x;
            float a1 = g_decay * s_shard[r].y;
            const int pidx = r * 8 + lane_in_col;
            for (int j = 0; j < clen; ++j) {
                const float2 kf = gdn_unpack_h2(K_h2[j][pidx]);
                const float  dv = D_sh[j][col_local];
                a0 = fmaf(kf.x, dv, a0);
                a1 = fmaf(kf.y, dv, a1);
            }
            s_shard[r] = make_float2(a0, a1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = r * 16 + lane_in_col * 2;
        s_out[i]     = s_shard[r].x;
        s_out[i + 1] = s_shard[r].y;
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    if constexpr (!KDA && !keep_rs_t && !replay) {
        if (!prologue && S_v == 128 && warp_size == 32 && n_tokens >= 32) {
            static const int wy_gdn_mode = []() {
                const char * env = std::getenv("EMEANS_WY_GDN");
                if (!env || !env[0] || env[0] == '0') return 0;
                return (env[0] == '2') ? 2 : 1; // 1 = Phase 2.2 packed-FP16 C=32, 2 = legacy FP32 C=16
            }();
            if (wy_gdn_mode == 1) {
                dim3 wy_grid(H, n_seqs, 128 / 16);
                dim3 wy_block(32, 4, 1);
                const ggml_cuda_kernel_launch_params wy_params = ggml_cuda_kernel_launch_params(wy_grid, wy_block, 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_wy32_f16_128_cuda, wy_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
                return;
            }
            if (wy_gdn_mode == 2) {
                dim3 wy_grid(H, n_seqs, 128 / 16);
                dim3 wy_block(32, 4, 1);
                const ggml_cuda_kernel_launch_params wy_params = ggml_cuda_kernel_launch_params(wy_grid, wy_block, 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_wy16_128_cuda, wy_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
                return;
            }
        }
        if (!prologue && S_v == 128 && warp_size == 32 && n_tokens <= 4 &&
            (((uintptr_t)q_d | (uintptr_t)k_d | (uintptr_t)s_d | (uintptr_t)state_d) & 15ULL) == 0 &&
            (sq1 & 3) == 0 && (sq2 & 3) == 0 && (sq3 & 3) == 0) {
            constexpr int f4_warps = 4;
            dim3 f4_grid(H, n_seqs, 128 / f4_warps);
            dim3 f4_block(32, f4_warps, 1);
            const ggml_cuda_kernel_launch_params f4_params = ggml_cuda_kernel_launch_params(f4_grid, f4_block, 0, stream);
            ggml_cuda_kernel_launch(gated_delta_net_f4_128_cuda, f4_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
            return;
        }
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const float * q_d = pro ? pro->q     : (const float *) src_q->data;
    const float * k_d = pro ? pro->k     : (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(float);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(float);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (cache != nullptr && cache->norm_dst != nullptr) {
        const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
        GGML_ASSERT(!kda && !keep_rs && S_v == 128 && warp_size == 32 && n_tokens <= 4);
        const uint3 neqk1_magic = init_fastdiv_values(neqk1);
        const uint3 rq3_magic   = init_fastdiv_values(rq3);
        dim3 norm_grid(H, n_seqs, 1);
        dim3 norm_block(32, 16, 1);
        const ggml_cuda_kernel_launch_params norm_params = ggml_cuda_kernel_launch_params(norm_grid, norm_block, 0, stream);
        if (src_pend != nullptr) {
            ggml_cuda_kernel_launch(gated_delta_net_f4_128_norm_cuda<true>, norm_params,
                q_d, k_d, v_d, g_d, b_d, s_d, state_d,
                cache->norm_w, cache->norm_gate, cache->norm_dst,
                H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                cache->sg1, cache->sg2, cache->sg3,
                neqk1_magic, rq3_magic, scale, cache->norm_eps, rep);
        } else {
            ggml_cuda_kernel_launch(gated_delta_net_f4_128_norm_cuda<false>, norm_params,
                q_d, k_d, v_d, g_d, b_d, s_d, state_d,
                cache->norm_w, cache->norm_gate, cache->norm_dst,
                H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                cache->sg1, cache->sg2, cache->sg3,
                neqk1_magic, rq3_magic, scale, cache->norm_eps, rep);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
