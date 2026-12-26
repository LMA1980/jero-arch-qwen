//! `Qwen3.5` (`qwen35`) and `Qwen3.5 MoE` (`qwen35moe`) hybrid 3:1 `Gated-DeltaNet` linear
//! attention + full `QK-norm` `GQA` recipes.

use std::sync::{Mutex, OnceLock};

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType, TensorView};

use crate::cache::{
    CachedDeltaNetLayer, QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache,
};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch,
    apply_per_head_rmsnorm_into, apply_rope_batch, bounds_err, embed_prefill_chunk,
    embed_token_into, ensure_quant_supported, even_head_dim, is_supported_quant,
    l2_norm_heads_inplace, matmul_prequant_any, norm_rows, project_lm_head_prequant,
    resolve_tensor, run_batched_dense_attention_layer, run_gqa_causal_batched, sigmoid_f32,
    validate_prefill_bounds, with_qwen_batch_scratch,
};
use crate::kernels_compat::{
    PreQuantBuffers, gated_deltanet_step, rmsnorm, silu_scalar, softplus_scalar,
};
use crate::qwen3_moe::{
    MoeLayerConfig, MoeOptions, MoeScratch, run_batched_moe_or_dense_ffn_cached, with_moe_scratch,
};

/// Dense `Qwen3.5` (`qwen35`) recipe with 3:1 interleaved `Gated-DeltaNet` linear attention
/// and full `QK-norm` `GQA` layers.
#[derive(Debug, Clone)]
pub struct Qwen35Recipe {
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension.
    pub ffn_dim: usize,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value head count.
    pub n_heads_kv: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Standard `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency (`1_000_000.0`).
    pub rope_theta: f32,
    /// Interval at which full `GQA` layers appear (`4` => 3 linear + 1 full attention).
    pub full_attention_interval: usize,
}

impl Default for Qwen35Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen35Recipe {
    /// Creates a baseline `qwen35` dense hybrid recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 24,
            hidden_dim: 1024,
            ffn_dim: 3584,
            n_heads_q: 8,
            n_heads_kv: 2,
            head_dim: 128,
            vocab_size: 248_320,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            full_attention_interval: 4,
        }
    }

    /// Returns `true` when `layer_idx` executes full `QK-norm` `GQA` instead of `Gated-DeltaNet`.
    #[must_use]
    pub const fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        let interval = if self.full_attention_interval == 0 {
            4
        } else {
            self.full_attention_interval
        };
        (layer_idx + 1) % interval == 0
    }
}

/// Sparse `Qwen3.5 MoE` (`qwen35moe`) recipe combining hybrid `Gated-DeltaNet` linear attention
/// with shared + top-`k` routed experts.
#[derive(Debug, Clone)]
pub struct Qwen35MoeRecipe {
    /// Base hybrid linear/full attention configuration.
    pub base: Qwen35Recipe,
    /// Total number of routed experts.
    pub num_experts: usize,
    /// Active routed experts per token.
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts.
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension.
    pub expert_ffn_dim: usize,
}

impl Default for Qwen35MoeRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen35MoeRecipe {
    /// Creates a baseline `qwen35moe` hybrid `MoE` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: Qwen35Recipe::new(),
            num_experts: 128,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 512,
        }
    }

    const fn moe_cfg(&self) -> MoeLayerConfig {
        MoeLayerConfig {
            num_experts: self.num_experts,
            top_k: self.num_experts_per_tok,
            expert_ffn_dim: self.expert_ffn_dim,
            use_shared: self.num_shared_experts > 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaNetZGate {
    Silu,
    Sigmoid,
}

const MAX_FALLBACK_DELTANET_ENTRIES: usize = 256;
type FallbackDeltaNetKey = (usize, usize, usize);
type FallbackDeltaNetLru = std::collections::VecDeque<(FallbackDeltaNetKey, Vec<f32>)>;

fn fallback_deltanet_store() -> &'static Mutex<FallbackDeltaNetLru> {
    static STORE: OnceLock<Mutex<FallbackDeltaNetLru>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(std::collections::VecDeque::new()))
}

fn sigmoid_clamp(x: f32) -> f32 {
    let clamped = x.clamp(-6.0, 6.0);
    (1.0_f32 / (1.0_f32 + (-clamped).exp())).clamp(0.01, 0.99)
}

fn repeat_kv_for_q_heads(
    kv: &[f32],
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
) -> Vec<f32> {
    if n_heads_kv >= n_heads_q || n_heads_kv == 0 {
        return kv[..n_heads_q * head_dim].to_vec();
    }
    let ratio = (n_heads_q / n_heads_kv).max(1);
    let mut out = Vec::with_capacity(n_heads_q * head_dim);
    for q_h in 0..n_heads_q {
        let kv_h = (q_h / ratio).min(n_heads_kv - 1);
        out.extend_from_slice(&kv[kv_h * head_dim..(kv_h + 1) * head_dim]);
    }
    out
}

fn choose_deltanet_geometry(
    q_dim: usize,
    desired_head_dim: usize,
    max_state_elems: usize,
) -> (usize, usize) {
    let start_d = desired_head_dim.min(q_dim).max(1);
    for d in (1..=start_d).rev() {
        if q_dim % d == 0 && q_dim * d <= max_state_elems {
            return (q_dim / d, d);
        }
    }
    (q_dim.max(1), 1)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[target_feature(enable = "neon")]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "NEON 4-row rectangular Gated-DeltaNet kernel reuses k_h/q_h across 4 state rows"
)]
unsafe fn gated_deltanet_head_step_neon(
    s_h: &mut [f32],
    out_h: &mut [f32],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    decay: f32,
    gate_beta: f32,
    key_head_dim: usize,
    val_head_dim: usize,
) {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vmulq_n_f32, vst1q_f32,
    };

    let chunks = key_head_dim / 4;
    let tail = chunks * 4;
    let pair_end = (chunks / 2) * 8;
    let v_decay = vdupq_n_f32(decay);

    let mut kq_dot = 0.0_f32;
    if val_head_dim >= 4 {
        let mut kq0 = vdupq_n_f32(0.0);
        let mut kq1 = vdupq_n_f32(0.0);
        let mut idx = 0;
        while idx < pair_end {
            // SAFETY: `idx + 8 <= tail <= key_head_dim`.
            unsafe {
                kq0 = vfmaq_f32(
                    kq0,
                    vld1q_f32(k_h.as_ptr().add(idx)),
                    vld1q_f32(q_h.as_ptr().add(idx)),
                );
                kq1 = vfmaq_f32(
                    kq1,
                    vld1q_f32(k_h.as_ptr().add(idx + 4)),
                    vld1q_f32(q_h.as_ptr().add(idx + 4)),
                );
            }
            idx += 8;
        }
        while idx < tail {
            // SAFETY: `idx + 4 <= tail <= key_head_dim`.
            unsafe {
                kq0 = vfmaq_f32(
                    kq0,
                    vld1q_f32(k_h.as_ptr().add(idx)),
                    vld1q_f32(q_h.as_ptr().add(idx)),
                );
            }
            idx += 4;
        }
        kq_dot = vaddvq_f32(vaddq_f32(kq0, kq1));
        for i in tail..key_head_dim {
            kq_dot = k_h[i].mul_add(q_h[i], kq_dot);
        }
    }

    let mut row = 0_usize;
    while row + 4 <= val_head_dim {
        let s0_ptr = s_h.as_mut_ptr().wrapping_add(row * key_head_dim);
        let s1_ptr = s0_ptr.wrapping_add(key_head_dim);
        let s2_ptr = s1_ptr.wrapping_add(key_head_dim);
        let s3_ptr = s2_ptr.wrapping_add(key_head_dim);
        let mut dk0 = vdupq_n_f32(0.0);
        let mut dk1 = vdupq_n_f32(0.0);
        let mut dk2 = vdupq_n_f32(0.0);
        let mut dk3 = vdupq_n_f32(0.0);
        let mut dq0 = vdupq_n_f32(0.0);
        let mut dq1 = vdupq_n_f32(0.0);
        let mut dq2 = vdupq_n_f32(0.0);
        let mut dq3 = vdupq_n_f32(0.0);
        let mut idx = 0_usize;
        while idx < tail {
            // SAFETY: `row + 4 <= val_head_dim` and `idx + 4 <= tail <= key_head_dim`.
            unsafe {
                let kv = vld1q_f32(k_h.as_ptr().add(idx));
                let qv = vld1q_f32(q_h.as_ptr().add(idx));
                let s0 = vld1q_f32(s0_ptr.add(idx));
                let s1 = vld1q_f32(s1_ptr.add(idx));
                let s2 = vld1q_f32(s2_ptr.add(idx));
                let s3 = vld1q_f32(s3_ptr.add(idx));
                dk0 = vfmaq_f32(dk0, s0, kv);
                dq0 = vfmaq_f32(dq0, s0, qv);
                dk1 = vfmaq_f32(dk1, s1, kv);
                dq1 = vfmaq_f32(dq1, s1, qv);
                dk2 = vfmaq_f32(dk2, s2, kv);
                dq2 = vfmaq_f32(dq2, s2, qv);
                dk3 = vfmaq_f32(dk3, s3, kv);
                dq3 = vfmaq_f32(dq3, s3, qv);
            }
            idx += 4;
        }
        let mut s_dk0 = vaddvq_f32(dk0);
        let mut s_dk1 = vaddvq_f32(dk1);
        let mut s_dk2 = vaddvq_f32(dk2);
        let mut s_dk3 = vaddvq_f32(dk3);
        let mut s_dq0 = vaddvq_f32(dq0);
        let mut s_dq1 = vaddvq_f32(dq1);
        let mut s_dq2 = vaddvq_f32(dq2);
        let mut s_dq3 = vaddvq_f32(dq3);
        for i in tail..key_head_dim {
            let kv = k_h[i];
            let qv = q_h[i];
            // SAFETY: `row + 4 <= val_head_dim` and `i < key_head_dim`.
            unsafe {
                let e0 = *s0_ptr.add(i);
                let e1 = *s1_ptr.add(i);
                let e2 = *s2_ptr.add(i);
                let e3 = *s3_ptr.add(i);
                s_dk0 = e0.mul_add(kv, s_dk0);
                s_dq0 = e0.mul_add(qv, s_dq0);
                s_dk1 = e1.mul_add(kv, s_dk1);
                s_dq1 = e1.mul_add(qv, s_dq1);
                s_dk2 = e2.mul_add(kv, s_dk2);
                s_dq2 = e2.mul_add(qv, s_dq2);
                s_dk3 = e3.mul_add(kv, s_dk3);
                s_dq3 = e3.mul_add(qv, s_dq3);
            }
        }
        let d0 = gate_beta * (v_h[row] - s_dk0 * decay);
        let d1 = gate_beta * (v_h[row + 1] - s_dk1 * decay);
        let d2 = gate_beta * (v_h[row + 2] - s_dk2 * decay);
        let d3 = gate_beta * (v_h[row + 3] - s_dk3 * decay);
        out_h[row] = decay.mul_add(s_dq0, d0 * kq_dot);
        out_h[row + 1] = decay.mul_add(s_dq1, d1 * kq_dot);
        out_h[row + 2] = decay.mul_add(s_dq2, d2 * kq_dot);
        out_h[row + 3] = decay.mul_add(s_dq3, d3 * kq_dot);
        let vd0 = vdupq_n_f32(d0);
        let vd1 = vdupq_n_f32(d1);
        let vd2 = vdupq_n_f32(d2);
        let vd3 = vdupq_n_f32(d3);
        idx = 0;
        while idx < tail {
            // SAFETY: `row + 4 <= val_head_dim` and `idx + 4 <= tail <= key_head_dim`.
            unsafe {
                let kv = vld1q_f32(k_h.as_ptr().add(idx));
                let s0 = vld1q_f32(s0_ptr.add(idx));
                let s1 = vld1q_f32(s1_ptr.add(idx));
                let s2 = vld1q_f32(s2_ptr.add(idx));
                let s3 = vld1q_f32(s3_ptr.add(idx));
                vst1q_f32(s0_ptr.add(idx), vfmaq_f32(vmulq_f32(s0, v_decay), kv, vd0));
                vst1q_f32(s1_ptr.add(idx), vfmaq_f32(vmulq_f32(s1, v_decay), kv, vd1));
                vst1q_f32(s2_ptr.add(idx), vfmaq_f32(vmulq_f32(s2, v_decay), kv, vd2));
                vst1q_f32(s3_ptr.add(idx), vfmaq_f32(vmulq_f32(s3, v_decay), kv, vd3));
            }
            idx += 4;
        }
        #[expect(
            clippy::needless_range_loop,
            reason = "updates 4 raw state row pointers at matching column offset"
        )]
        for i in tail..key_head_dim {
            let kv = k_h[i];
            // SAFETY: `row + 4 <= val_head_dim` and `i < key_head_dim`.
            unsafe {
                *s0_ptr.add(i) = (*s0_ptr.add(i)).mul_add(decay, d0 * kv);
                *s1_ptr.add(i) = (*s1_ptr.add(i)).mul_add(decay, d1 * kv);
                *s2_ptr.add(i) = (*s2_ptr.add(i)).mul_add(decay, d2 * kv);
                *s3_ptr.add(i) = (*s3_ptr.add(i)).mul_add(decay, d3 * kv);
            }
        }
        row += 4;
    }

    for (r_off, &v_row) in v_h.iter().enumerate().take(val_head_dim).skip(row) {
        let s_row = &mut s_h[r_off * key_head_dim..(r_off + 1) * key_head_dim];
        let mut dot_k_vec0 = vdupq_n_f32(0.0);
        let mut dot_k_vec1 = vdupq_n_f32(0.0);
        let mut idx = 0;
        while idx < pair_end {
            // SAFETY: idx + 8 <= tail <= key_head_dim == s_row.len() == k_h.len().
            unsafe {
                let s0 = vld1q_f32(s_row.as_ptr().add(idx));
                let k0 = vld1q_f32(k_h.as_ptr().add(idx));
                let s1 = vld1q_f32(s_row.as_ptr().add(idx + 4));
                let k1 = vld1q_f32(k_h.as_ptr().add(idx + 4));
                dot_k_vec0 = vfmaq_f32(dot_k_vec0, s0, k0);
                dot_k_vec1 = vfmaq_f32(dot_k_vec1, s1, k1);
            }
            idx += 8;
        }
        while idx < tail {
            // SAFETY: idx + 4 <= tail <= key_head_dim.
            unsafe {
                let s0 = vld1q_f32(s_row.as_ptr().add(idx));
                let k0 = vld1q_f32(k_h.as_ptr().add(idx));
                dot_k_vec0 = vfmaq_f32(dot_k_vec0, s0, k0);
            }
            idx += 4;
        }
        let mut dot_k = vaddvq_f32(vaddq_f32(dot_k_vec0, dot_k_vec1));
        for i in tail..key_head_dim {
            dot_k = s_row[i].mul_add(k_h[i], dot_k);
        }

        let delta = gate_beta * (v_row - dot_k * decay);
        let v_delta = vdupq_n_f32(delta);
        let mut out_vec0 = vdupq_n_f32(0.0);
        let mut out_vec1 = vdupq_n_f32(0.0);
        idx = 0;
        while idx < pair_end {
            // SAFETY: idx + 8 <= tail <= key_head_dim == s_row.len() == k_h.len() == q_h.len().
            unsafe {
                let s0 = vld1q_f32(s_row.as_ptr().add(idx));
                let k0 = vld1q_f32(k_h.as_ptr().add(idx));
                let q0 = vld1q_f32(q_h.as_ptr().add(idx));
                let n0 = vfmaq_f32(vmulq_f32(s0, v_decay), k0, v_delta);
                vst1q_f32(s_row.as_mut_ptr().add(idx), n0);
                out_vec0 = vfmaq_f32(out_vec0, n0, q0);

                let s1 = vld1q_f32(s_row.as_ptr().add(idx + 4));
                let k1 = vld1q_f32(k_h.as_ptr().add(idx + 4));
                let q1 = vld1q_f32(q_h.as_ptr().add(idx + 4));
                let n1 = vfmaq_f32(vmulq_f32(s1, v_decay), k1, v_delta);
                vst1q_f32(s_row.as_mut_ptr().add(idx + 4), n1);
                out_vec1 = vfmaq_f32(out_vec1, n1, q1);
            }
            idx += 8;
        }
        while idx < tail {
            // SAFETY: idx + 4 <= tail <= key_head_dim.
            unsafe {
                let s0 = vld1q_f32(s_row.as_ptr().add(idx));
                let k0 = vld1q_f32(k_h.as_ptr().add(idx));
                let q0 = vld1q_f32(q_h.as_ptr().add(idx));
                let n0 = vfmaq_f32(vmulq_n_f32(s0, decay), k0, v_delta);
                vst1q_f32(s_row.as_mut_ptr().add(idx), n0);
                out_vec0 = vfmaq_f32(out_vec0, n0, q0);
            }
            idx += 4;
        }
        let mut out_acc = vaddvq_f32(vaddq_f32(out_vec0, out_vec1));
        for i in tail..key_head_dim {
            let next_val = s_row[i].mul_add(decay, delta * k_h[i]);
            s_row[i] = next_val;
            out_acc = next_val.mul_add(q_h[i], out_acc);
        }
        out_h[r_off] = out_acc;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-head rectangular Gated-DeltaNet recurrence step"
)]
fn gated_deltanet_head_step(
    s_h: &mut [f32],
    out_h: &mut [f32],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    decay: f32,
    gate_beta: f32,
    key_head_dim: usize,
    val_head_dim: usize,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: `cfg(target_feature = "neon")` guarantees NEON availability.
        unsafe {
            gated_deltanet_head_step_neon(
                s_h,
                out_h,
                q_h,
                k_h,
                v_h,
                decay,
                gate_beta,
                key_head_dim,
                val_head_dim,
            );
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    for (row, &v_row) in v_h.iter().enumerate().take(val_head_dim) {
        let s_row = &mut s_h[row * key_head_dim..(row + 1) * key_head_dim];
        let retrieved = crate::kernels_compat::dot_product_f32(s_row, k_h) * decay;
        let delta = gate_beta * (v_row - retrieved);
        let mut out_acc = 0.0_f32;
        for ((entry, &kv), &qv) in s_row.iter_mut().zip(k_h.iter()).zip(q_h.iter()) {
            let next_val = entry.mul_add(decay, delta * kv);
            *entry = next_val;
            out_acc = next_val.mul_add(qv, out_acc);
        }
        out_h[row] = out_acc;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "head-outer multi-step rectangular Gated-DeltaNet kernel avoids per-token Rayon barriers"
)]
fn gated_deltanet_seq_rect(
    state: &mut [f32],
    head_out_major: &mut [f32],
    q_all: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    decay_all: &[f32],
    beta_all: &[f32],
    m: usize,
    key_head_count: usize,
    val_head_count: usize,
    key_head_dim: usize,
    val_head_dim: usize,
) {
    let group_size = (val_head_count / key_head_count.max(1)).max(1);
    let head_state_len = val_head_dim * key_head_dim;
    let key_dim = key_head_count * key_head_dim;
    let value_dim = val_head_count * val_head_dim;
    let head_out_stride = m * val_head_dim;
    let kh_max = key_head_count.saturating_sub(1);

    let run_head = |vh: usize, s_h: &mut [f32], h_out: &mut [f32]| {
        let kh = (vh / group_size).min(kh_max);
        let k_off = kh * key_head_dim;
        let v_off = vh * val_head_dim;
        for t in 0..m {
            let qk_base = t * key_dim + k_off;
            let v_base = t * value_dim + v_off;
            let g_idx = t * val_head_count + vh;
            gated_deltanet_head_step(
                s_h,
                &mut h_out[t * val_head_dim..(t + 1) * val_head_dim],
                &q_all[qk_base..qk_base + key_head_dim],
                &k_all[qk_base..qk_base + key_head_dim],
                &v_all[v_base..v_base + val_head_dim],
                decay_all[g_idx],
                beta_all[g_idx],
                key_head_dim,
                val_head_dim,
            );
        }
    };

    #[cfg(not(miri))]
    if val_head_count >= 4
        && head_state_len > 0
        && val_head_dim > 0
        && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        #[cfg(feature = "with-kernels")]
        {
            let state_addr = state.as_mut_ptr() as usize;
            let out_addr = head_out_major.as_mut_ptr() as usize;
            let dispatched = jero_kernels_rvv::try_parallel_for_m5(val_head_count, |vh| {
                // SAFETY: Each `vh` owns disjoint state and `head_out_major` slices.
                let (s_h, h_out) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(
                            (state_addr as *mut f32).add(vh * head_state_len),
                            head_state_len,
                        ),
                        core::slice::from_raw_parts_mut(
                            (out_addr as *mut f32).add(vh * head_out_stride),
                            head_out_stride,
                        ),
                    )
                };
                run_head(vh, s_h, h_out);
            });
            if dispatched {
                return;
            }
        }
        state[..val_head_count * head_state_len]
            .par_chunks_exact_mut(head_state_len)
            .zip(
                head_out_major[..val_head_count * head_out_stride]
                    .par_chunks_exact_mut(head_out_stride),
            )
            .enumerate()
            .for_each(|(vh, (s_h, h_out))| run_head(vh, s_h, h_out));
        return;
    }

    for vh in 0..val_head_count {
        run_head(
            vh,
            &mut state[vh * head_state_len..(vh + 1) * head_state_len],
            &mut head_out_major[vh * head_out_stride..(vh + 1) * head_out_stride],
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "rectangular Gated-DeltaNet kernel supports head_k_dim != head_v_dim and GQA head grouping"
)]
fn gated_deltanet_step_rect(
    state: &mut [f32],
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay_gate: &[f32],
    beta: &[f32],
    key_head_count: usize,
    val_head_count: usize,
    key_head_dim: usize,
    val_head_dim: usize,
) {
    let group_size = (val_head_count / key_head_count.max(1)).max(1);
    let head_state_len = val_head_dim * key_head_dim;
    let kh_max = key_head_count.saturating_sub(1);

    #[cfg(not(miri))]
    if val_head_count >= 4
        && head_state_len > 0
        && val_head_dim > 0
        && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        #[cfg(feature = "with-kernels")]
        {
            let state_addr = state.as_mut_ptr() as usize;
            let out_addr = out.as_mut_ptr() as usize;
            let dispatched = jero_kernels_rvv::try_parallel_for_m5(val_head_count, |vh| {
                let kh = (vh / group_size).min(kh_max);
                // SAFETY: Each `vh` owns disjoint state and output head slices.
                let (s_h, out_h) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(
                            (state_addr as *mut f32).add(vh * head_state_len),
                            head_state_len,
                        ),
                        core::slice::from_raw_parts_mut(
                            (out_addr as *mut f32).add(vh * val_head_dim),
                            val_head_dim,
                        ),
                    )
                };
                gated_deltanet_head_step(
                    s_h,
                    out_h,
                    &q[kh * key_head_dim..(kh + 1) * key_head_dim],
                    &k[kh * key_head_dim..(kh + 1) * key_head_dim],
                    &v[vh * val_head_dim..(vh + 1) * val_head_dim],
                    decay_gate[vh],
                    beta[vh],
                    key_head_dim,
                    val_head_dim,
                );
            });
            if dispatched {
                return;
            }
        }
        state[..val_head_count * head_state_len]
            .par_chunks_exact_mut(head_state_len)
            .zip(out[..val_head_count * val_head_dim].par_chunks_exact_mut(val_head_dim))
            .enumerate()
            .for_each(|(vh, (s_h, out_h))| {
                let kh = (vh / group_size).min(kh_max);
                gated_deltanet_head_step(
                    s_h,
                    out_h,
                    &q[kh * key_head_dim..(kh + 1) * key_head_dim],
                    &k[kh * key_head_dim..(kh + 1) * key_head_dim],
                    &v[vh * val_head_dim..(vh + 1) * val_head_dim],
                    decay_gate[vh],
                    beta[vh],
                    key_head_dim,
                    val_head_dim,
                );
            });
        return;
    }

    for vh in 0..val_head_count {
        let kh = (vh / group_size).min(kh_max);
        gated_deltanet_head_step(
            &mut state[vh * head_state_len..(vh + 1) * head_state_len],
            &mut out[vh * val_head_dim..(vh + 1) * val_head_dim],
            &q[kh * key_head_dim..(kh + 1) * key_head_dim],
            &k[kh * key_head_dim..(kh + 1) * key_head_dim],
            &v[vh * val_head_dim..(vh + 1) * val_head_dim],
            decay_gate[vh],
            beta[vh],
            key_head_dim,
            val_head_dim,
        );
    }
}

struct LegacyDeltaNetBatch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    decay_gate: Vec<f32>,
    beta: Vec<f32>,
    eff_heads: usize,
    eff_head_dim: usize,
    state_len: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "legacy DeltaNet batch projection requires arch/spec, bounds, prequant scratch, and weights"
)]
fn project_legacy_deltanet_batch(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    norm_chunk: &[f32],
    max_state_elems: usize,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<LegacyDeltaNetBatch, K3Error> {
    let hidden_dim = spec.hidden_dim;
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    let (eff_heads, eff_head_dim) = choose_deltanet_geometry(q_dim, head_d_even, max_state_elems);
    let state_len = eff_heads * eff_head_dim * eff_head_dim;
    if max_state_elems < state_len {
        return Err(bounds_err(
            "deltanet_state",
            0,
            state_len.saturating_mul(size_of::<f32>()),
            max_state_elems.saturating_mul(size_of::<f32>()),
            format!(
                "DeltaNet layer {layer} state buffer length {max_state_elems} < required {state_len}"
            ),
        ));
    }

    let q_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_q.weight"),
        &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
    )?;
    let k_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_k.weight"),
        &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
    )?;
    let v_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_v.weight"),
        &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
    )?;
    let decay_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.ssm_a.weight"),
        &[&format!("blk.{layer}.ssm_a")],
    )?;
    let beta_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.ssm_beta.weight"),
        &[&format!("blk.{layer}.ssm_beta")],
    )?;
    for v in [&q_view, &k_view, &v_view, &decay_view, &beta_view] {
        ensure_quant_supported(arch, v)?;
    }

    prequant.begin_batch(m, hidden_dim);
    let mut q = vec![0.0_f32; m * q_dim];
    let mut k_raw = vec![0.0_f32; m * kv_dim];
    let mut v_raw = vec![0.0_f32; m * kv_dim];
    let mut raw_decay = vec![0.0_f32; m * eff_heads];
    let mut raw_beta = vec![0.0_f32; m * eff_heads];
    for (out, view) in [
        (&mut q[..], &q_view),
        (&mut k_raw[..], &k_view),
        (&mut v_raw[..], &v_view),
        (&mut raw_decay[..], &decay_view),
        (&mut raw_beta[..], &beta_view),
    ] {
        matmul_prequant_any(out, view, norm_chunk, prequant, m)?;
    }

    let k = (0..m)
        .flat_map(|t| {
            repeat_kv_for_q_heads(
                &k_raw[t * kv_dim..(t + 1) * kv_dim],
                spec.n_heads_q,
                spec.n_heads_kv,
                head_d_even,
            )
        })
        .collect();
    let v = (0..m)
        .flat_map(|t| {
            repeat_kv_for_q_heads(
                &v_raw[t * kv_dim..(t + 1) * kv_dim],
                spec.n_heads_q,
                spec.n_heads_kv,
                head_d_even,
            )
        })
        .collect();

    Ok(LegacyDeltaNetBatch {
        q,
        k,
        v,
        decay_gate: raw_decay.into_iter().map(sigmoid_clamp).collect(),
        beta: raw_beta.into_iter().map(sigmoid_clamp).collect(),
        eff_heads,
        eff_head_dim,
        state_len,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "legacy DeltaNet runner operates across spec, batch bounds, cache, scratch, KV slice, and weights"
)]
pub(crate) fn run_legacy_deltanet_batch(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        spec.rms_eps,
    )?;

    let batch = project_legacy_deltanet_batch(
        arch,
        spec,
        layer,
        m,
        &bs.norm[..m * hidden_dim],
        layer_kv.len(),
        &mut bs.prequant,
        weights,
    )?;
    let q_dim = spec.n_heads_q * even_head_dim(spec.head_dim);
    let mut out_all = vec![0.0_f32; m * q_dim];
    let state = &mut layer_kv[..batch.state_len];
    if start_pos == 0 {
        state.fill(0.0);
    }
    for t in 0..m {
        let eh = batch.eff_heads;
        gated_deltanet_step(
            state,
            &mut out_all[t * q_dim..(t + 1) * q_dim],
            &batch.q[t * q_dim..(t + 1) * q_dim],
            &batch.k[t * q_dim..(t + 1) * q_dim],
            &batch.v[t * q_dim..(t + 1) * q_dim],
            &batch.decay_gate[t * eh..(t + 1) * eh],
            &batch.beta[t * eh..(t + 1) * eh],
            eh,
            batch.eff_head_dim,
        )?;
    }

    let o_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
    )?;
    ensure_quant_supported(arch, &o_view)?;
    bs.prequant.begin_batch(m, q_dim);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &o_view,
        &out_all,
        &mut bs.prequant,
        m,
    )?;
    for (h, &r) in bs.hidden[..m * hidden_dim]
        .iter_mut()
        .zip(bs.proj[..m * hidden_dim].iter())
    {
        *h += r;
    }
    Ok(())
}

struct GgufDeltaNetGeom {
    n_k_heads: usize,
    n_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    d_conv: usize,
}

fn infer_gguf_deltanet_geom(
    spec: DenseAttnLayerSpec,
    layer: usize,
    dn: &CachedDeltaNetLayer,
    ssm_out: &TensorView<'_>,
    weights: &dyn ModelWeights,
) -> Result<GgufDeltaNetGeom, K3Error> {
    let hidden_dim = spec.hidden_dim;
    let n_v_heads = dn.ssm_a.len().max(1);
    let value_dim = ssm_out.num_elements() / hidden_dim.max(1);
    if value_dim < n_v_heads || value_dim % n_v_heads != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen35".to_owned(),
            reason: format!(
                "invalid DeltaNet value_dim={value_dim} for n_v_heads={n_v_heads} (must be divisible and >= n_v_heads)"
            ),
        });
    }
    let head_v_dim = value_dim / n_v_heads;
    let (d_conv, conv_dim) = if let Some(conv) = &dn.ssm_conv1d {
        let k = dn.ssm_conv1d_shape[0].min(dn.ssm_conv1d_shape[1]).max(1);
        (k, conv.len() / k)
    } else if let Ok(v) = resolve_tensor(weights, &format!("blk.{layer}.attn_qkv.weight"), &[]) {
        (1, v.num_elements() / hidden_dim.max(1))
    } else if let Ok(v) = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_qkv_gate.weight"),
        &[&format!("blk.{layer}.attn_qkvz.weight")],
    ) {
        (
            1,
            (v.num_elements() / hidden_dim.max(1)).saturating_sub(value_dim),
        )
    } else if let Ok(v) = resolve_tensor(weights, &format!("blk.{layer}.ssm_in.weight"), &[]) {
        let total = v.num_elements() / hidden_dim.max(1);
        let has_sep_ba = weights.contains_tensor(&format!("blk.{layer}.ssm_ba.weight"))
            || weights.contains_tensor(&format!("blk.{layer}.ssm_beta_alpha.weight"))
            || weights.contains_tensor(&format!("blk.{layer}.ssm_beta.weight"));
        let extra = if has_sep_ba { 0 } else { 2 * n_v_heads };
        (1, total.saturating_sub(value_dim + extra))
    } else {
        (1, value_dim * 3)
    };
    if conv_dim <= value_dim || (conv_dim - value_dim) % 2 != 0 {
        return Err(bounds_err(
            "ssm_conv1d",
            0,
            conv_dim,
            value_dim,
            format!("invalid Gated-DeltaNet conv_dim={conv_dim} for value_dim={value_dim}"),
        ));
    }
    let key_dim = (conv_dim - value_dim) / 2;
    let hd_spec = even_head_dim(spec.head_dim);
    let (key_head_cnt, key_dim_per_head) = if key_dim % head_v_dim == 0
        && (key_dim / head_v_dim) <= n_v_heads
        && n_v_heads % (key_dim / head_v_dim) == 0
    {
        (key_dim / head_v_dim, head_v_dim)
    } else if hd_spec > 0
        && key_dim % hd_spec == 0
        && (key_dim / hd_spec) <= n_v_heads
        && n_v_heads % (key_dim / hd_spec) == 0
    {
        (key_dim / hd_spec, hd_spec)
    } else if key_dim % n_v_heads == 0 {
        (n_v_heads, key_dim / n_v_heads)
    } else if spec.n_heads_kv > 0
        && key_dim % spec.n_heads_kv == 0
        && n_v_heads % spec.n_heads_kv == 0
    {
        (spec.n_heads_kv, key_dim / spec.n_heads_kv)
    } else {
        (1, key_dim)
    };
    Ok(GgufDeltaNetGeom {
        n_k_heads: key_head_cnt,
        n_v_heads,
        head_k_dim: key_dim_per_head,
        head_v_dim,
        key_dim,
        value_dim,
        conv_dim,
        d_conv,
    })
}

struct GgufDeltaNetInputs<'a> {
    qkv: &'a [f32],
    z: &'a [f32],
    beta_raw: &'a [f32],
    alpha_raw: &'a [f32],
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "GGUF DeltaNet projection resolves merged/split schema tensors using cached names and scratch"
)]
fn project_gguf_deltanet_inputs<'a>(
    arch: &str,
    dn: &CachedDeltaNetLayer,
    hidden_dim: usize,
    geom: &GgufDeltaNetGeom,
    m: usize,
    norm_chunk: &[f32],
    prequant: &mut PreQuantBuffers,
    combined_buf: &'a mut Vec<f32>,
    qkv_buf: &'a mut Vec<f32>,
    z_buf: &'a mut Vec<f32>,
    ba_buf: &'a mut Vec<f32>,
    beta_buf: &'a mut Vec<f32>,
    alpha_buf: &'a mut Vec<f32>,
    weights: &dyn ModelWeights,
) -> Result<GgufDeltaNetInputs<'a>, K3Error> {
    let qkv_len = m * geom.conv_dim;
    let z_len = m * geom.value_dim;
    let ba_single_len = m * geom.n_v_heads;
    if qkv_buf.len() < qkv_len {
        qkv_buf.resize(qkv_len, 0.0_f32);
    }
    if z_buf.len() < z_len {
        z_buf.resize(z_len, 0.0_f32);
    }
    if beta_buf.len() < ba_single_len {
        beta_buf.resize(ba_single_len, 0.0_f32);
    }
    if alpha_buf.len() < ba_single_len {
        alpha_buf.resize(ba_single_len, 0.0_f32);
    }
    let qkv = &mut qkv_buf[..qkv_len];
    let z = &mut z_buf[..z_len];
    let beta_raw = &mut beta_buf[..ba_single_len];
    let alpha_raw = &mut alpha_buf[..ba_single_len];
    let mut has_ba_from_ssm_in = false;

    prequant.begin_batch(m, hidden_dim);
    if let Some(ssm_in_name) = &dn.ssm_in_name {
        let ssm_in = weights.tensor(ssm_in_name)?;
        ensure_quant_supported(arch, &ssm_in)?;
        let out_dim = ssm_in.num_elements() / hidden_dim;
        let min_out = geom.conv_dim.saturating_add(geom.value_dim);
        if out_dim < min_out {
            return Err(K3Error::TensorBoundsError {
                tensor_name: ssm_in_name.clone(),
                offset: 0,
                byte_len: min_out,
                buffer_len: out_dim,
                reason: format!("ssm_in out_dim={out_dim} < conv_dim+value_dim ({min_out})"),
            });
        }
        let comb_len = m * out_dim;
        if combined_buf.len() < comb_len {
            combined_buf.resize(comb_len, 0.0_f32);
        }
        let combined = &mut combined_buf[..comb_len];
        matmul_prequant_any(combined, &ssm_in, norm_chunk, prequant, m)?;
        let has_ba = out_dim >= geom.conv_dim + geom.value_dim + 2 * geom.n_v_heads;
        for t in 0..m {
            let row = &combined[t * out_dim..(t + 1) * out_dim];
            qkv[t * geom.conv_dim..(t + 1) * geom.conv_dim].copy_from_slice(&row[..geom.conv_dim]);
            z[t * geom.value_dim..(t + 1) * geom.value_dim]
                .copy_from_slice(&row[geom.conv_dim..geom.conv_dim + geom.value_dim]);
            if has_ba {
                let off = geom.conv_dim + geom.value_dim;
                beta_raw[t * geom.n_v_heads..(t + 1) * geom.n_v_heads]
                    .copy_from_slice(&row[off..off + geom.n_v_heads]);
                alpha_raw[t * geom.n_v_heads..(t + 1) * geom.n_v_heads]
                    .copy_from_slice(&row[off + geom.n_v_heads..off + 2 * geom.n_v_heads]);
            }
        }
        has_ba_from_ssm_in = has_ba;
    } else if let Some(qkvz_name) = &dn.attn_qkvz_name {
        let qkvz = weights.tensor(qkvz_name)?;
        ensure_quant_supported(arch, &qkvz)?;
        let row_w = geom.conv_dim + geom.value_dim;
        let comb_len = m * row_w;
        if combined_buf.len() < comb_len {
            combined_buf.resize(comb_len, 0.0_f32);
        }
        let combined = &mut combined_buf[..comb_len];
        matmul_prequant_any(combined, &qkvz, norm_chunk, prequant, m)?;
        for t in 0..m {
            let row = &combined[t * row_w..(t + 1) * row_w];
            qkv[t * geom.conv_dim..(t + 1) * geom.conv_dim].copy_from_slice(&row[..geom.conv_dim]);
            z[t * geom.value_dim..(t + 1) * geom.value_dim].copy_from_slice(&row[geom.conv_dim..]);
        }
    } else {
        let w_qkv = resolve_tensor(weights, &dn.attn_qkv_name, &[])?;
        let w_z = resolve_tensor(weights, &dn.attn_gate_name, &[])?;
        ensure_quant_supported(arch, &w_qkv)?;
        ensure_quant_supported(arch, &w_z)?;
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let dn_mps_ok = {
            let mut specs = [(&w_qkv, &mut qkv[..]), (&w_z, &mut z[..])];
            jero_kernels_rvv::try_mps_gemm_quant_group_nt(m, hidden_dim, norm_chunk, &mut specs)
        };
        #[cfg(not(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        )))]
        let dn_mps_ok = false;
        if !dn_mps_ok {
            matmul_prequant_any(qkv, &w_qkv, norm_chunk, prequant, m)?;
            matmul_prequant_any(z, &w_z, norm_chunk, prequant, m)?;
        }
    }

    if let Some(ba_name) = &dn.ssm_ba_name {
        let w_ba = weights.tensor(ba_name)?;
        ensure_quant_supported(arch, &w_ba)?;
        let ba_len = m * 2 * geom.n_v_heads;
        if ba_buf.len() < ba_len {
            ba_buf.resize(ba_len, 0.0_f32);
        }
        let ba = &mut ba_buf[..ba_len];
        matmul_prequant_any(ba, &w_ba, norm_chunk, prequant, m)?;
        for t in 0..m {
            let row = &ba[t * 2 * geom.n_v_heads..(t + 1) * 2 * geom.n_v_heads];
            beta_raw[t * geom.n_v_heads..(t + 1) * geom.n_v_heads]
                .copy_from_slice(&row[..geom.n_v_heads]);
            alpha_raw[t * geom.n_v_heads..(t + 1) * geom.n_v_heads]
                .copy_from_slice(&row[geom.n_v_heads..]);
        }
    } else if !has_ba_from_ssm_in {
        let w_beta = resolve_tensor(weights, &dn.ssm_beta_name, &[])?;
        let w_alpha = resolve_tensor(weights, &dn.ssm_alpha_name, &[])?;
        ensure_quant_supported(arch, &w_beta)?;
        ensure_quant_supported(arch, &w_alpha)?;
        matmul_prequant_any(beta_raw, &w_beta, norm_chunk, prequant, m)?;
        matmul_prequant_any(alpha_raw, &w_alpha, norm_chunk, prequant, m)?;
    }

    Ok(GgufDeltaNetInputs {
        qkv,
        z,
        beta_raw,
        alpha_raw,
    })
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
unsafe fn exp_neg_neon(vx: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vaddq_s32, vbslq_f32, vcgtq_f32, vcltq_f32, vcvtaq_s32_f32, vcvtq_f32_s32, vdupq_n_f32,
        vdupq_n_s32, vfmaq_f32, vfmsq_f32, vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32,
        vreinterpretq_f32_s32, vshlq_n_s32,
    };
    // SAFETY: Pure NEON polynomial approximation matching `softmax_row_inplace_neon`.
    unsafe {
        let raw = vnegq_f32(vx);
        let v_min_x = vdupq_n_f32(-88.0_f32);
        let v_max_x = vdupq_n_f32(88.0_f32);
        let clamped = vminq_f32(vmaxq_f32(raw, v_min_x), v_max_x);
        let v_one = vdupq_n_f32(1.0_f32);
        let k_i = vcvtaq_s32_f32(vmulq_f32(clamped, vdupq_n_f32(core::f32::consts::LOG2_E)));
        let k_f = vcvtq_f32_s32(k_i);
        let rem = vfmsq_f32(
            vfmsq_f32(clamped, k_f, vdupq_n_f32(0.693_145_75_f32)),
            k_f,
            vdupq_n_f32(1.428_606_8e-6_f32),
        );
        let mut poly = vfmaq_f32(
            vdupq_n_f32(1.0_f32 / 120.0_f32),
            vdupq_n_f32(1.0_f32 / 720.0_f32),
            rem,
        );
        poly = vfmaq_f32(vdupq_n_f32(1.0_f32 / 24.0_f32), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(1.0_f32 / 6.0_f32), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(0.5_f32), poly, rem);
        poly = vfmaq_f32(v_one, poly, rem);
        poly = vfmaq_f32(v_one, poly, rem);
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_i, vdupq_n_s32(127))));
        let finite = vbslq_f32(
            vcltq_f32(raw, v_min_x),
            vdupq_n_f32(0.0),
            vmulq_f32(poly, pow2),
        );
        vbslq_f32(vcgtq_f32(raw, v_max_x), vdupq_n_f32(f32::INFINITY), finite)
    }
}

#[inline]
fn silu_slice_fast(out: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        use core::arch::aarch64::{vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vst1q_f32};
        let len = out.len();
        #[allow(unused_mut)]
        let mut i = 0_usize;
        // SAFETY: NEON mandatory on aarch64; all loads/stores stay `< len`.
        unsafe {
            let v_one = vdupq_n_f32(1.0_f32);
            let p = out.as_mut_ptr();
            while i + 4 <= len {
                let vx = vld1q_f32(p.add(i));
                let denom = vaddq_f32(v_one, exp_neg_neon(vx));
                vst1q_f32(p.add(i), vdivq_f32(vx, denom));
                i += 4;
            }
        }
        for v in &mut out[i..] {
            *v = silu_scalar(*v);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    for v in out.iter_mut() {
        *v = silu_scalar(*v);
    }
}

#[inline]
fn mul_silu_slice_fast(out: &mut [f32], z: &[f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        use core::arch::aarch64::{
            vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32,
        };
        let len = out.len().min(z.len());
        #[allow(unused_mut)]
        let mut i = 0_usize;
        // SAFETY: NEON mandatory on aarch64; all loads/stores stay `< len`.
        unsafe {
            let v_one = vdupq_n_f32(1.0_f32);
            let po = out.as_mut_ptr();
            let pz = z.as_ptr();
            while i + 4 <= len {
                let vz = vld1q_f32(pz.add(i));
                let denom = vaddq_f32(v_one, exp_neg_neon(vz));
                let gate = vdivq_f32(vz, denom);
                vst1q_f32(po.add(i), vmulq_f32(vld1q_f32(po.add(i)), gate));
                i += 4;
            }
        }
        for (v, &zv) in out[i..len].iter_mut().zip(&z[i..len]) {
            *v *= silu_scalar(zv);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    for (v, &zv) in out.iter_mut().zip(z.iter()) {
        *v *= silu_scalar(zv);
    }
}

pub(crate) fn apply_causal_conv1d_silu(
    out: &mut [f32],
    x: &[f32],
    history: &mut [f32],
    conv_w: Option<&[f32]>,
    conv_dim: usize,
    d_conv: usize,
) {
    let Some(w) = conv_w else {
        out[..conv_dim].copy_from_slice(&x[..conv_dim]);
        silu_slice_fast(&mut out[..conv_dim]);
        return;
    };
    let hist_rows = d_conv.saturating_sub(1);
    for c in 0..conv_dim {
        let w_c = &w[c * d_conv..(c + 1) * d_conv];
        let mut acc = 0.0_f32;
        for k in 0..hist_rows {
            acc += w_c[k] * history[k * conv_dim + c];
        }
        acc += w_c[d_conv - 1] * x[c];
        out[c] = acc;
    }
    silu_slice_fast(&mut out[..conv_dim]);
    if hist_rows > 0 {
        if hist_rows > 1 {
            history.copy_within(conv_dim..hist_rows * conv_dim, 0);
        }
        history[(hist_rows - 1) * conv_dim..hist_rows * conv_dim].copy_from_slice(x);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "DeltaNet output norm and gate helper operates on slices and dimensions directly"
)]
fn apply_deltanet_norm_and_z_gate(
    out_t: &mut [f32],
    z_t: &[f32],
    ssm_norm: Option<&[f32]>,
    head_v_dim: usize,
    value_dim: usize,
    rms_eps: f32,
    z_gate: DeltaNetZGate,
    head_tmp: &mut [f32],
) -> Result<(), K3Error> {
    if let Some(norm_w) = ssm_norm {
        if norm_w.len() == head_v_dim {
            if head_tmp.len() < head_v_dim {
                return Err(bounds_err(
                    "ssm_norm",
                    0,
                    head_v_dim,
                    head_tmp.len(),
                    "head_tmp too small",
                ));
            }
            apply_per_head_rmsnorm_into(
                out_t,
                head_v_dim,
                norm_w,
                rms_eps,
                &mut head_tmp[..head_v_dim],
            )?;
        } else if norm_w.len() == value_dim {
            let mut tmp = vec![0.0_f32; value_dim];
            rmsnorm(&mut tmp, out_t, norm_w, rms_eps)?;
            out_t.copy_from_slice(&tmp);
        }
    }
    match z_gate {
        DeltaNetZGate::Silu => {
            mul_silu_slice_fast(out_t, z_t);
        }
        DeltaNetZGate::Sigmoid => {
            for (v, &zv) in out_t.iter_mut().zip(z_t.iter()) {
                *v *= sigmoid_f32(zv);
            }
        }
    }
    Ok(())
}

struct DeltaNetScratch<'a> {
    out_all: &'a mut Vec<f32>,
    q_all: &'a mut Vec<f32>,
    k_all: &'a mut Vec<f32>,
    v_all: &'a mut Vec<f32>,
    decay_all: &'a mut Vec<f32>,
    beta_all: &'a mut Vec<f32>,
    head_out_major: &'a mut Vec<f32>,
    head_tmp: &'a mut Vec<f32>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    reason = "sequential causal conv1d + DeltaNet recurrence loop across a prefill chunk"
)]
fn run_deltanet_recurrent_steps(
    geom: &GgufDeltaNetGeom,
    dn: &CachedDeltaNetLayer,
    projected: &GgufDeltaNetInputs<'_>,
    m: usize,
    rms_eps: f32,
    z_gate: DeltaNetZGate,
    state: &mut [f32],
    conv_hist: &mut [f32],
    dn_sc: DeltaNetScratch<'_>,
) -> Result<(), K3Error> {
    dn_sc.out_all.resize(m * geom.value_dim, 0.0_f32);
    let out_all = &mut dn_sc.out_all[..m * geom.value_dim];
    #[expect(clippy::cast_precision_loss, reason = "head_k_dim fits cleanly in f32")]
    let q_scale = 1.0_f32 / (geom.head_k_dim.max(1) as f32).sqrt();

    if m == 1 {
        let mut conv_out = vec![0.0_f32; geom.conv_dim];
        let mut decay = vec![0.0_f32; geom.n_v_heads];
        let mut beta = vec![0.0_f32; geom.n_v_heads];
        apply_causal_conv1d_silu(
            &mut conv_out,
            &projected.qkv[..geom.conv_dim],
            conv_hist,
            dn.ssm_conv1d.as_deref(),
            geom.conv_dim,
            geom.d_conv,
        );
        let (qk_part, v_part) = conv_out.split_at_mut(2 * geom.key_dim);
        let (query_slice, key_slice) = qk_part.split_at_mut(geom.key_dim);
        l2_norm_heads_inplace(query_slice, geom.head_k_dim, rms_eps);
        l2_norm_heads_inplace(key_slice, geom.head_k_dim, rms_eps);
        for vq in &mut *query_slice {
            *vq *= q_scale;
        }
        for vh in 0..geom.n_v_heads {
            beta[vh] = sigmoid_f32(projected.beta_raw[vh]);
            let dt_b = dn
                .ssm_dt_bias
                .as_deref()
                .and_then(|b| b.get(vh).copied())
                .unwrap_or(0.0);
            let g = softplus_scalar(projected.alpha_raw[vh] + dt_b) * dn.ssm_a[vh];
            decay[vh] = g.clamp(-30.0, 2.0).exp();
        }
        gated_deltanet_step_rect(
            state,
            &mut out_all[..geom.value_dim],
            query_slice,
            key_slice,
            v_part,
            &decay,
            &beta,
            geom.n_k_heads,
            geom.n_v_heads,
            geom.head_k_dim,
            geom.head_v_dim,
        );
        apply_deltanet_norm_and_z_gate(
            &mut out_all[..geom.value_dim],
            &projected.z[..geom.value_dim],
            dn.ssm_norm.as_deref(),
            geom.head_v_dim,
            geom.value_dim,
            rms_eps,
            z_gate,
            dn_sc.head_tmp,
        )?;
        return Ok(());
    }

    dn_sc.q_all.resize(m * geom.key_dim, 0.0_f32);
    dn_sc.k_all.resize(m * geom.key_dim, 0.0_f32);
    dn_sc.v_all.resize(m * geom.value_dim, 0.0_f32);
    dn_sc.decay_all.resize(m * geom.n_v_heads, 0.0_f32);
    dn_sc.beta_all.resize(m * geom.n_v_heads, 0.0_f32);
    dn_sc.head_out_major.resize(m * geom.value_dim, 0.0_f32);
    let q_all = &mut dn_sc.q_all[..m * geom.key_dim];
    let k_all = &mut dn_sc.k_all[..m * geom.key_dim];
    let v_all = &mut dn_sc.v_all[..m * geom.value_dim];
    let decay_all = &mut dn_sc.decay_all[..m * geom.n_v_heads];
    let beta_all = &mut dn_sc.beta_all[..m * geom.n_v_heads];
    let head_out_major = &mut dn_sc.head_out_major[..m * geom.value_dim];

    let conv_dim = geom.conv_dim;
    let d_conv = geom.d_conv;
    let hist_rows = d_conv.saturating_sub(1);
    let key_dim = geom.key_dim;
    let value_dim = geom.value_dim;
    let n_v_heads = geom.n_v_heads;
    let head_k_dim = geom.head_k_dim;
    let conv_w = dn.ssm_conv1d.as_deref();
    let qkv_in = &projected.qkv;
    let alpha_raw = &projected.alpha_raw;
    let beta_raw = &projected.beta_raw;
    let dt_bias = dn.ssm_dt_bias.as_deref();
    let ssm_a = &dn.ssm_a;
    let hist_ro: &[f32] = conv_hist;

    let q_addr = q_all.as_mut_ptr() as usize;
    let k_addr = k_all.as_mut_ptr() as usize;
    let v_addr = v_all.as_mut_ptr() as usize;
    let d_addr = decay_all.as_mut_ptr() as usize;
    let b_addr = beta_all.as_mut_ptr() as usize;

    let run_conv_tok = |t: usize| {
        // SAFETY: Every token `t` writes strictly disjoint rows of `q_all`, `k_all`, `v_all`,
        // `decay_all`, and `beta_all`, while reading immutable `hist_ro` and `qkv_in`.
        let (qt, kt, vt, dt, bt) = unsafe {
            (
                core::slice::from_raw_parts_mut((q_addr as *mut f32).add(t * key_dim), key_dim),
                core::slice::from_raw_parts_mut((k_addr as *mut f32).add(t * key_dim), key_dim),
                core::slice::from_raw_parts_mut((v_addr as *mut f32).add(t * value_dim), value_dim),
                core::slice::from_raw_parts_mut((d_addr as *mut f32).add(t * n_v_heads), n_v_heads),
                core::slice::from_raw_parts_mut((b_addr as *mut f32).add(t * n_v_heads), n_v_heads),
            )
        };
        #[allow(
            clippy::large_stack_arrays,
            reason = "avoids per-token heap allocation for conv_dim <= 8192"
        )]
        let mut stack_conv = [0.0_f32; 8192];
        let mut heap_conv: Vec<f32>;
        let conv_out: &mut [f32] = if conv_dim <= stack_conv.len() {
            &mut stack_conv[..conv_dim]
        } else {
            heap_conv = vec![0.0_f32; conv_dim];
            &mut heap_conv[..conv_dim]
        };
        if let Some(w) = conv_w {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            let used_neon_d4 = if d_conv == 4 && hist_rows == 3 && conv_dim % 4 == 0 {
                use core::arch::aarch64::{
                    vaddq_f32, vdivq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vld4q_f32, vmulq_f32,
                    vst1q_f32,
                };
                let tap_row = |tap: usize| -> &[f32] {
                    if t + tap < hist_rows {
                        let off = (t + tap) * conv_dim;
                        &hist_ro[off..off + conv_dim]
                    } else {
                        let off = (t + tap - hist_rows) * conv_dim;
                        &qkv_in[off..off + conv_dim]
                    }
                };
                let r0 = tap_row(0);
                let r1 = tap_row(1);
                let r2 = tap_row(2);
                let r3 = tap_row(3);
                let mut c = 0_usize;
                // SAFETY: `d_conv == 4`, `conv_dim % 4 == 0`, and all tap slices hold `conv_dim` floats.
                unsafe {
                    let v_one = vdupq_n_f32(1.0_f32);
                    let wp = w.as_ptr();
                    let p0 = r0.as_ptr();
                    let p1 = r1.as_ptr();
                    let p2 = r2.as_ptr();
                    let p3 = r3.as_ptr();
                    let dp = conv_out.as_mut_ptr();
                    while c < conv_dim {
                        let wt = vld4q_f32(wp.add(c * 4));
                        let mut acc = vmulq_f32(wt.0, vld1q_f32(p0.add(c)));
                        acc = vfmaq_f32(acc, wt.1, vld1q_f32(p1.add(c)));
                        acc = vfmaq_f32(acc, wt.2, vld1q_f32(p2.add(c)));
                        acc = vfmaq_f32(acc, wt.3, vld1q_f32(p3.add(c)));
                        let sig = vdivq_f32(v_one, vaddq_f32(v_one, exp_neg_neon(acc)));
                        vst1q_f32(dp.add(c), vmulq_f32(acc, sig));
                        c += 4;
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
            let used_neon_d4 = false;
            if !used_neon_d4 {
                for (c, slot) in conv_out.iter_mut().enumerate() {
                    let w_c = &w[c * d_conv..(c + 1) * d_conv];
                    let mut acc = 0.0_f32;
                    for (tap, &wt) in w_c.iter().enumerate() {
                        let src = if t + tap < hist_rows {
                            hist_ro[(t + tap) * conv_dim + c]
                        } else {
                            qkv_in[(t + tap - hist_rows) * conv_dim + c]
                        };
                        acc += wt * src;
                    }
                    *slot = acc;
                }
                silu_slice_fast(conv_out);
            }
        } else {
            conv_out.copy_from_slice(&qkv_in[t * conv_dim..(t + 1) * conv_dim]);
            silu_slice_fast(conv_out);
        }
        let (qk_part, v_part) = conv_out.split_at_mut(2 * key_dim);
        let (q_s, k_s) = qk_part.split_at_mut(key_dim);
        l2_norm_heads_inplace(q_s, head_k_dim, rms_eps);
        l2_norm_heads_inplace(k_s, head_k_dim, rms_eps);
        for vq in &mut *q_s {
            *vq *= q_scale;
        }
        qt.copy_from_slice(q_s);
        kt.copy_from_slice(k_s);
        vt.copy_from_slice(v_part);
        for vh in 0..n_v_heads {
            let g_idx = t * n_v_heads + vh;
            bt[vh] = sigmoid_f32(beta_raw[g_idx]);
            let dt_b = dt_bias.and_then(|b| b.get(vh).copied()).unwrap_or(0.0);
            let g = softplus_scalar(alpha_raw[g_idx] + dt_b) * ssm_a[vh];
            dt[vh] = g.clamp(-30.0, 2.0).exp();
        }
    };
    #[cfg(feature = "with-kernels")]
    let conv_parallel = m >= 16 && jero_kernels_rvv::try_parallel_for_m5(m, run_conv_tok);
    #[cfg(not(feature = "with-kernels"))]
    let conv_parallel = false;
    if !conv_parallel {
        for t in 0..m {
            run_conv_tok(t);
        }
    }
    if hist_rows > 0 {
        if m >= hist_rows {
            let src_off = (m - hist_rows) * conv_dim;
            conv_hist[..hist_rows * conv_dim]
                .copy_from_slice(&qkv_in[src_off..src_off + hist_rows * conv_dim]);
        } else {
            let keep = hist_rows - m;
            conv_hist.copy_within(m * conv_dim..hist_rows * conv_dim, 0);
            conv_hist[keep * conv_dim..hist_rows * conv_dim]
                .copy_from_slice(&qkv_in[..m * conv_dim]);
        }
    }

    gated_deltanet_seq_rect(
        state,
        head_out_major,
        q_all,
        k_all,
        v_all,
        decay_all,
        beta_all,
        m,
        geom.n_k_heads,
        geom.n_v_heads,
        geom.head_k_dim,
        geom.head_v_dim,
    );

    let head_out_stride = m * geom.head_v_dim;
    let out_addr = out_all.as_mut_ptr() as usize;
    let head_v_dim = geom.head_v_dim;
    let ssm_norm = dn.ssm_norm.as_deref();
    let z_all = &projected.z;
    let norm_err = core::sync::atomic::AtomicBool::new(false);
    let run_out_tok = |t: usize| {
        if norm_err.load(core::sync::atomic::Ordering::Relaxed) {
            return;
        }
        // SAFETY: Every `t` writes a strictly disjoint `[t * value_dim .. (t + 1) * value_dim]` slice.
        let out_t = unsafe {
            core::slice::from_raw_parts_mut((out_addr as *mut f32).add(t * value_dim), value_dim)
        };
        for vh in 0..n_v_heads {
            let src = vh * head_out_stride + t * head_v_dim;
            let dst = vh * head_v_dim;
            out_t[dst..dst + head_v_dim].copy_from_slice(&head_out_major[src..src + head_v_dim]);
        }
        let mut stack_tmp = [0.0_f32; 256];
        let mut heap_tmp: Vec<f32>;
        let htmp: &mut [f32] = if head_v_dim <= stack_tmp.len() {
            &mut stack_tmp[..head_v_dim]
        } else {
            heap_tmp = vec![0.0_f32; head_v_dim];
            &mut heap_tmp[..head_v_dim]
        };
        if apply_deltanet_norm_and_z_gate(
            out_t,
            &z_all[t * value_dim..(t + 1) * value_dim],
            ssm_norm,
            head_v_dim,
            value_dim,
            rms_eps,
            z_gate,
            htmp,
        )
        .is_err()
        {
            norm_err.store(true, core::sync::atomic::Ordering::Release);
        }
    };
    #[cfg(feature = "with-kernels")]
    let out_parallel = m >= 16 && jero_kernels_rvv::try_parallel_for_m5(m, run_out_tok);
    #[cfg(not(feature = "with-kernels"))]
    let out_parallel = false;
    if !out_parallel {
        for t in 0..m {
            run_out_tok(t);
        }
    }
    if norm_err.load(core::sync::atomic::Ordering::Acquire) {
        return Err(bounds_err(
            "ssm_norm",
            0,
            head_v_dim,
            head_v_dim,
            "deltanet norm or gate failed",
        ));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared Gated-DeltaNet GGUF prefill/decode layer runner supports Qwen3.5 and Qwen4Exp"
)]
pub(crate) fn run_gguf_deltanet_batch(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    z_gate: DeltaNetZGate,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        spec.rms_eps,
    )?;
    run_gguf_deltanet_prenormed_batch(
        arch,
        spec,
        layer,
        start_pos,
        m,
        layer_cache.deltanet.as_ref(),
        bs,
        layer_kv,
        z_gate,
        weights,
    )
}

fn take_fallback_deltanet_buf(
    fallback_key: FallbackDeltaNetKey,
    total_needed: usize,
    start_pos: usize,
) -> Vec<f32> {
    if let Ok(mut guard) = fallback_deltanet_store().lock() {
        let mut entry = if let Some(pos) = guard.iter().position(|(k, _)| *k == fallback_key) {
            guard
                .remove(pos)
                .map_or_else(|| vec![0.0_f32; total_needed], |(_, v)| v)
        } else {
            vec![0.0_f32; total_needed]
        };
        if entry.len() != total_needed {
            entry.resize(total_needed, 0.0);
        }
        if start_pos == 0 {
            entry.fill(0.0);
        }
        entry
    } else {
        vec![0.0_f32; total_needed]
    }
}

fn store_fallback_deltanet_buf(fallback_key: FallbackDeltaNetKey, owned_fallback: Vec<f32>) {
    if let Ok(mut guard) = fallback_deltanet_store().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == fallback_key) {
            guard.remove(pos);
        }
        while guard.len() >= MAX_FALLBACK_DELTANET_ENTRIES {
            guard.pop_front();
        }
        guard.push_back((fallback_key, owned_fallback));
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "prenormed Gated-DeltaNet GGUF runner skips duplicate attn_norm for Hyper-Connections"
)]
pub(crate) fn run_gguf_deltanet_prenormed_batch(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    m: usize,
    deltanet: Option<&CachedDeltaNetLayer>,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    z_gate: DeltaNetZGate,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let dn = deltanet
        .ok_or_else(|| bounds_err("deltanet_cache", 0, 0, 0, "missing cached DeltaNet tensors"))?;
    let ssm_out = resolve_tensor(weights, &dn.ssm_out_name, &[])?;
    ensure_quant_supported(arch, &ssm_out)?;
    let geom = infer_gguf_deltanet_geom(spec, layer, dn, &ssm_out, weights)?;
    let hidden_dim = spec.hidden_dim;

    let projected = project_gguf_deltanet_inputs(
        arch,
        dn,
        hidden_dim,
        &geom,
        m,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        &mut bs.dn_combined,
        &mut bs.dn_qkv,
        &mut bs.dn_z,
        &mut bs.dn_ba,
        &mut bs.dn_beta_raw,
        &mut bs.dn_alpha_raw,
        weights,
    )?;

    let full_state_len = geom.n_v_heads * geom.head_v_dim * geom.head_k_dim;
    let conv_hist_len = geom.d_conv.saturating_sub(1) * geom.conv_dim;
    let total_needed = full_state_len + conv_hist_len;
    if bs.head_tmp.len() < geom.head_v_dim {
        bs.head_tmp.resize(geom.head_v_dim, 0.0_f32);
    }

    if layer_kv.len() >= total_needed {
        if start_pos == 0 {
            layer_kv[..total_needed].fill(0.0);
        }
        let (state, conv_hist) = layer_kv[..total_needed].split_at_mut(full_state_len);
        run_deltanet_recurrent_steps(
            &geom,
            dn,
            &projected,
            m,
            spec.rms_eps,
            z_gate,
            state,
            conv_hist,
            DeltaNetScratch {
                out_all: &mut bs.dn_out_all,
                q_all: &mut bs.dn_q_all,
                k_all: &mut bs.dn_k_all,
                v_all: &mut bs.dn_v_all,
                decay_all: &mut bs.dn_decay_all,
                beta_all: &mut bs.dn_beta_all,
                head_out_major: &mut bs.dn_head_out_major,
                head_tmp: &mut bs.head_tmp,
            },
        )?;
    } else {
        let fallback_key = (layer_kv.as_ptr() as usize, layer_kv.len(), layer);
        let mut owned_fallback = take_fallback_deltanet_buf(fallback_key, total_needed, start_pos);
        let (state, conv_hist) = owned_fallback[..total_needed].split_at_mut(full_state_len);
        run_deltanet_recurrent_steps(
            &geom,
            dn,
            &projected,
            m,
            spec.rms_eps,
            z_gate,
            state,
            conv_hist,
            DeltaNetScratch {
                out_all: &mut bs.dn_out_all,
                q_all: &mut bs.dn_q_all,
                k_all: &mut bs.dn_k_all,
                v_all: &mut bs.dn_v_all,
                decay_all: &mut bs.dn_decay_all,
                beta_all: &mut bs.dn_beta_all,
                head_out_major: &mut bs.dn_head_out_major,
                head_tmp: &mut bs.head_tmp,
            },
        )?;
        let copy_n = layer_kv.len().min(state.len());
        layer_kv[..copy_n].copy_from_slice(&state[..copy_n]);
        store_fallback_deltanet_buf(fallback_key, owned_fallback);
    }

    bs.prequant.begin_batch(m, geom.value_dim);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &ssm_out,
        &bs.dn_out_all[..m * geom.value_dim],
        &mut bs.prequant,
        m,
    )?;
    for (h, &r) in bs.hidden[..m * hidden_dim]
        .iter_mut()
        .zip(bs.proj[..m * hidden_dim].iter())
    {
        *h += r;
    }
    Ok(())
}

pub(crate) fn is_gguf_deltanet_layer(
    layer: usize,
    layer_cache: &QwenLayerCache,
    weights: &dyn ModelWeights,
) -> bool {
    if let Some(dn) = layer_cache.deltanet.as_ref() {
        return dn.ssm_conv1d.is_some()
            || dn.ssm_in_name.is_some()
            || dn.attn_qkvz_name.is_some()
            || weights.contains_tensor(&dn.ssm_out_name)
            || weights.contains_tensor(&dn.attn_qkv_name);
    }
    weights.contains_tensor(&format!("blk.{layer}.ssm_out.weight"))
        || weights.contains_tensor(&format!("blk.{layer}.ssm_in.weight"))
        || weights.contains_tensor(&format!("blk.{layer}.attn_qkv_gate.weight"))
        || weights.contains_tensor(&format!("blk.{layer}.attn_qkv.weight"))
}

fn project_fused_qkv_for_full_attn(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    gated_q: bool,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    let q_proj_dim = if gated_q { 2 * q_dim } else { q_dim };
    let hidden_dim = spec.hidden_dim;
    if gated_q && bs.full_q_gate.len() < m * q_dim {
        bs.full_q_gate.resize(m * q_dim, 0.0_f32);
    }

    let qkv_view = resolve_tensor(weights, &format!("blk.{layer}.attn_qkv.weight"), &[])?;
    ensure_quant_supported(arch, &qkv_view)?;
    let row_w = q_proj_dim + 2 * kv_dim;
    let comb_len = m * row_w;
    if bs.full_q_combined.len() < comb_len {
        bs.full_q_combined.resize(comb_len, 0.0_f32);
    }
    matmul_prequant_any(
        &mut bs.full_q_combined[..comb_len],
        &qkv_view,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        m,
    )?;
    for t in 0..m {
        let row = &bs.full_q_combined[t * row_w..(t + 1) * row_w];
        if gated_q {
            for h in 0..spec.n_heads_q {
                let pair = &row[h * 2 * head_d_even..(h + 1) * 2 * head_d_even];
                let dst = (t * spec.n_heads_q + h) * head_d_even;
                bs.q[dst..dst + head_d_even].copy_from_slice(&pair[..head_d_even]);
                bs.full_q_gate[dst..dst + head_d_even].copy_from_slice(&pair[head_d_even..]);
            }
        } else {
            bs.q[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[..q_dim]);
        }
        bs.k[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_proj_dim..q_proj_dim + kv_dim]);
        bs.v[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_proj_dim + kv_dim..]);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "QKV+gate projection helper for Qwen3.5 full-attention layers"
)]
fn project_qwen35_full_qkv_gate(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    has_split_q: bool,
    gated_q: bool,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if !has_split_q {
        return project_fused_qkv_for_full_attn(arch, spec, layer, m, gated_q, bs, weights);
    }
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    let hidden_dim = spec.hidden_dim;
    if gated_q && bs.full_q_gate.len() < m * q_dim {
        bs.full_q_gate.resize(m * q_dim, 0.0_f32);
    }

    let q_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_q.weight"),
        &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
    )?;
    let k_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_k.weight"),
        &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
    )?;
    let v_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_v.weight"),
        &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
    )?;
    for v in [&q_view, &k_view, &v_view] {
        ensure_quant_supported(arch, v)?;
    }
    if gated_q {
        let q_full_len = m * 2 * q_dim;
        if bs.full_q_combined.len() < q_full_len {
            bs.full_q_combined.resize(q_full_len, 0.0_f32);
        }
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let qkv_mps_ok = {
            let mut specs = [
                (&q_view, &mut bs.full_q_combined[..q_full_len]),
                (&k_view, &mut bs.k[..m * kv_dim]),
                (&v_view, &mut bs.v[..m * kv_dim]),
            ];
            jero_kernels_rvv::try_mps_gemm_quant_group_nt(
                m,
                hidden_dim,
                &bs.norm[..m * hidden_dim],
                &mut specs,
            )
        };
        #[cfg(not(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        )))]
        let qkv_mps_ok = false;
        if !qkv_mps_ok {
            matmul_prequant_any(
                &mut bs.full_q_combined[..q_full_len],
                &q_view,
                &bs.norm[..m * hidden_dim],
                &mut bs.prequant,
                m,
            )?;
            matmul_prequant_any(
                &mut bs.k[..m * kv_dim],
                &k_view,
                &bs.norm[..m * hidden_dim],
                &mut bs.prequant,
                m,
            )?;
            matmul_prequant_any(
                &mut bs.v[..m * kv_dim],
                &v_view,
                &bs.norm[..m * hidden_dim],
                &mut bs.prequant,
                m,
            )?;
        }
        for (head_idx, pair) in bs.full_q_combined[..q_full_len]
            .chunks_exact(2 * head_d_even)
            .enumerate()
        {
            let dst_start = head_idx * head_d_even;
            bs.q[dst_start..dst_start + head_d_even].copy_from_slice(&pair[..head_d_even]);
            bs.full_q_gate[dst_start..dst_start + head_d_even]
                .copy_from_slice(&pair[head_d_even..]);
        }
    } else {
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let qkv_mps_ok = {
            let mut specs = [
                (&q_view, &mut bs.q[..m * q_dim]),
                (&k_view, &mut bs.k[..m * kv_dim]),
                (&v_view, &mut bs.v[..m * kv_dim]),
            ];
            jero_kernels_rvv::try_mps_gemm_quant_group_nt(
                m,
                hidden_dim,
                &bs.norm[..m * hidden_dim],
                &mut specs,
            )
        };
        #[cfg(not(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        )))]
        let qkv_mps_ok = false;
        if !qkv_mps_ok {
            matmul_prequant_any(
                &mut bs.q[..m * q_dim],
                &q_view,
                &bs.norm[..m * hidden_dim],
                &mut bs.prequant,
                m,
            )?;
            matmul_prequant_any(
                &mut bs.k[..m * kv_dim],
                &k_view,
                &bs.norm[..m * hidden_dim],
                &mut bs.prequant,
                m,
            )?;
            matmul_prequant_any(
                &mut bs.v[..m * kv_dim],
                &v_view,
                &bs.norm[..m * hidden_dim],
                &mut bs.prequant,
                m,
            )?;
        }
    }
    Ok(())
}

fn finish_qwen35_full_attn_proj(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    gated_q: bool,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    let q_dim = spec.n_heads_q * even_head_dim(spec.head_dim);
    if gated_q {
        let len = m * q_dim;
        let out = &mut bs.attn_out[..len];
        let gate = &bs.full_q_gate[..len];
        #[allow(unused_mut)]
        let mut i = 0_usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{
                vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32,
            };
            // SAFETY: NEON is guaranteed on aarch64; loads/stores stay `< len`.
            unsafe {
                let v_one = vdupq_n_f32(1.0_f32);
                let po = out.as_mut_ptr();
                let pg = gate.as_ptr();
                while i + 4 <= len {
                    let g = vld1q_f32(pg.add(i));
                    let sig = vdivq_f32(v_one, vaddq_f32(v_one, exp_neg_neon(g)));
                    let v = vmulq_f32(vld1q_f32(po.add(i)), sig);
                    vst1q_f32(po.add(i), v);
                    i += 4;
                }
            }
        }
        for (dst, &g) in out[i..].iter_mut().zip(gate[i..].iter()) {
            *dst *= sigmoid_f32(g);
        }
    }
    let o_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
    )?;
    ensure_quant_supported(arch, &o_view)?;
    bs.prequant.begin_batch(m, q_dim);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &o_view,
        &bs.attn_out[..m * q_dim],
        &mut bs.prequant,
        m,
    )?;
    for (h, &r) in bs.hidden[..m * hidden_dim]
        .iter_mut()
        .zip(bs.proj[..m * hidden_dim].iter())
    {
        *h += r;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "full-attention layer runner handles interleaved [Q|gate] heads and batched GQA"
)]
pub(crate) fn run_qwen35_full_attn_batch(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    let q_name = format!("blk.{layer}.attn_q.weight");
    let hf_q_name = format!("model.layers.{layer}.self_attn.q_proj.weight");
    let has_split_q = weights.contains_tensor(&q_name) || weights.contains_tensor(&hf_q_name);

    let gated_q = if has_split_q {
        let q_view = resolve_tensor(weights, &q_name, &[&hf_q_name])?;
        q_view.num_elements() == spec.hidden_dim * 2 * q_dim
    } else {
        let qkv_view = resolve_tensor(weights, &format!("blk.{layer}.attn_qkv.weight"), &[])?;
        qkv_view.num_elements() == spec.hidden_dim * (2 * q_dim + 2 * kv_dim)
    };

    if !gated_q && has_split_q {
        return run_batched_dense_attention_layer(
            arch,
            spec,
            layer,
            m,
            start_pos,
            start_pos + m,
            layer_cache,
            bs,
            layer_kv,
            weights,
        );
    }

    let hidden_dim = spec.hidden_dim;
    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        spec.rms_eps,
    )?;
    bs.prequant.begin_batch(m, hidden_dim);
    project_qwen35_full_qkv_gate(arch, spec, layer, m, has_split_q, gated_q, bs, weights)?;

    if let (Some(qw), Some(kw)) = (&layer_cache.q_norm, &layer_cache.k_norm) {
        apply_per_head_rmsnorm_into(
            &mut bs.q[..m * q_dim],
            head_d_even,
            qw,
            spec.rms_eps,
            &mut bs.head_tmp,
        )?;
        apply_per_head_rmsnorm_into(
            &mut bs.k[..m * kv_dim],
            head_d_even,
            kw,
            spec.rms_eps,
            &mut bs.head_tmp,
        )?;
    }

    let rope_seq = (start_pos + m).max(start_pos + 1);
    apply_rope_batch(
        &mut bs.q[..m * q_dim],
        spec.n_heads_q,
        head_d_even,
        start_pos,
        rope_seq,
        spec.rope_theta,
    )?;
    apply_rope_batch(
        &mut bs.k[..m * kv_dim],
        spec.n_heads_kv,
        head_d_even,
        start_pos,
        rope_seq,
        spec.rope_theta,
    )?;

    run_gqa_causal_batched(
        spec,
        start_pos,
        m,
        &bs.q[..m * q_dim],
        &bs.k[..m * kv_dim],
        &bs.v[..m * kv_dim],
        &mut bs.attn_out[..m * q_dim],
        layer_kv,
        None,
        &mut bs.scores_scratch,
    )?;
    finish_qwen35_full_attn_proj(arch, spec, layer, m, gated_q, bs, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Qwen3.5 chunk dispatcher coordinates recipe, layer caches, scratch, KV slice, and weights"
)]
fn run_qwen35_batched_chunk(
    arch: &str,
    base: &Qwen35Recipe,
    spec: DenseAttnLayerSpec,
    moe: Option<MoeLayerConfig>,
    start_pos: usize,
    chunk_len: usize,
    cache: &QwenModelCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let layers = base.num_layers;
    let layer_stride = kv_cache.len() / layers.max(1);

    for layer in 0..layers {
        let layer_cache = &cache.layers[layer];
        if layer_cache.is_mtp {
            continue;
        }
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        let force_deltanet = weights.contains_tensor(&format!("blk.{layer}.ssm_a.weight"))
            || weights.contains_tensor(&format!("blk.{layer}.ssm_a"));
        let is_full = !force_deltanet && base.is_full_attention_layer(layer);
        if is_full {
            run_qwen35_full_attn_batch(
                arch,
                spec,
                layer,
                start_pos,
                chunk_len,
                layer_cache,
                bs,
                layer_kv,
                weights,
            )?;
        } else if is_gguf_deltanet_layer(layer, layer_cache, weights) {
            run_gguf_deltanet_batch(
                arch,
                spec,
                layer,
                start_pos,
                chunk_len,
                layer_cache,
                bs,
                layer_kv,
                DeltaNetZGate::Silu,
                weights,
            )?;
        } else {
            run_legacy_deltanet_batch(
                arch,
                spec,
                layer,
                start_pos,
                chunk_len,
                layer_cache,
                bs,
                layer_kv,
                weights,
            )?;
        }

        run_batched_moe_or_dense_ffn_cached(
            spec,
            layer,
            moe,
            MoeOptions {
                exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
                shexp_gate: layer_cache.shexp_gate.as_deref(),
                ..MoeOptions::default()
            },
            layer_cache,
            chunk_len,
            bs,
            moe_scratch,
            weights,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_qwen35_spec(
    arch: &str,
    base: &Qwen35Recipe,
) -> Result<DenseAttnLayerSpec, K3Error> {
    if base.num_layers == 0
        || base.hidden_dim == 0
        || base.n_heads_q == 0
        || base.n_heads_kv == 0
        || base.head_dim < 2
        || !base.rms_eps.is_finite()
        || base.rms_eps <= 0.0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "Qwen35Recipe contains zero or non-finite geometry parameters".to_owned(),
        });
    }
    Ok(DenseAttnLayerSpec {
        hidden_dim: base.hidden_dim,
        ffn_dim: base.ffn_dim,
        n_heads_q: base.n_heads_q,
        n_heads_kv: base.n_heads_kv,
        head_dim: base.head_dim,
        rms_eps: base.rms_eps,
        rope_theta: base.rope_theta,
        use_qkv_bias: false,
        use_qk_norm: true,
    })
}

fn qwen35_cache_spec(
    arch: &'static str,
    base: &Qwen35Recipe,
    num_experts: Option<usize>,
) -> QwenCacheSpec {
    QwenCacheSpec {
        arch,
        num_layers: base.num_layers,
        hidden_dim: base.hidden_dim,
        n_heads_q: base.n_heads_q,
        n_heads_kv: base.n_heads_kv,
        head_dim: base.head_dim,
        use_qkv_bias: false,
        use_qk_norm: true,
        qwen35_full_interval: Some(base.full_attention_interval),
        num_experts,
        mla: None,
    }
}

pub(crate) fn execute_qwen35_prefill(
    arch: &'static str,
    base: &Qwen35Recipe,
    moe: Option<MoeLayerConfig>,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let spec = validate_qwen35_spec(arch, base)?;
    let hidden_dim = base.hidden_dim;
    let prompt = ctx
        .jump_forward_tokens()
        .unwrap_or_else(|| ctx.prompt_tokens())
        .to_vec();
    let bounds = validate_prefill_bounds(ctx, arch, hidden_dim)?;
    let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
    let start_pos = bounds.start_pos;
    let total_new = num_soft + prompt.len();

    let cache = get_or_build_model_cache(
        qwen35_cache_spec(arch, base, moe.map(|m| m.num_experts)),
        weights,
    )?;
    let max_chunk = total_new.clamp(1, PREFILL_CHUNK_TOKENS);
    let mut bs = QwenBatchScratch::new(spec, max_chunk);
    let mut moe_scratch = moe.map_or_else(
        || MoeScratch::new(hidden_dim, 0, 0),
        |m| MoeScratch::new(hidden_dim, m.expert_ffn_dim, m.num_experts),
    );

    let compute_logits = ctx.compute_logits();
    let (final_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();

    let mut offset = 0usize;
    while offset < total_new {
        let chunk_len = (total_new - offset).min(PREFILL_CHUNK_TOKENS);
        embed_prefill_chunk(
            &mut bs.hidden[..chunk_len * hidden_dim],
            PrefillInput {
                soft_embeds: soft_owned.as_deref(),
                num_soft,
                prompt: &prompt,
            },
            offset,
            chunk_len,
            hidden_dim,
            weights,
        )?;
        run_qwen35_batched_chunk(
            arch,
            base,
            spec,
            moe,
            start_pos + offset,
            chunk_len,
            &cache,
            &mut bs,
            &mut moe_scratch,
            kv_cache,
            weights,
        )?;
        if offset + chunk_len == total_new && compute_logits && !final_logits.is_empty() {
            let last_hidden = &bs.hidden[(chunk_len - 1) * hidden_dim..chunk_len * hidden_dim];
            let normed_last = &mut bs.norm[..hidden_dim];
            rmsnorm(normed_last, last_hidden, &cache.output_norm, base.rms_eps)?;
            project_lm_head_prequant(weights, normed_last, final_logits, &mut bs.prequant)?;
        }
        offset += chunk_len;
    }

    ctx.advance_position(total_new)?;
    Ok(())
}

pub(crate) fn execute_qwen35_decode(
    arch: &'static str,
    base: &Qwen35Recipe,
    moe: Option<MoeLayerConfig>,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let spec = validate_qwen35_spec(arch, base)?;
    let tok = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "decode_step called without a staged decode token".to_owned(),
        })?;
    let pos = ctx.position();
    if pos >= ctx.n_ctx() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: pos + 1,
            max_context_tokens: ctx.n_ctx(),
        });
    }
    let compute_logits = ctx.compute_logits();
    let cache = get_or_build_model_cache(
        qwen35_cache_spec(arch, base, moe.map(|m| m.num_experts)),
        weights,
    )?;
    let (e_dim, n_exp) = moe.map_or((0, 0), |m| (m.expert_ffn_dim, m.num_experts));
    with_qwen_batch_scratch(spec, 1, |bs| {
        with_moe_scratch(base.hidden_dim, e_dim, n_exp, |moe_scratch| {
            embed_token_into(tok, &mut bs.hidden[..base.hidden_dim], weights)?;
            let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
            run_qwen35_batched_chunk(
                arch,
                base,
                spec,
                moe,
                pos,
                1,
                &cache,
                bs,
                moe_scratch,
                kv_cache,
                weights,
            )?;
            if compute_logits && !step_logits.is_empty() {
                rmsnorm(
                    &mut bs.norm[..base.hidden_dim],
                    &bs.hidden[..base.hidden_dim],
                    &cache.output_norm,
                    base.rms_eps,
                )?;
                project_lm_head_prequant(
                    weights,
                    &bs.norm[..base.hidden_dim],
                    step_logits,
                    &mut bs.prequant,
                )?;
            }
            Ok(())
        })
    })?;
    ctx.advance_position(1)?;
    Ok(())
}

impl ArchRecipe for Qwen35Recipe {
    fn architecture_id(&self) -> &'static str {
        "qwen35"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_qwen35_prefill("qwen35", self, None, ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_qwen35_decode("qwen35", self, None, ctx, weights)
    }
}

impl ArchRecipe for Qwen35MoeRecipe {
    fn architecture_id(&self) -> &'static str {
        "qwen35moe"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_qwen35_prefill("qwen35moe", &self.base, Some(self.moe_cfg()), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_qwen35_decode("qwen35moe", &self.base, Some(self.moe_cfg()), ctx, weights)
    }
}
