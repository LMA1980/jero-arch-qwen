//! `Qwen3-Next` (`qwen3next`) 3:1 hybrid `Gated-DeltaNet` + `GQA` + sparse `MoE` recipe,
//! `Kimi-Linear` / `Kimi-K3` (`kimi_linear`, `kimi_k3`) Kimi-Delta-Attention (`KDA`) + `MLA` +
//! shared/routed `MoE` recipe, and zero-copy 3D `*_exps` [`ActiveExpertByteSpan`] helpers for
//! `NVMe` prefetching (`MADV_WILLNEED` consumers in `jero-engine`).

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, ModelMetadata, ModelWeights,
    QuantType, TensorView,
};

use crate::cache::{
    MlaCacheDims, QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache,
};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch,
    apply_per_head_rmsnorm_into, bounds_err, embed_prefill_chunk, embed_token_into,
    ensure_all_finite, ensure_quant_supported, is_supported_quant, l2_norm_heads_inplace,
    matmul_prequant_any, norm_rows, project_lm_head_prequant, read_required_1d_f32,
    read_required_matrix_f32, resolve_tensor, sigmoid_f32, validate_prefill_bounds,
    with_qwen_batch_scratch,
};
use crate::deepseek2_mla::{DeepSeek2MlaConfig, DeepSeek2Recipe, run_deepseek2_mla_sublayer_batch};
use crate::kernels_compat::{PreQuantBuffers, rmsnorm, softplus_scalar};
use crate::qwen3_moe::{
    MoeGatingFunc, MoeLayerConfig, MoeOptions, MoeScratch, run_batched_moe_or_dense_ffn_cached,
    with_moe_scratch,
};
use crate::qwen35::{
    Qwen35Recipe, apply_causal_conv1d_silu, execute_qwen35_decode, execute_qwen35_prefill,
};

/// Exact byte range of a single active routed expert slice inside a packed 3D `*_exps` tensor,
/// consumed by zero-copy `NVMe` prefetchers (`MADV_WILLNEED` in `jero-engine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActiveExpertByteSpan {
    /// Zero-based transformer layer index.
    pub layer: usize,
    /// Zero-based routed expert index within `layer`.
    pub expert_id: usize,
    /// Starting byte offset of the expert slice within the backing tensor buffer.
    pub byte_offset: usize,
    /// Exact length in bytes of the expert slice.
    pub byte_len: usize,
}

/// Computes the exact [`ActiveExpertByteSpan`] for `expert_id` inside a packed 3D `*_exps`
/// [`TensorView`] by delegating directly to [`TensorView::slice_expert`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `view` is not 3D, `num_experts == 0`,
/// `expert_id >= num_experts`, matrix rows are misaligned to the quant block size, or backing
/// bytes are truncated.
pub fn active_expert_byte_span(
    view: &TensorView<'_>,
    layer: usize,
    expert_id: usize,
    num_experts: usize,
) -> Result<ActiveExpertByteSpan, K3Error> {
    let slice = view.slice_expert(expert_id, num_experts)?;
    Ok(ActiveExpertByteSpan {
        layer,
        expert_id,
        byte_offset: slice.offset(),
        byte_len: slice.byte_len(),
    })
}

fn resolve_optional_packed_expert<'a>(
    weights: &'a dyn ModelWeights,
    gguf_name: &str,
    hf_name: &str,
) -> Result<Option<TensorView<'a>>, K3Error> {
    if weights.contains_tensor(gguf_name) {
        Ok(Some(weights.tensor(gguf_name)?))
    } else if weights.contains_tensor(hf_name) {
        Ok(Some(weights.tensor(hf_name)?))
    } else {
        Ok(None)
    }
}

/// Resolves exact [`ActiveExpertByteSpan`] entries across all packed 3D `*_exps` tensors of
/// `layer` (either fused `gate_up` + `down`, or split `gate` + `up` + `down`) for each ID in
/// `expert_ids`.
///
/// Supports both GGUF (`blk.{layer}.ffn_*_exps.weight`) and `SafeTensors`
/// (`model.layers.{layer}.mlp.experts.*_proj.weight`) naming conventions.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `num_experts == 0`, any required packed 3D tensor
/// is missing or partial (e.g., `gate` without `up`), or any `expert_id` fails
/// [`TensorView::slice_expert`] bounds validation.
pub fn collect_active_expert_byte_spans(
    weights: &dyn ModelWeights,
    layer: usize,
    expert_ids: &[usize],
    num_experts: usize,
) -> Result<Vec<ActiveExpertByteSpan>, K3Error> {
    if num_experts == 0 {
        return Err(bounds_err(
            "active_expert_byte_spans",
            0,
            0,
            0,
            "num_experts must be greater than zero",
        ));
    }

    let fused_gu = resolve_optional_packed_expert(
        weights,
        &format!("blk.{layer}.ffn_gate_up_exps.weight"),
        &format!("model.layers.{layer}.mlp.experts.gate_up_proj.weight"),
    )?;
    let gate = if fused_gu.is_some() {
        None
    } else {
        resolve_optional_packed_expert(
            weights,
            &format!("blk.{layer}.ffn_gate_exps.weight"),
            &format!("model.layers.{layer}.mlp.experts.gate_proj.weight"),
        )?
    };
    let up = if fused_gu.is_some() {
        None
    } else {
        resolve_optional_packed_expert(
            weights,
            &format!("blk.{layer}.ffn_up_exps.weight"),
            &format!("model.layers.{layer}.mlp.experts.up_proj.weight"),
        )?
    };
    let down = resolve_optional_packed_expert(
        weights,
        &format!("blk.{layer}.ffn_down_exps.weight"),
        &format!("model.layers.{layer}.mlp.experts.down_proj.weight"),
    )?;

    let down_view = down.ok_or_else(|| {
        bounds_err(
            &format!("blk.{layer}.ffn_down_exps.weight"),
            0,
            0,
            weights.total_weight_bytes(),
            format!("missing packed 3D down expert tensor for layer {layer}"),
        )
    })?;

    let per_expert_views: Vec<TensorView<'_>> = if let Some(gu_view) = fused_gu {
        vec![gu_view, down_view]
    } else {
        match (gate, up) {
            (Some(g_view), Some(u_view)) => vec![g_view, u_view, down_view],
            _ => {
                return Err(bounds_err(
                    &format!("blk.{layer}.ffn_gate_exps.weight"),
                    0,
                    0,
                    weights.total_weight_bytes(),
                    format!(
                        "layer {layer} requires either fused gate_up_exps or both gate_exps and up_exps"
                    ),
                ));
            }
        }
    };

    let mut spans = Vec::with_capacity(expert_ids.len() * per_expert_views.len());
    for &expert_id in expert_ids {
        for view in &per_expert_views {
            spans.push(active_expert_byte_span(
                view,
                layer,
                expert_id,
                num_experts,
            )?);
        }
    }
    Ok(spans)
}

pub(crate) fn validate_moe_dims(
    arch: &str,
    num_experts: usize,
    num_experts_per_tok: usize,
    expert_ffn_dim: usize,
) -> Result<(), K3Error> {
    if num_experts == 0
        || num_experts_per_tok == 0
        || num_experts_per_tok > num_experts
        || expert_ffn_dim == 0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!(
                "invalid {arch} MoE configuration: num_experts={num_experts}, top_k={num_experts_per_tok}, expert_ffn_dim={expert_ffn_dim}"
            ),
        });
    }
    Ok(())
}

pub(crate) fn validate_model_quants(
    metadata: &ModelMetadata,
    weights: &dyn ModelWeights,
    supports_quant: impl Fn(QuantType) -> bool,
) -> Result<(), K3Error> {
    for desc in metadata.tensors() {
        if !supports_quant(desc.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                metadata.architecture(),
                desc.name(),
                desc.quant(),
            ));
        }
        if weights.tensor_count() > 0
            && let Ok(view) = weights.tensor(desc.name())
            && !supports_quant(view.quant())
        {
            return Err(K3Error::unsupported_tensor_quant(
                metadata.architecture(),
                view.name(),
                view.quant(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn ensure_metadata_arch(
    expected: &str,
    metadata: &ModelMetadata,
) -> Result<(), K3Error> {
    let actual = metadata.architecture();
    if !actual.is_empty() && actual != expected {
        return Err(K3Error::CapabilityMismatch {
            architecture: expected.to_owned(),
            reason: format!("expected architecture '{expected}', got '{actual}'"),
        });
    }
    Ok(())
}

pub(crate) fn read_gguf_usize_kv(gguf: &GgufFile<'_>, key: &str) -> Option<usize> {
    match gguf.metadata_value(key)? {
        GgufValue::Uint8(v) => Some(usize::from(*v)),
        GgufValue::Uint16(v) => Some(usize::from(*v)),
        GgufValue::Uint32(v) => usize::try_from(*v).ok(),
        GgufValue::Uint64(v) => usize::try_from(*v).ok(),
        GgufValue::Int32(v) => usize::try_from(*v).ok(),
        GgufValue::Int64(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}

pub(crate) fn read_gguf_bool_kv(gguf: &GgufFile<'_>, key: &str) -> Option<bool> {
    match gguf.metadata_value(key)? {
        GgufValue::Bool(v) => Some(*v),
        GgufValue::Uint8(v) => Some(*v != 0),
        GgufValue::Uint32(v) => Some(*v != 0),
        _ => None,
    }
}

/// Configuration for Kimi-Delta-Attention (`KDA`) channel-wise gated linear recurrence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimiDeltaAttentionConfig {
    /// Number of recurrent query/key/value heads (`hk`).
    pub num_heads: usize,
    /// Per-head key dimension (`dk`).
    pub head_k_dim: usize,
    /// Per-head value dimension (`dv`).
    pub head_v_dim: usize,
    /// Causal depthwise short-convolution kernel width (`>= 1`; `4` in `Kimi-Linear`).
    pub short_conv_kernel: usize,
    /// Epsilon used for per-head L2 Q/K normalization and optional output `RMSNorm`.
    pub norm_eps: f32,
}

impl Default for KimiDeltaAttentionConfig {
    fn default() -> Self {
        Self {
            num_heads: 32,
            head_k_dim: 128,
            head_v_dim: 128,
            short_conv_kernel: 4,
            norm_eps: 1e-5,
        }
    }
}

impl KimiDeltaAttentionConfig {
    /// Flattened query/key width (`num_heads * head_k_dim`).
    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.num_heads * self.head_k_dim
    }

    /// Flattened value/output width (`num_heads * head_v_dim`).
    #[must_use]
    pub const fn value_dim(&self) -> usize {
        self.num_heads * self.head_v_dim
    }

    /// Total concatenated `[q, k, v]` short-convolution width (`2 * key_dim + value_dim`).
    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Required recurrent state element count for `[hk, dk, dv]` layout.
    #[must_use]
    pub const fn state_elems(&self) -> usize {
        self.num_heads * self.head_k_dim * self.head_v_dim
    }

    /// Required rolling causal short-conv history element count (`(kernel - 1) * conv_dim`).
    #[must_use]
    pub const fn conv_hist_elems(&self) -> usize {
        self.short_conv_kernel.saturating_sub(1) * self.conv_dim()
    }

    fn validate(&self, arch: &str) -> Result<(), K3Error> {
        if self.num_heads == 0
            || self.head_k_dim == 0
            || self.head_v_dim == 0
            || self.short_conv_kernel == 0
            || !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "invalid KDA config: num_heads={}, head_k_dim={}, head_v_dim={}, short_conv_kernel={}, norm_eps={}",
                    self.num_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    self.short_conv_kernel,
                    self.norm_eps
                ),
            });
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates all KDA step buffer slices in one pass before mutating state"
)]
fn validate_kda_slice_lengths(
    cfg: &KimiDeltaAttentionConfig,
    state: &[f32],
    conv_hist: &[f32],
    out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay_k: &[f32],
    beta_logits: &[f32],
    short_conv_weights: Option<&[f32]>,
) -> Result<(), K3Error> {
    let key_dim = cfg.key_dim();
    let val_dim = cfg.value_dim();
    let state_elems = cfg.state_elems();
    if q.len() != key_dim
        || k.len() != key_dim
        || v.len() != val_dim
        || out.len() != val_dim
        || decay_k.len() != key_dim
        || beta_logits.len() != cfg.num_heads
        || state.len() != state_elems
    {
        return Err(bounds_err(
            "kda_step",
            0,
            state_elems.saturating_mul(size_of::<f32>()),
            size_of_val(state),
            format!(
                "KDA slice mismatch: expected q/k/decay_k={key_dim}, v/out={val_dim}, beta={}, state={state_elems}",
                cfg.num_heads
            ),
        ));
    }
    if let Some(conv_w) = short_conv_weights {
        let expected_w = cfg.conv_dim() * cfg.short_conv_kernel;
        let expected_hist = cfg.conv_hist_elems();
        if conv_w.len() != expected_w || conv_hist.len() != expected_hist {
            return Err(bounds_err(
                "kda_short_conv",
                0,
                expected_w.saturating_mul(size_of::<f32>()),
                size_of_val(conv_w),
                format!(
                    "KDA shortconv mismatch: weight len {} != {expected_w} or hist len {} != {expected_hist}",
                    conv_w.len(),
                    conv_hist.len()
                ),
            ));
        }
        ensure_all_finite("kda_short_conv_weights", conv_w)?;
        ensure_all_finite("kda_conv_hist", conv_hist)?;
    }
    for (name, slice) in [
        ("kda_q", q),
        ("kda_k", k),
        ("kda_v", v),
        ("kda_decay_k", decay_k),
        ("kda_beta_logits", beta_logits),
    ] {
        ensure_all_finite(name, slice)?;
    }
    for (idx, &d) in decay_k.iter().enumerate() {
        if !(0.0..=1.0).contains(&d) {
            return Err(bounds_err(
                "kda_decay_k",
                idx.saturating_mul(size_of::<f32>()),
                size_of::<f32>(),
                size_of_val(decay_k),
                format!("KDA channel decay {d} at index {idx} must lie in [0.0, 1.0]"),
            ));
        }
    }
    Ok(())
}

/// Applies one Kimi-Delta-Attention (`KDA`) token recurrence step in-place over state `[hk, dk, dv]`.
///
/// Operations executed per token:
/// 1. Optional causal depthwise short-convolution (`short_conv_weights`, `[conv_dim, kernel]`)
///    followed by `SiLU` over concatenated `[q, k, v]`.
/// 2. Per-head L2 normalization on `q` and `k` (`norm_eps`), scaling `q` by `1 / sqrt(head_k_dim)`.
/// 3. Channel-wise decay `decay_k` (`[hk * dk]` in `[0.0, 1.0]`) and per-head write gate
///    `beta = sigmoid(beta_logits)` (`[hk]`).
/// 4. Diagonal-gated `DeltaNet` recurrence per head `h` with state layout `[hk, dk, dv]`:
///    - `S[h, k, v] *= decay_k[h * dk + k]`
///    - `retrieved[v] = sum_k S[h, k, v] * k_h[k]`
///    - `delta[v] = beta[h] * (v_h[v] - retrieved[v])`
///    - `S[h, k, v] += k_h[k] * delta[v]`
///    - `out[h, v] = sum_k S[h, k, v] * q_h[k]`
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] on zero/non-finite config parameters or
/// [`K3Error::TensorBoundsError`] when slice lengths mismatch, values are non-finite, or any
/// entry in `decay_k` falls outside `[0.0, 1.0]`.
#[expect(
    clippy::too_many_arguments,
    reason = "stateless KDA step exposes Q/K/V, channel-wise decay, in_proj_b logits, shortconv, and [hk, dk, dv] state"
)]
pub fn apply_kda_step(
    cfg: &KimiDeltaAttentionConfig,
    state: &mut [f32],
    conv_hist: &mut [f32],
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay_k: &[f32],
    beta_logits: &[f32],
    short_conv_weights: Option<&[f32]>,
) -> Result<(), K3Error> {
    cfg.validate("kimi_linear")?;
    validate_kda_slice_lengths(
        cfg,
        state,
        conv_hist,
        out,
        q,
        k,
        v,
        decay_k,
        beta_logits,
        short_conv_weights,
    )?;

    let key_dim = cfg.key_dim();
    let conv_dim = cfg.conv_dim();
    let mut qkv_act = vec![0.0_f32; conv_dim];
    if let Some(conv_w) = short_conv_weights {
        let mut qkv_raw = Vec::with_capacity(conv_dim);
        qkv_raw.extend_from_slice(q);
        qkv_raw.extend_from_slice(k);
        qkv_raw.extend_from_slice(v);
        apply_causal_conv1d_silu(
            &mut qkv_act,
            &qkv_raw,
            conv_hist,
            Some(conv_w),
            conv_dim,
            cfg.short_conv_kernel,
        );
    } else {
        qkv_act[..key_dim].copy_from_slice(q);
        qkv_act[key_dim..2 * key_dim].copy_from_slice(k);
        qkv_act[2 * key_dim..].copy_from_slice(v);
    }

    let (qk_part, v_part) = qkv_act.split_at_mut(2 * key_dim);
    let (query_part, key_part) = qk_part.split_at_mut(key_dim);
    let dk = cfg.head_k_dim;
    let dv = cfg.head_v_dim;
    l2_norm_heads_inplace(query_part, dk, cfg.norm_eps);
    l2_norm_heads_inplace(key_part, dk, cfg.norm_eps);
    #[expect(clippy::cast_precision_loss, reason = "head_k_dim fits cleanly in f32")]
    let q_scale = 1.0_f32 / (dk as f32).sqrt();
    for vq in &mut *query_part {
        *vq *= q_scale;
    }

    let head_state_len = dk * dv;
    let mut retrieved = vec![0.0_f32; dv];
    let mut delta = vec![0.0_f32; dv];
    for h in 0..cfg.num_heads {
        let s_h = &mut state[h * head_state_len..(h + 1) * head_state_len];
        let q_h = &query_part[h * dk..(h + 1) * dk];
        let k_h = &key_part[h * dk..(h + 1) * dk];
        let v_h = &v_part[h * dv..(h + 1) * dv];
        let d_h = &decay_k[h * dk..(h + 1) * dk];
        let beta_h = sigmoid_f32(beta_logits[h]);

        retrieved.fill(0.0);
        for k_idx in 0..dk {
            let decay_c = d_h[k_idx];
            let k_val = k_h[k_idx];
            let row = &mut s_h[k_idx * dv..(k_idx + 1) * dv];
            for (v_idx, entry) in row.iter_mut().enumerate() {
                let decayed = *entry * decay_c;
                *entry = decayed;
                retrieved[v_idx] += decayed * k_val;
            }
        }
        for v_idx in 0..dv {
            delta[v_idx] = beta_h * (v_h[v_idx] - retrieved[v_idx]);
        }
        let out_h = &mut out[h * dv..(h + 1) * dv];
        out_h.fill(0.0);
        for k_idx in 0..dk {
            let k_val = k_h[k_idx];
            let q_val = q_h[k_idx];
            let row = &mut s_h[k_idx * dv..(k_idx + 1) * dv];
            for (v_idx, entry) in row.iter_mut().enumerate() {
                let updated = *entry + k_val * delta[v_idx];
                *entry = updated;
                out_h[v_idx] += updated * q_val;
            }
        }
    }
    Ok(())
}

/// `Qwen3-Next` (`qwen3next`) hybrid 3:1 `Gated-DeltaNet` + full `GQA` + sparse `MoE` recipe
/// (canonical 512-expert / 10-active default, configurable for synthetic tests).
#[derive(Debug, Clone)]
pub struct Qwen3NextRecipe {
    /// Base 3:1 hybrid `Gated-DeltaNet` + full `QK-norm` `GQA` geometry.
    pub base: Qwen35Recipe,
    /// Total number of routed experts (`512` default).
    pub num_experts: usize,
    /// Active routed experts selected per token (`10` default).
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts (`1` default).
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension (`512` default).
    pub expert_ffn_dim: usize,
}

impl Default for Qwen3NextRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen3NextRecipe {
    /// Creates the canonical `qwen3next` recipe (`512` routed experts, top-`10` active).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: Qwen35Recipe {
                num_layers: 48,
                hidden_dim: 2048,
                ffn_dim: 5120,
                n_heads_q: 16,
                n_heads_kv: 2,
                head_dim: 256,
                vocab_size: 151_936,
                rms_eps: 1e-6,
                rope_theta: 10_000_000.0,
                full_attention_interval: 4,
            },
            num_experts: 512,
            num_experts_per_tok: 10,
            num_shared_experts: 1,
            expert_ffn_dim: 512,
        }
    }

    /// Returns `true` when `layer_idx` runs full `QK-norm` `GQA` instead of `Gated-DeltaNet`.
    #[must_use]
    pub const fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        self.base.is_full_attention_layer(layer_idx)
    }

    /// Returns exact zero-copy [`ActiveExpertByteSpan`] prefetch ranges over packed 3D `*_exps`
    /// tensors for `expert_ids` in `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if packed 3D expert tensors are missing, malformed, or any `expert_id`
    /// exceeds `self.num_experts`.
    pub fn active_expert_byte_spans(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<ActiveExpertByteSpan>, K3Error> {
        collect_active_expert_byte_spans(weights, layer, expert_ids, self.num_experts)
    }

    /// Hydrates a [`Qwen3NextRecipe`] from GGUF [`ModelMetadata`] (`qwen3next.*`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture does not match `"qwen3next"` or
    /// any geometry or `MoE` parameter is invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        ensure_metadata_arch("qwen3next", metadata)?;
        let mut recipe = Self::new();
        if metadata.layer_count() > 0 {
            recipe.base.num_layers = metadata.layer_count();
        }
        if metadata.embedding_dim() > 0 {
            recipe.base.hidden_dim = metadata.embedding_dim();
        }
        if let Some(ffn) = metadata.feed_forward_length() {
            recipe.base.ffn_dim = ffn;
        }
        if metadata.head_count() > 0 {
            recipe.base.n_heads_q = metadata.head_count();
        }
        if metadata.head_count_kv() > 0 {
            recipe.base.n_heads_kv = metadata.head_count_kv();
        }
        if let Some(hd) = metadata.key_length() {
            recipe.base.head_dim = hd;
        }
        if let Some(v) = metadata.vocab_size() {
            recipe.base.vocab_size = v;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.base.rms_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            recipe.base.rope_theta = theta;
        }
        if let Some(n_exp) = metadata.expert_count() {
            recipe.num_experts = n_exp;
        }
        if let Some(top_k) = metadata.expert_used_count() {
            recipe.num_experts_per_tok = top_k;
        }
        if let Some(shared) = metadata.expert_shared_count() {
            recipe.num_shared_experts = shared;
        }
        if let Some(e_ffn) = metadata.expert_feed_forward_length() {
            recipe.expert_ffn_dim = e_ffn;
        }
        recipe.validate_dims()?;
        Ok(recipe)
    }

    /// Hydrates a [`Qwen3NextRecipe`] directly from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if metadata fails validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(interval) = read_gguf_usize_kv(gguf, "qwen3next.full_attention_interval") {
            recipe.base.full_attention_interval = interval;
        }
        if let Some(shared) = read_gguf_usize_kv(gguf, "qwen3next.expert_shared_count") {
            recipe.num_shared_experts = shared;
        }
        recipe.validate_dims()?;
        Ok(recipe)
    }

    fn validate_dims(&self) -> Result<(), K3Error> {
        crate::qwen35::validate_qwen35_spec("qwen3next", &self.base)?;
        validate_moe_dims(
            "qwen3next",
            self.num_experts,
            self.num_experts_per_tok,
            self.expert_ffn_dim,
        )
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

impl ArchRecipe for Qwen3NextRecipe {
    fn architecture_id(&self) -> &'static str {
        "qwen3next"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        ensure_metadata_arch("qwen3next", metadata)?;
        self.validate_dims()?;
        validate_model_quants(metadata, weights, |q| self.supports_quant(q))
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_dims()?;
        execute_qwen35_prefill("qwen3next", &self.base, Some(self.moe_cfg()), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_dims()?;
        execute_qwen35_decode("qwen3next", &self.base, Some(self.moe_cfg()), ctx, weights)
    }
}

/// Hybrid `Kimi-Linear` (`kimi_linear`) and `Kimi-K3` (`kimi_k3`) recipe combining
/// Kimi-Delta-Attention (`KDA`) layers, absorbed Multi-Head Latent Attention (`MLA`) layers,
/// and shared + routed zero-copy 3D `*_exps` sparse `MoE`.
#[derive(Debug, Clone)]
pub struct KimiLinearRecipe {
    /// When `true`, [`ArchRecipe::architecture_id`] reports `"kimi_k3"`; otherwise `"kimi_linear"`.
    pub is_kimi_k3: bool,
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and residual dimension.
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension (for dense lead layers when present).
    pub ffn_dim: usize,
    /// Attention head count used on `MLA` layers.
    pub n_heads: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Standard `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency for decoupled `MLA` rotary dimensions.
    pub rope_theta: f32,
    /// Interval at which full `MLA` layers appear (`4` => 3 `KDA` + 1 `MLA`).
    pub full_attention_interval: usize,
    /// Kimi-Delta-Attention geometry for linear-attention layers.
    pub kda: KimiDeltaAttentionConfig,
    /// Absorbed Multi-Head Latent Attention geometry for full-attention layers.
    pub mla: DeepSeek2MlaConfig,
    /// Total routed expert count.
    pub num_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts.
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Uses sigmoid gating when `true` (or when `exp_probs_b` bias is present).
    pub expert_gating_sigmoid: bool,
    /// Normalizes selected routed expert weights to unit sum when `true`.
    pub expert_weights_norm: bool,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
}

impl Default for KimiLinearRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl KimiLinearRecipe {
    /// Creates a baseline `kimi_linear` recipe (`3:1` `KDA` + `MLA`, `256` experts, top-`8`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            is_kimi_k3: false,
            num_layers: 27,
            hidden_dim: 2304,
            ffn_dim: 9216,
            n_heads: 32,
            vocab_size: 163_840,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            full_attention_interval: 4,
            kda: KimiDeltaAttentionConfig {
                num_heads: 32,
                head_k_dim: 128,
                head_v_dim: 128,
                short_conv_kernel: 4,
                norm_eps: 1e-5,
            },
            mla: DeepSeek2MlaConfig {
                kv_lora_rank: 512,
                q_lora_rank: None,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
            },
            num_experts: 256,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 1024,
            expert_gating_sigmoid: true,
            expert_weights_norm: true,
            expert_weights_scale: 1.0,
        }
    }

    /// Creates a baseline `kimi_k3` recipe (`architecture_id() == "kimi_k3"`).
    #[must_use]
    pub const fn new_kimi_k3() -> Self {
        Self {
            is_kimi_k3: true,
            num_layers: 61,
            hidden_dim: 7168,
            ffn_dim: 18_432,
            n_heads: 64,
            vocab_size: 163_840,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            full_attention_interval: 4,
            kda: KimiDeltaAttentionConfig {
                num_heads: 64,
                head_k_dim: 128,
                head_v_dim: 128,
                short_conv_kernel: 4,
                norm_eps: 1e-5,
            },
            mla: DeepSeek2MlaConfig {
                kv_lora_rank: 512,
                q_lora_rank: Some(1536),
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
            },
            num_experts: 384,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 2048,
            expert_gating_sigmoid: true,
            expert_weights_norm: true,
            expert_weights_scale: 1.0,
        }
    }

    const fn arch_str(&self) -> &'static str {
        if self.is_kimi_k3 {
            "kimi_k3"
        } else {
            "kimi_linear"
        }
    }

    /// Returns `true` when `layer_idx` runs absorbed `MLA` instead of linear `KDA`.
    #[must_use]
    pub const fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        let interval = if self.full_attention_interval == 0 {
            4
        } else {
            self.full_attention_interval
        };
        (layer_idx + 1) % interval == 0
    }

    /// Returns exact zero-copy [`ActiveExpertByteSpan`] prefetch ranges over packed 3D `*_exps`
    /// tensors for `expert_ids` in `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if packed 3D expert tensors are missing, malformed, or any `expert_id`
    /// exceeds `self.num_experts`.
    pub fn active_expert_byte_spans(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<ActiveExpertByteSpan>, K3Error> {
        collect_active_expert_byte_spans(weights, layer, expert_ids, self.num_experts)
    }

    /// Hydrates a [`KimiLinearRecipe`] from GGUF [`ModelMetadata`] (`kimi_linear.*` or `kimi_k3.*`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `metadata.architecture()` is neither
    /// `"kimi_linear"` nor `"kimi_k3"` (nor empty), or if any dimension is invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        let mut recipe = match metadata.architecture() {
            "" | "kimi_linear" => Self::new(),
            "kimi_k3" => Self::new_kimi_k3(),
            other => {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "kimi_linear".to_owned(),
                    reason: format!("expected 'kimi_linear' or 'kimi_k3', got '{other}'"),
                });
            }
        };
        if metadata.layer_count() > 0 {
            recipe.num_layers = metadata.layer_count();
        }
        if metadata.embedding_dim() > 0 {
            recipe.hidden_dim = metadata.embedding_dim();
        }
        if let Some(ffn) = metadata.feed_forward_length() {
            recipe.ffn_dim = ffn;
        }
        if metadata.head_count() > 0 {
            recipe.n_heads = metadata.head_count();
            recipe.kda.num_heads = metadata.head_count();
        }
        if let Some(v) = metadata.vocab_size() {
            recipe.vocab_size = v;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.rms_eps = eps;
            recipe.kda.norm_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            recipe.rope_theta = theta;
        }
        if let Some(rank) = metadata.kv_lora_rank() {
            recipe.mla.kv_lora_rank = rank;
        }
        if let Some(q_rank) = metadata.q_lora_rank() {
            recipe.mla.q_lora_rank = Some(q_rank);
        }
        if let Some(d_nope) = metadata.qk_nope_head_dim() {
            recipe.mla.qk_nope_head_dim = d_nope;
            recipe.kda.head_k_dim = d_nope;
        }
        if let Some(d_r) = metadata.qk_rope_head_dim() {
            recipe.mla.qk_rope_head_dim = d_r;
        }
        if let Some(d_v) = metadata.v_head_dim() {
            recipe.mla.v_head_dim = d_v;
            recipe.kda.head_v_dim = d_v;
        }
        if let Some(conv_k) = metadata.ssm_conv_kernel() {
            recipe.kda.short_conv_kernel = conv_k;
        }
        if let Some(n_exp) = metadata.expert_count() {
            recipe.num_experts = n_exp;
        }
        if let Some(top_k) = metadata.expert_used_count() {
            recipe.num_experts_per_tok = top_k;
        }
        if let Some(shared) = metadata.expert_shared_count() {
            recipe.num_shared_experts = shared;
        }
        if let Some(e_ffn) = metadata.expert_feed_forward_length() {
            recipe.expert_ffn_dim = e_ffn;
        }
        recipe.validate_dims()?;
        Ok(recipe)
    }

    /// Hydrates a [`KimiLinearRecipe`] directly from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if metadata fails validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        let prefix = recipe.arch_str();
        if let Some(interval) =
            read_gguf_usize_kv(gguf, &format!("{prefix}.full_attention_interval"))
        {
            recipe.full_attention_interval = interval;
        }
        if let Some(shared) = read_gguf_usize_kv(gguf, &format!("{prefix}.expert_shared_count")) {
            recipe.num_shared_experts = shared;
        }
        recipe.validate_dims()?;
        Ok(recipe)
    }

    fn validate_dims(&self) -> Result<(), K3Error> {
        let arch = self.arch_str();
        if self.num_layers == 0
            || self.hidden_dim == 0
            || self.n_heads == 0
            || self.mla.kv_lora_rank == 0
            || self.mla.qk_nope_head_dim == 0
            || self.mla.qk_rope_head_dim < 2
            || self.mla.v_head_dim == 0
            || !self.rms_eps.is_finite()
            || self.rms_eps <= 0.0
            || !self.expert_weights_scale.is_finite()
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch} contains zero or non-finite geometry parameters"),
            });
        }
        self.kda.validate(arch)?;
        validate_moe_dims(
            arch,
            self.num_experts,
            self.num_experts_per_tok,
            self.expert_ffn_dim,
        )
    }

    fn cache_spec(&self) -> QwenCacheSpec {
        QwenCacheSpec {
            arch: self.arch_str(),
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            n_heads_q: self.n_heads,
            n_heads_kv: self.n_heads,
            head_dim: self.mla.qk_nope_head_dim + self.mla.qk_rope_head_dim,
            use_qkv_bias: false,
            use_qk_norm: false,
            qwen35_full_interval: Some(self.full_attention_interval),
            num_experts: Some(self.num_experts),
            mla: Some(MlaCacheDims::from_config(self.n_heads, &self.mla)),
        }
    }

    fn scratch_spec(&self) -> DenseAttnLayerSpec {
        DenseAttnLayerSpec {
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads,
            n_heads_kv: self.n_heads,
            head_dim: self.mla.qk_nope_head_dim + self.mla.qk_rope_head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            use_qkv_bias: false,
            use_qk_norm: false,
        }
    }

    fn as_deepseek2_view(&self) -> DeepSeek2Recipe {
        DeepSeek2Recipe {
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads: self.n_heads,
            vocab_size: self.vocab_size,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            mla: self.mla,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            num_shared_experts: self.num_shared_experts,
            expert_ffn_dim: self.expert_ffn_dim,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "supports both direct projections and optional low-rank A/B projection pairs"
)]
fn project_optional_low_rank_or_direct(
    arch: &str,
    weights: &dyn ModelWeights,
    direct_primary: &str,
    direct_aliases: &[&str],
    lora_down_name: &str,
    lora_up_name: &str,
    m: usize,
    hidden_dim: usize,
    out_dim: usize,
    norm_chunk: &[f32],
    prequant: &mut PreQuantBuffers,
) -> Result<Vec<f32>, K3Error> {
    if weights.contains_tensor(lora_down_name) && weights.contains_tensor(lora_up_name) {
        let down_view = weights.tensor(lora_down_name)?;
        let up_view = weights.tensor(lora_up_name)?;
        ensure_quant_supported(arch, &down_view)?;
        ensure_quant_supported(arch, &up_view)?;
        let rank = down_view.num_elements() / hidden_dim.max(1);
        let mut mid = vec![0.0_f32; m * rank];
        matmul_prequant_any(&mut mid, &down_view, norm_chunk, prequant, m)?;
        let mut mid_pq = PreQuantBuffers::with_capacity(rank);
        mid_pq.begin_batch(m, rank);
        let mut out = vec![0.0_f32; m * out_dim];
        matmul_prequant_any(&mut out, &up_view, &mid, &mut mid_pq, m)?;
        return Ok(out);
    }
    let view = resolve_tensor(weights, direct_primary, direct_aliases)?;
    ensure_quant_supported(arch, &view)?;
    let mut out = vec![0.0_f32; m * out_dim];
    matmul_prequant_any(&mut out, &view, norm_chunk, prequant, m)?;
    Ok(out)
}

fn load_kda_short_conv_weights(
    arch: &str,
    layer: usize,
    cfg: &KimiDeltaAttentionConfig,
    weights: &dyn ModelWeights,
) -> Result<Option<Vec<f32>>, K3Error> {
    let conv_dim = cfg.conv_dim();
    let kernel = cfg.short_conv_kernel;
    let fused_primary = format!("blk.{layer}.ssm_conv1d.weight");
    let fused_alias = format!("model.layers.{layer}.self_attn.conv1d.weight");
    if weights.contains_tensor(&fused_primary) || weights.contains_tensor(&fused_alias) {
        return Ok(Some(read_required_matrix_f32(
            weights,
            &fused_primary,
            &[&fused_alias],
            conv_dim * kernel,
            arch,
        )?));
    }

    let q_c = format!("model.layers.{layer}.self_attn.q_conv1d.weight");
    let k_c = format!("model.layers.{layer}.self_attn.k_conv1d.weight");
    let v_c = format!("model.layers.{layer}.self_attn.v_conv1d.weight");
    if weights.contains_tensor(&q_c)
        && weights.contains_tensor(&k_c)
        && weights.contains_tensor(&v_c)
    {
        let key_dim = cfg.key_dim();
        let val_dim = cfg.value_dim();
        let mut out = Vec::with_capacity(conv_dim * kernel);
        out.extend_from_slice(&read_required_matrix_f32(
            weights,
            &q_c,
            &[],
            key_dim * kernel,
            arch,
        )?);
        out.extend_from_slice(&read_required_matrix_f32(
            weights,
            &k_c,
            &[],
            key_dim * kernel,
            arch,
        )?);
        out.extend_from_slice(&read_required_matrix_f32(
            weights,
            &v_c,
            &[],
            val_dim * kernel,
            arch,
        )?);
        return Ok(Some(out));
    }

    if kernel > 1 {
        return Err(bounds_err(
            &fused_primary,
            0,
            conv_dim * kernel * size_of::<f32>(),
            0,
            format!(
                "{arch} layer {layer} with short_conv_kernel={kernel} requires ssm_conv1d.weight or {{q,k,v}}_conv1d.weight"
            ),
        ));
    }
    Ok(None)
}

fn load_kda_decay_params(
    arch: &str,
    layer: usize,
    cfg: &KimiDeltaAttentionConfig,
    weights: &dyn ModelWeights,
) -> Result<(Vec<f32>, Option<Vec<f32>>), K3Error> {
    let key_dim = cfg.key_dim();
    let hk = cfg.num_heads;
    let ssm_a_name = format!("blk.{layer}.ssm_a");
    let ssm_a_w = format!("blk.{layer}.ssm_a.weight");
    let hf_a_log = format!("model.layers.{layer}.self_attn.A_log");
    let ssm_a: Vec<f32> =
        if weights.contains_tensor(&ssm_a_name) || weights.contains_tensor(&ssm_a_w) {
            let view = resolve_tensor(weights, &ssm_a_name, &[&ssm_a_w])?;
            let len = view.num_elements();
            if len != hk && len != key_dim {
                return Err(bounds_err(
                    view.name(),
                    view.offset(),
                    view.byte_len(),
                    view.as_bytes().len(),
                    format!("{arch} layer {layer} ssm_a length {len} must be {hk} or {key_dim}"),
                ));
            }
            read_required_1d_f32(weights, &ssm_a_name, &[&ssm_a_w], len, arch)?
        } else if weights.contains_tensor(&hf_a_log) {
            let view = weights.tensor(&hf_a_log)?;
            let len = view.num_elements();
            if len != hk && len != key_dim {
                return Err(bounds_err(
                    view.name(),
                    view.offset(),
                    view.byte_len(),
                    view.as_bytes().len(),
                    format!("{arch} layer {layer} A_log length {len} must be {hk} or {key_dim}"),
                ));
            }
            read_required_1d_f32(weights, &hf_a_log, &[], len, arch)?
                .into_iter()
                .map(|v| -v.exp())
                .collect()
        } else {
            return Err(bounds_err(
                &ssm_a_name,
                0,
                hk * size_of::<f32>(),
                0,
                format!("{arch} layer {layer} missing required ssm_a / A_log decay parameter"),
            ));
        };

    let dt_primary = format!("blk.{layer}.ssm_dt.bias");
    let dt_alias = format!("model.layers.{layer}.self_attn.dt_bias");
    let dt_bias = if weights.contains_tensor(&dt_primary) || weights.contains_tensor(&dt_alias) {
        let view = resolve_tensor(weights, &dt_primary, &[&dt_alias])?;
        let len = view.num_elements();
        if len != hk && len != key_dim {
            return Err(bounds_err(
                view.name(),
                view.offset(),
                view.byte_len(),
                view.as_bytes().len(),
                format!("{arch} layer {layer} dt_bias length {len} must be {hk} or {key_dim}"),
            ));
        }
        Some(read_required_1d_f32(
            weights,
            &dt_primary,
            &[&dt_alias],
            len,
            arch,
        )?)
    } else {
        None
    };

    Ok((ssm_a, dt_bias))
}

struct KdaProjectedBatch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha_raw: Vec<f32>,
    beta_raw: Vec<f32>,
    out_gate: Option<Vec<f32>>,
}

type KdaQkv = (Vec<f32>, Vec<f32>, Vec<f32>);

fn project_kda_qkv(
    arch: &str,
    layer: usize,
    cfg: &KimiDeltaAttentionConfig,
    m: usize,
    norm_chunk: &[f32],
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<KdaQkv, K3Error> {
    let key_dim = cfg.key_dim();
    let val_dim = cfg.value_dim();
    let q_primary = format!("blk.{layer}.attn_q.weight");
    let q_alias = format!("model.layers.{layer}.self_attn.q_proj.weight");
    if weights.contains_tensor(&q_primary) || weights.contains_tensor(&q_alias) {
        let q_view = resolve_tensor(weights, &q_primary, &[&q_alias])?;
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
        for view in [&q_view, &k_view, &v_view] {
            ensure_quant_supported(arch, view)?;
        }
        let mut q = vec![0.0_f32; m * key_dim];
        let mut k = vec![0.0_f32; m * key_dim];
        let mut v = vec![0.0_f32; m * val_dim];
        matmul_prequant_any(&mut q, &q_view, norm_chunk, prequant, m)?;
        matmul_prequant_any(&mut k, &k_view, norm_chunk, prequant, m)?;
        matmul_prequant_any(&mut v, &v_view, norm_chunk, prequant, m)?;
        return Ok((q, k, v));
    }
    let qkv_view = resolve_tensor(weights, &format!("blk.{layer}.attn_qkv.weight"), &[])?;
    ensure_quant_supported(arch, &qkv_view)?;
    let conv_dim = cfg.conv_dim();
    let mut qkv = vec![0.0_f32; m * conv_dim];
    matmul_prequant_any(&mut qkv, &qkv_view, norm_chunk, prequant, m)?;
    let mut q = vec![0.0_f32; m * key_dim];
    let mut k = vec![0.0_f32; m * key_dim];
    let mut v = vec![0.0_f32; m * val_dim];
    for t in 0..m {
        let row = &qkv[t * conv_dim..(t + 1) * conv_dim];
        q[t * key_dim..(t + 1) * key_dim].copy_from_slice(&row[..key_dim]);
        k[t * key_dim..(t + 1) * key_dim].copy_from_slice(&row[key_dim..2 * key_dim]);
        v[t * val_dim..(t + 1) * val_dim].copy_from_slice(&row[2 * key_dim..]);
    }
    Ok((q, k, v))
}

#[expect(
    clippy::too_many_arguments,
    reason = "KDA batch projection loads Q/K/V, channel-wise decay, in_proj_b beta, and optional output gate"
)]
fn project_kda_batch(
    arch: &str,
    layer: usize,
    cfg: &KimiDeltaAttentionConfig,
    hidden_dim: usize,
    m: usize,
    norm_chunk: &[f32],
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<KdaProjectedBatch, K3Error> {
    let key_dim = cfg.key_dim();
    let val_dim = cfg.value_dim();
    let hk = cfg.num_heads;
    prequant.begin_batch(m, hidden_dim);

    let (q, k, v) = project_kda_qkv(arch, layer, cfg, m, norm_chunk, prequant, weights)?;
    let alpha_raw = project_optional_low_rank_or_direct(
        arch,
        weights,
        &format!("blk.{layer}.ssm_alpha.weight"),
        &[
            &format!("blk.{layer}.attn_f_proj.weight"),
            &format!("model.layers.{layer}.self_attn.f_proj.weight"),
        ],
        &format!("model.layers.{layer}.self_attn.f_a_proj.weight"),
        &format!("model.layers.{layer}.self_attn.f_b_proj.weight"),
        m,
        hidden_dim,
        key_dim,
        norm_chunk,
        prequant,
    )?;

    let beta_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.ssm_beta.weight"),
        &[
            &format!("blk.{layer}.in_proj_b.weight"),
            &format!("model.layers.{layer}.self_attn.b_proj.weight"),
            &format!("model.layers.{layer}.self_attn.in_proj_b.weight"),
        ],
    )?;
    ensure_quant_supported(arch, &beta_view)?;
    let mut beta_raw = vec![0.0_f32; m * hk];
    matmul_prequant_any(&mut beta_raw, &beta_view, norm_chunk, prequant, m)?;

    let gate_primary = format!("blk.{layer}.attn_gate.weight");
    let gate_alias = format!("model.layers.{layer}.self_attn.g_proj.weight");
    let g_a = format!("model.layers.{layer}.self_attn.g_a_proj.weight");
    let g_b = format!("model.layers.{layer}.self_attn.g_b_proj.weight");
    let has_gate = weights.contains_tensor(&gate_primary)
        || weights.contains_tensor(&gate_alias)
        || (weights.contains_tensor(&g_a) && weights.contains_tensor(&g_b));
    let out_gate = if has_gate {
        Some(project_optional_low_rank_or_direct(
            arch,
            weights,
            &gate_primary,
            &[&gate_alias],
            &g_a,
            &g_b,
            m,
            hidden_dim,
            val_dim,
            norm_chunk,
            prequant,
        )?)
    } else {
        None
    };

    Ok(KdaProjectedBatch {
        q,
        k,
        v,
        alpha_raw,
        beta_raw,
        out_gate,
    })
}

fn load_optional_kda_o_norm(
    arch: &str,
    layer: usize,
    cfg: &KimiDeltaAttentionConfig,
    weights: &dyn ModelWeights,
) -> Result<Option<Vec<f32>>, K3Error> {
    let val_dim = cfg.value_dim();
    let o_norm_primary = format!("blk.{layer}.ssm_norm.weight");
    let o_norm_alias = format!("model.layers.{layer}.self_attn.o_norm.weight");
    if !weights.contains_tensor(&o_norm_primary) && !weights.contains_tensor(&o_norm_alias) {
        return Ok(None);
    }
    let view = resolve_tensor(weights, &o_norm_primary, &[&o_norm_alias])?;
    let len = view.num_elements();
    if len != cfg.head_v_dim && len != val_dim {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "{arch} layer {layer} ssm_norm length {len} must be {} or {val_dim}",
                cfg.head_v_dim
            ),
        ));
    }
    Ok(Some(read_required_1d_f32(
        weights,
        &o_norm_primary,
        &[&o_norm_alias],
        len,
        arch,
    )?))
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs token-by-token KDA recurrence, optional output RMSNorm, and sigmoid gate"
)]
fn run_kda_token_loop(
    cfg: &KimiDeltaAttentionConfig,
    projected: &KdaProjectedBatch,
    ssm_a: &[f32],
    dt_bias: Option<&[f32]>,
    conv_w: Option<&[f32]>,
    o_norm: Option<&[f32]>,
    m: usize,
    state: &mut [f32],
    conv_hist: &mut [f32],
    head_tmp: &mut [f32],
) -> Result<Vec<f32>, K3Error> {
    let key_dim = cfg.key_dim();
    let val_dim = cfg.value_dim();
    let mut out_all = vec![0.0_f32; m * val_dim];
    let mut decay_k = vec![0.0_f32; key_dim];

    for t in 0..m {
        for h in 0..cfg.num_heads {
            for k_idx in 0..cfg.head_k_dim {
                let c = h * cfg.head_k_dim + k_idx;
                let a = if ssm_a.len() == key_dim {
                    ssm_a[c]
                } else {
                    ssm_a[h]
                };
                let dt_b = dt_bias.map_or(0.0, |b| if b.len() == key_dim { b[c] } else { b[h] });
                let g = softplus_scalar(projected.alpha_raw[t * key_dim + c] + dt_b) * a;
                decay_k[c] = g.clamp(-30.0, 0.0).exp();
            }
        }
        let out_t = &mut out_all[t * val_dim..(t + 1) * val_dim];
        apply_kda_step(
            cfg,
            state,
            conv_hist,
            out_t,
            &projected.q[t * key_dim..(t + 1) * key_dim],
            &projected.k[t * key_dim..(t + 1) * key_dim],
            &projected.v[t * val_dim..(t + 1) * val_dim],
            &decay_k,
            &projected.beta_raw[t * cfg.num_heads..(t + 1) * cfg.num_heads],
            conv_w,
        )?;
        if let Some(norm_w) = o_norm {
            if norm_w.len() == cfg.head_v_dim {
                apply_per_head_rmsnorm_into(
                    out_t,
                    cfg.head_v_dim,
                    norm_w,
                    cfg.norm_eps,
                    &mut head_tmp[..cfg.head_v_dim],
                )?;
            } else {
                let mut tmp = vec![0.0_f32; val_dim];
                rmsnorm(&mut tmp, out_t, norm_w, cfg.norm_eps)?;
                out_t.copy_from_slice(&tmp);
            }
        }
        if let Some(gate) = projected.out_gate.as_deref() {
            for (dst, &gv) in out_t
                .iter_mut()
                .zip(gate[t * val_dim..(t + 1) * val_dim].iter())
            {
                *dst *= sigmoid_f32(gv);
            }
        }
    }
    Ok(out_all)
}

#[expect(
    clippy::too_many_arguments,
    reason = "KDA sublayer coordinates norm, projections, causal shortconv, recurrence, output gate, and residual"
)]
fn run_kda_sublayer_batch(
    recipe: &KimiLinearRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let arch = recipe.arch_str();
    let cfg = &recipe.kda;
    let hidden_dim = recipe.hidden_dim;
    let val_dim = cfg.value_dim();
    let state_len = cfg.state_elems();

    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        recipe.rms_eps,
    )?;

    let conv_w = load_kda_short_conv_weights(arch, layer, cfg, weights)?;
    let conv_hist_len = if conv_w.is_some() {
        cfg.conv_hist_elems()
    } else {
        0
    };
    let total_needed = state_len + conv_hist_len;
    if layer_kv.len() < total_needed {
        return Err(bounds_err(
            "kda_kv_cache",
            0,
            total_needed.saturating_mul(size_of::<f32>()),
            size_of_val(layer_kv),
            format!(
                "{arch} layer {layer} KDA state buffer length {} < required {total_needed} (state={state_len}, conv_hist={conv_hist_len})",
                layer_kv.len()
            ),
        ));
    }
    if start_pos == 0 {
        layer_kv[..total_needed].fill(0.0);
    }

    let (ssm_a, dt_bias) = load_kda_decay_params(arch, layer, cfg, weights)?;
    let projected = project_kda_batch(
        arch,
        layer,
        cfg,
        hidden_dim,
        m,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        weights,
    )?;
    let o_norm = load_optional_kda_o_norm(arch, layer, cfg, weights)?;

    if bs.head_tmp.len() < cfg.head_v_dim {
        bs.head_tmp.resize(cfg.head_v_dim, 0.0_f32);
    }
    let (state, conv_hist) = layer_kv[..total_needed].split_at_mut(state_len);
    let out_all = run_kda_token_loop(
        cfg,
        &projected,
        &ssm_a,
        dt_bias.as_deref(),
        conv_w.as_deref(),
        o_norm.as_deref(),
        m,
        state,
        conv_hist,
        &mut bs.head_tmp,
    )?;

    let o_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.ssm_out.weight"),
        &[
            &format!("blk.{layer}.attn_output.weight"),
            &format!("model.layers.{layer}.self_attn.o_proj.weight"),
        ],
    )?;
    ensure_quant_supported(arch, &o_view)?;
    bs.prequant.begin_batch(m, val_dim);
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

#[expect(
    clippy::too_many_arguments,
    reason = "hybrid KDA+MLA chunk runner passes recipe, caches, scratch buffers, KV slice, and weights"
)]
fn run_kimi_batched_chunk(
    recipe: &KimiLinearRecipe,
    start_pos: usize,
    chunk_len: usize,
    cache: &QwenModelCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let arch = recipe.arch_str();
    let layers = recipe.num_layers;
    let spec = recipe.scratch_spec();
    let mla_view = recipe.as_deepseek2_view();
    let layer_stride = kv_cache.len() / layers.max(1);
    let moe_cfg = Some(MoeLayerConfig {
        num_experts: recipe.num_experts,
        top_k: recipe.num_experts_per_tok,
        expert_ffn_dim: recipe.expert_ffn_dim,
        use_shared: recipe.num_shared_experts > 0,
    });

    for layer in 0..layers {
        let layer_cache = &cache.layers[layer];
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        if recipe.is_full_attention_layer(layer) {
            run_deepseek2_mla_sublayer_batch(
                arch,
                &mla_view,
                layer,
                start_pos,
                chunk_len,
                layer_cache,
                bs,
                layer_kv,
                weights,
            )?;
        } else {
            run_kda_sublayer_batch(
                recipe,
                layer,
                start_pos,
                chunk_len,
                layer_cache,
                bs,
                layer_kv,
                weights,
            )?;
        }

        let gating = if recipe.expert_gating_sigmoid || layer_cache.exp_probs_bias.is_some() {
            MoeGatingFunc::Sigmoid
        } else {
            MoeGatingFunc::Softmax
        };
        run_batched_moe_or_dense_ffn_cached(
            spec,
            layer,
            moe_cfg,
            MoeOptions {
                gating,
                exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
                shexp_gate: layer_cache.shexp_gate.as_deref(),
                expert_weights_scale: recipe.expert_weights_scale,
                expert_weights_norm: recipe.expert_weights_norm,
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

impl ArchRecipe for KimiLinearRecipe {
    fn architecture_id(&self) -> &'static str {
        self.arch_str()
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        ensure_metadata_arch(self.arch_str(), metadata)?;
        self.validate_dims()?;
        validate_model_quants(metadata, weights, |q| self.supports_quant(q))
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_dims()?;
        let arch = self.arch_str();
        let hidden_dim = self.hidden_dim;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        let bounds = validate_prefill_bounds(ctx, arch, hidden_dim)?;
        let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
        let start_pos = bounds.start_pos;
        let total_new = num_soft + prompt.len();

        let cache = get_or_build_model_cache(self.cache_spec(), weights)?;
        let max_chunk = total_new.clamp(1, PREFILL_CHUNK_TOKENS);
        let mut bs = QwenBatchScratch::new(self.scratch_spec(), max_chunk);
        let mut moe_scratch = MoeScratch::new(hidden_dim, self.expert_ffn_dim, self.num_experts);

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
            run_kimi_batched_chunk(
                self,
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
                rmsnorm(normed_last, last_hidden, &cache.output_norm, self.rms_eps)?;
                project_lm_head_prequant(weights, normed_last, final_logits, &mut bs.prequant)?;
            }
            offset += chunk_len;
        }

        ctx.advance_position(total_new)?;
        Ok(())
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_dims()?;
        let arch = self.arch_str();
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
        let cache = get_or_build_model_cache(self.cache_spec(), weights)?;
        with_qwen_batch_scratch(self.scratch_spec(), 1, |bs| {
            with_moe_scratch(
                self.hidden_dim,
                self.expert_ffn_dim,
                self.num_experts,
                |moe_scratch| {
                    embed_token_into(tok, &mut bs.hidden[..self.hidden_dim], weights)?;
                    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
                    run_kimi_batched_chunk(
                        self,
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
                            &mut bs.norm[..self.hidden_dim],
                            &bs.hidden[..self.hidden_dim],
                            &cache.output_norm,
                            self.rms_eps,
                        )?;
                        project_lm_head_prequant(
                            weights,
                            &bs.norm[..self.hidden_dim],
                            step_logits,
                            &mut bs.prequant,
                        )?;
                    }
                    Ok(())
                },
            )
        })?;
        ctx.advance_position(1)?;
        Ok(())
    }
}
