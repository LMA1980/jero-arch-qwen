//! Milestone M13 sparse `MoE` execution recipes:
//! - [`BailingMoe3Recipe`] (`"bailingmoe3"`): hybrid linear-attention + full `GQA` + sparse `MoE`
//!   with expert-bias routing (`exp_probs_b`) and zero-copy 3D `*_exps` dispatch.
//! - [`Step35Recipe`] (`"step35"`): high-expert-count reasoning `MoE` with optional shared expert
//!   and zero-copy 3D `*_exps` slicing.
//! - [`CloverMoeRecipe`] (`"clover_moe"`): sparse `MoE` with zero-copy 3D `*_exps` slicing and
//!   [`ActiveExpertByteSpan`] prefetch metadata.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType,
};

use crate::cache::{QwenCacheSpec, QwenModelCache, get_or_build_model_cache};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch, embed_prefill_chunk,
    embed_token_into, is_supported_quant, project_lm_head_prequant, validate_prefill_bounds,
    with_qwen_batch_scratch,
};
use crate::kernels_compat::rmsnorm;
use crate::kimi_kda::{
    ActiveExpertByteSpan, collect_active_expert_byte_spans, ensure_metadata_arch,
    read_gguf_bool_kv, read_gguf_usize_kv, validate_model_quants, validate_moe_dims,
};
use crate::qwen3_moe::{
    MoeActivation, MoeGatingFunc, MoeLayerConfig, MoeOptions, MoeScratch,
    run_batched_moe_or_dense_ffn_cached, select_experts_with_options, with_moe_scratch,
};
use crate::qwen35::{
    DeltaNetZGate, Qwen35Recipe, is_gguf_deltanet_layer, run_gguf_deltanet_batch,
    run_legacy_deltanet_batch, run_qwen35_full_attn_batch,
};

#[derive(Debug, Clone, Copy)]
struct M13MoeExecSpec {
    arch: &'static str,
    base: DenseAttnLayerSpec,
    num_layers: usize,
    full_attention_interval: Option<usize>,
    num_experts: usize,
    num_experts_per_tok: usize,
    num_shared_experts: usize,
    expert_ffn_dim: usize,
    expert_gating_sigmoid: bool,
    expert_weights_norm: bool,
    expert_weights_scale: f32,
}

impl M13MoeExecSpec {
    fn validate(&self) -> Result<(), K3Error> {
        if self.num_layers == 0
            || self.base.hidden_dim == 0
            || self.base.n_heads_q == 0
            || self.base.n_heads_kv == 0
            || self.base.head_dim < 2
            || !self.base.rms_eps.is_finite()
            || self.base.rms_eps <= 0.0
            || !self.expert_weights_scale.is_finite()
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: format!(
                    "{} contains zero or non-finite geometry parameters",
                    self.arch
                ),
            });
        }
        validate_moe_dims(
            self.arch,
            self.num_experts,
            self.num_experts_per_tok,
            self.expert_ffn_dim,
        )
    }

    const fn cache_spec(&self) -> QwenCacheSpec {
        QwenCacheSpec {
            arch: self.arch,
            num_layers: self.num_layers,
            hidden_dim: self.base.hidden_dim,
            n_heads_q: self.base.n_heads_q,
            n_heads_kv: self.base.n_heads_kv,
            head_dim: self.base.head_dim,
            use_qkv_bias: false,
            use_qk_norm: self.base.use_qk_norm,
            qwen35_full_interval: self.full_attention_interval,
            num_experts: Some(self.num_experts),
            mla: None,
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

    const fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        match self.full_attention_interval {
            Some(interval) => {
                let eff = if interval == 0 { 4 } else { interval };
                (layer_idx + 1) % eff == 0
            }
            None => true,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared M13 MoE chunk runner coordinates hybrid/full attention and zero-copy 3D expert dispatch"
)]
fn run_m13_moe_batched_chunk(
    spec: &M13MoeExecSpec,
    start_pos: usize,
    chunk_len: usize,
    cache: &QwenModelCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let layer_stride = kv_cache.len() / spec.num_layers.max(1);
    let moe_cfg = Some(spec.moe_cfg());

    for layer in 0..spec.num_layers {
        let layer_cache = &cache.layers[layer];
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        let force_deltanet = spec.full_attention_interval.is_some()
            && (weights.contains_tensor(&format!("blk.{layer}.ssm_a.weight"))
                || weights.contains_tensor(&format!("blk.{layer}.ssm_a")));
        let is_full = !force_deltanet && spec.is_full_attention_layer(layer);

        if is_full {
            run_qwen35_full_attn_batch(
                spec.arch,
                spec.base,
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
                spec.arch,
                spec.base,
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
                spec.arch,
                spec.base,
                layer,
                start_pos,
                chunk_len,
                layer_cache,
                bs,
                layer_kv,
                weights,
            )?;
        }

        let gating = if spec.expert_gating_sigmoid || layer_cache.exp_probs_bias.is_some() {
            MoeGatingFunc::Sigmoid
        } else {
            MoeGatingFunc::Softmax
        };
        run_batched_moe_or_dense_ffn_cached(
            spec.base,
            layer,
            moe_cfg,
            MoeOptions {
                gating,
                exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
                shexp_gate: layer_cache.shexp_gate.as_deref(),
                expert_weights_scale: spec.expert_weights_scale,
                expert_weights_norm: spec.expert_weights_norm,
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

fn execute_m13_moe_prefill(
    spec: &M13MoeExecSpec,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    spec.validate()?;
    let hidden_dim = spec.base.hidden_dim;
    let prompt = ctx
        .jump_forward_tokens()
        .unwrap_or_else(|| ctx.prompt_tokens())
        .to_vec();
    let bounds = validate_prefill_bounds(ctx, spec.arch, hidden_dim)?;
    let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
    let start_pos = bounds.start_pos;
    let total_new = num_soft + prompt.len();

    let cache = get_or_build_model_cache(spec.cache_spec(), weights)?;
    let max_chunk = total_new.clamp(1, PREFILL_CHUNK_TOKENS);
    let mut bs = QwenBatchScratch::new(spec.base, max_chunk);
    let mut moe_scratch = MoeScratch::new(hidden_dim, spec.expert_ffn_dim, spec.num_experts);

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
        run_m13_moe_batched_chunk(
            spec,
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
            rmsnorm(
                normed_last,
                last_hidden,
                &cache.output_norm,
                spec.base.rms_eps,
            )?;
            project_lm_head_prequant(weights, normed_last, final_logits, &mut bs.prequant)?;
        }
        offset += chunk_len;
    }

    ctx.advance_position(total_new)?;
    Ok(())
}

fn execute_m13_moe_decode(
    spec: &M13MoeExecSpec,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    spec.validate()?;
    let tok = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: spec.arch.to_owned(),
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
    let cache = get_or_build_model_cache(spec.cache_spec(), weights)?;
    let hidden_dim = spec.base.hidden_dim;
    with_qwen_batch_scratch(spec.base, 1, |bs| {
        with_moe_scratch(
            hidden_dim,
            spec.expert_ffn_dim,
            spec.num_experts,
            |moe_scratch| {
                embed_token_into(tok, &mut bs.hidden[..hidden_dim], weights)?;
                let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
                run_m13_moe_batched_chunk(
                    spec,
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
                        &mut bs.norm[..hidden_dim],
                        &bs.hidden[..hidden_dim],
                        &cache.output_norm,
                        spec.base.rms_eps,
                    )?;
                    project_lm_head_prequant(
                        weights,
                        &bs.norm[..hidden_dim],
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

/// `BailingMoe3` (`bailingmoe3`) hybrid linear-attention + full `GQA` + sparse `MoE` recipe with
/// expert-bias routing (`exp_probs_b`) and zero-copy 3D `*_exps` dispatch.
#[derive(Debug, Clone)]
pub struct BailingMoe3Recipe {
    /// Base hybrid linear-attention + full `GQA` geometry.
    pub base: Qwen35Recipe,
    /// Total routed expert count (`256` default).
    pub num_experts: usize,
    /// Active routed experts selected per token (`8` default).
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts (`1` default).
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension (`512` default).
    pub expert_ffn_dim: usize,
    /// Uses sigmoid gating when `true` (and always when `exp_probs_b` is present).
    pub expert_gating_sigmoid: bool,
    /// Normalizes selected routed expert weights to unit sum when `true`.
    pub expert_weights_norm: bool,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
}

impl Default for BailingMoe3Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl BailingMoe3Recipe {
    /// Creates a baseline `bailingmoe3` hybrid `MoE` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: Qwen35Recipe {
                num_layers: 32,
                hidden_dim: 2048,
                ffn_dim: 6144,
                n_heads_q: 16,
                n_heads_kv: 4,
                head_dim: 128,
                vocab_size: 157_184,
                rms_eps: 1e-6,
                rope_theta: 1_000_000.0,
                full_attention_interval: 4,
            },
            num_experts: 256,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 512,
            expert_gating_sigmoid: true,
            expert_weights_norm: true,
            expert_weights_scale: 1.0,
        }
    }

    /// Returns `true` when `layer_idx` runs full `GQA` instead of linear attention.
    #[must_use]
    pub const fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        self.base.is_full_attention_layer(layer_idx)
    }

    /// Selects top-`k` experts using `BailingMoe3` expert-bias routing (`exp_probs_b`).
    ///
    /// Bias shifts expert selection scores without distorting the unbiased gating weights returned
    /// for active experts.
    #[must_use]
    pub fn select_biased_experts(
        &self,
        router_logits: &[f32],
        exp_probs_bias: Option<&[f32]>,
    ) -> Vec<(usize, f32)> {
        let gating = if self.expert_gating_sigmoid || exp_probs_bias.is_some() {
            MoeGatingFunc::Sigmoid
        } else {
            MoeGatingFunc::Softmax
        };
        select_experts_with_options(
            router_logits,
            self.num_experts_per_tok,
            MoeOptions {
                gating,
                shexp_gate: None,
                exp_probs_bias,
                expert_weights_scale: self.expert_weights_scale,
                expert_weights_norm: self.expert_weights_norm,
                activation: MoeActivation::SwiGlu,
                moe_cache: None,
            },
        )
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

    /// Hydrates a [`BailingMoe3Recipe`] from GGUF [`ModelMetadata`] (`bailingmoe3.*`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture does not match `"bailingmoe3"`
    /// or any geometry or `MoE` parameter is invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        ensure_metadata_arch("bailingmoe3", metadata)?;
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
        recipe.exec_spec().validate()?;
        Ok(recipe)
    }

    /// Hydrates a [`BailingMoe3Recipe`] directly from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if metadata fails validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(interval) = read_gguf_usize_kv(gguf, "bailingmoe3.full_attention_interval") {
            recipe.base.full_attention_interval = interval;
        }
        if let Some(shared) = read_gguf_usize_kv(gguf, "bailingmoe3.expert_shared_count") {
            recipe.num_shared_experts = shared;
        }
        if let Some(norm) = read_gguf_bool_kv(gguf, "bailingmoe3.expert_weights_norm") {
            recipe.expert_weights_norm = norm;
        }
        recipe.exec_spec().validate()?;
        Ok(recipe)
    }

    const fn exec_spec(&self) -> M13MoeExecSpec {
        M13MoeExecSpec {
            arch: "bailingmoe3",
            base: DenseAttnLayerSpec {
                hidden_dim: self.base.hidden_dim,
                ffn_dim: self.base.ffn_dim,
                n_heads_q: self.base.n_heads_q,
                n_heads_kv: self.base.n_heads_kv,
                head_dim: self.base.head_dim,
                rms_eps: self.base.rms_eps,
                rope_theta: self.base.rope_theta,
                use_qkv_bias: false,
                use_qk_norm: true,
            },
            num_layers: self.base.num_layers,
            full_attention_interval: Some(self.base.full_attention_interval),
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            num_shared_experts: self.num_shared_experts,
            expert_ffn_dim: self.expert_ffn_dim,
            expert_gating_sigmoid: self.expert_gating_sigmoid,
            expert_weights_norm: self.expert_weights_norm,
            expert_weights_scale: self.expert_weights_scale,
        }
    }
}

impl ArchRecipe for BailingMoe3Recipe {
    fn architecture_id(&self) -> &'static str {
        "bailingmoe3"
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
        ensure_metadata_arch("bailingmoe3", metadata)?;
        self.exec_spec().validate()?;
        validate_model_quants(metadata, weights, |q| self.supports_quant(q))
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_m13_moe_prefill(&self.exec_spec(), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_m13_moe_decode(&self.exec_spec(), ctx, weights)
    }
}

/// `Step3.5` (`step35`) high-expert-count reasoning `MoE` recipe with optional shared expert and
/// zero-copy 3D `*_exps` slicing.
#[derive(Debug, Clone)]
pub struct Step35Recipe {
    /// Transformer block layer count (`45` default).
    pub num_layers: usize,
    /// Model embedding and hidden dimension (`4096` default).
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension (for leading dense layers when present).
    pub ffn_dim: usize,
    /// Query attention head count (`32` default).
    pub n_heads_q: usize,
    /// Key/value head count (`8` default).
    pub n_heads_kv: usize,
    /// Per-head dimension (`128` default).
    pub head_dim: usize,
    /// Vocabulary size (`128_815` default).
    pub vocab_size: usize,
    /// Standard `RMSNorm` epsilon (`1e-5` default).
    pub rms_eps: f32,
    /// `RoPE` base frequency (`1_000_000.0` default).
    pub rope_theta: f32,
    /// Total routed expert count (`288` default).
    pub num_experts: usize,
    /// Active routed experts selected per token (`8` default).
    pub num_experts_per_tok: usize,
    /// Optional shared expert count (`1` default; `0` disables shared expert).
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension (`1280` default).
    pub expert_ffn_dim: usize,
    /// Uses sigmoid gating when `true` (and always when `exp_probs_b` is present).
    pub expert_gating_sigmoid: bool,
    /// Normalizes selected routed expert weights to unit sum when `true`.
    pub expert_weights_norm: bool,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
    /// Loads optional per-head `QK-norm` tensors when present.
    pub use_qk_norm: bool,
}

impl Default for Step35Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Step35Recipe {
    /// Creates a baseline `step35` high-expert-count reasoning `MoE` recipe (`288` experts, top-`8`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 45,
            hidden_dim: 4096,
            ffn_dim: 11_264,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            vocab_size: 128_815,
            rms_eps: 1e-5,
            rope_theta: 1_000_000.0,
            num_experts: 288,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 1280,
            expert_gating_sigmoid: true,
            expert_weights_norm: true,
            expert_weights_scale: 1.0,
            use_qk_norm: true,
        }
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

    /// Hydrates a [`Step35Recipe`] from GGUF [`ModelMetadata`] (`step35.*`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture does not match `"step35"` or
    /// any geometry or `MoE` parameter is invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        ensure_metadata_arch("step35", metadata)?;
        let mut recipe = Self::new();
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
            recipe.n_heads_q = metadata.head_count();
        }
        if metadata.head_count_kv() > 0 {
            recipe.n_heads_kv = metadata.head_count_kv();
        }
        if let Some(hd) = metadata.key_length() {
            recipe.head_dim = hd;
        }
        if let Some(v) = metadata.vocab_size() {
            recipe.vocab_size = v;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.rms_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            recipe.rope_theta = theta;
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
        recipe.exec_spec().validate()?;
        Ok(recipe)
    }

    /// Hydrates a [`Step35Recipe`] directly from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if metadata fails validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(shared) = read_gguf_usize_kv(gguf, "step35.expert_shared_count") {
            recipe.num_shared_experts = shared;
        }
        if let Some(norm) = read_gguf_bool_kv(gguf, "step35.expert_weights_norm") {
            recipe.expert_weights_norm = norm;
        }
        recipe.exec_spec().validate()?;
        Ok(recipe)
    }

    const fn exec_spec(&self) -> M13MoeExecSpec {
        M13MoeExecSpec {
            arch: "step35",
            base: DenseAttnLayerSpec {
                hidden_dim: self.hidden_dim,
                ffn_dim: self.ffn_dim,
                n_heads_q: self.n_heads_q,
                n_heads_kv: self.n_heads_kv,
                head_dim: self.head_dim,
                rms_eps: self.rms_eps,
                rope_theta: self.rope_theta,
                use_qkv_bias: false,
                use_qk_norm: self.use_qk_norm,
            },
            num_layers: self.num_layers,
            full_attention_interval: None,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            num_shared_experts: self.num_shared_experts,
            expert_ffn_dim: self.expert_ffn_dim,
            expert_gating_sigmoid: self.expert_gating_sigmoid,
            expert_weights_norm: self.expert_weights_norm,
            expert_weights_scale: self.expert_weights_scale,
        }
    }
}

impl ArchRecipe for Step35Recipe {
    fn architecture_id(&self) -> &'static str {
        "step35"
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
        ensure_metadata_arch("step35", metadata)?;
        self.exec_spec().validate()?;
        validate_model_quants(metadata, weights, |q| self.supports_quant(q))
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_m13_moe_prefill(&self.exec_spec(), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_m13_moe_decode(&self.exec_spec(), ctx, weights)
    }
}

/// `CloverMoe` (`clover_moe`) sparse `MoE` recipe with zero-copy 3D `*_exps` slicing and
/// [`ActiveExpertByteSpan`] prefetch metadata.
#[derive(Debug, Clone)]
pub struct CloverMoeRecipe {
    /// Transformer block layer count (`32` default).
    pub num_layers: usize,
    /// Model embedding and hidden dimension (`2048` default).
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension (for dense lead layers when present).
    pub ffn_dim: usize,
    /// Query attention head count (`16` default).
    pub n_heads_q: usize,
    /// Key/value head count (`4` default).
    pub n_heads_kv: usize,
    /// Per-head dimension (`128` default).
    pub head_dim: usize,
    /// Vocabulary size (`151_936` default).
    pub vocab_size: usize,
    /// Standard `RMSNorm` epsilon (`1e-6` default).
    pub rms_eps: f32,
    /// `RoPE` base frequency (`1_000_000.0` default).
    pub rope_theta: f32,
    /// Total routed expert count (`64` default).
    pub num_experts: usize,
    /// Active routed experts selected per token (`8` default).
    pub num_experts_per_tok: usize,
    /// Optional shared expert count (`0` default).
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension (`768` default).
    pub expert_ffn_dim: usize,
    /// Uses sigmoid gating when `true` (and always when `exp_probs_b` is present).
    pub expert_gating_sigmoid: bool,
    /// Normalizes selected routed expert weights to unit sum when `true`.
    pub expert_weights_norm: bool,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
}

impl Default for CloverMoeRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl CloverMoeRecipe {
    /// Creates a baseline `clover_moe` sparse `MoE` recipe (`64` experts, top-`8`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 32,
            hidden_dim: 2048,
            ffn_dim: 6144,
            n_heads_q: 16,
            n_heads_kv: 4,
            head_dim: 128,
            vocab_size: 151_936,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            num_experts: 64,
            num_experts_per_tok: 8,
            num_shared_experts: 0,
            expert_ffn_dim: 768,
            expert_gating_sigmoid: false,
            expert_weights_norm: true,
            expert_weights_scale: 1.0,
        }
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

    /// Hydrates a [`CloverMoeRecipe`] from GGUF [`ModelMetadata`] (`clover_moe.*`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture does not match `"clover_moe"`
    /// or any geometry or `MoE` parameter is invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        ensure_metadata_arch("clover_moe", metadata)?;
        let mut recipe = Self::new();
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
            recipe.n_heads_q = metadata.head_count();
        }
        if metadata.head_count_kv() > 0 {
            recipe.n_heads_kv = metadata.head_count_kv();
        }
        if let Some(hd) = metadata.key_length() {
            recipe.head_dim = hd;
        }
        if let Some(v) = metadata.vocab_size() {
            recipe.vocab_size = v;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.rms_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            recipe.rope_theta = theta;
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
        recipe.exec_spec().validate()?;
        Ok(recipe)
    }

    /// Hydrates a [`CloverMoeRecipe`] directly from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if metadata fails validation.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(shared) = read_gguf_usize_kv(gguf, "clover_moe.expert_shared_count") {
            recipe.num_shared_experts = shared;
        }
        if let Some(norm) = read_gguf_bool_kv(gguf, "clover_moe.expert_weights_norm") {
            recipe.expert_weights_norm = norm;
        }
        recipe.exec_spec().validate()?;
        Ok(recipe)
    }

    const fn exec_spec(&self) -> M13MoeExecSpec {
        M13MoeExecSpec {
            arch: "clover_moe",
            base: DenseAttnLayerSpec {
                hidden_dim: self.hidden_dim,
                ffn_dim: self.ffn_dim,
                n_heads_q: self.n_heads_q,
                n_heads_kv: self.n_heads_kv,
                head_dim: self.head_dim,
                rms_eps: self.rms_eps,
                rope_theta: self.rope_theta,
                use_qkv_bias: false,
                use_qk_norm: true,
            },
            num_layers: self.num_layers,
            full_attention_interval: None,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            num_shared_experts: self.num_shared_experts,
            expert_ffn_dim: self.expert_ffn_dim,
            expert_gating_sigmoid: self.expert_gating_sigmoid,
            expert_weights_norm: self.expert_weights_norm,
            expert_weights_scale: self.expert_weights_scale,
        }
    }
}

impl ArchRecipe for CloverMoeRecipe {
    fn architecture_id(&self) -> &'static str {
        "clover_moe"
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
        ensure_metadata_arch("clover_moe", metadata)?;
        self.exec_spec().validate()?;
        validate_model_quants(metadata, weights, |q| self.supports_quant(q))
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_m13_moe_prefill(&self.exec_spec(), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_m13_moe_decode(&self.exec_spec(), ctx, weights)
    }
}
