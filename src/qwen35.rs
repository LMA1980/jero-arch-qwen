//! `Qwen3.5` (`qwen35`) and `Qwen3.5 MoE` (`qwen35moe`) hybrid 3:1 `Gated-DeltaNet` linear
//! attention + full `QK-norm` `GQA` recipes.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};

use crate::cache::{QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache};
use crate::common::{
    DenseAttnLayerSpec, PrefillInput, QwenDecodeScratch, bounds_err, embed_prefill_chunk,
    embed_token_into, ensure_quant_supported, even_head_dim, is_supported_quant,
    matvec_prequant_any, project_lm_head, project_required, resolve_tensor,
    run_dense_attention_sublayer_cached, validate_prefill_bounds,
};
use crate::kernels_compat::{
    PreQuantBuffers, gated_deltanet_step, prepare_prequant_for_views, rmsnorm,
};
use crate::qwen3_moe::{MoeLayerConfig, MoeScratch, run_layer_moe_or_dense_ffn_cached};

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

struct DeltaNetStepInputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    decay_gate: Vec<f32>,
    beta: Vec<f32>,
    eff_heads: usize,
    eff_head_dim: usize,
    state_len: usize,
}

fn project_deltanet_inputs(
    spec: DenseAttnLayerSpec,
    layer: usize,
    norm_hidden: &[f32],
    max_state_elems: usize,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<DeltaNetStepInputs, K3Error> {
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
        ensure_quant_supported("qwen35", v)?;
    }

    let (has_q8k, has_q8_0) = prepare_prequant_for_views(
        norm_hidden,
        &[&q_view, &k_view, &v_view, &decay_view, &beta_view],
        prequant,
    )?;

    let mut q = vec![0.0_f32; q_dim];
    let mut k_raw = vec![0.0_f32; kv_dim];
    let mut v_raw = vec![0.0_f32; kv_dim];
    let mut raw_decay = vec![0.0_f32; eff_heads];
    let mut raw_beta = vec![0.0_f32; eff_heads];
    for (out, view) in [
        (&mut q[..], &q_view),
        (&mut k_raw[..], &k_view),
        (&mut v_raw[..], &v_view),
        (&mut raw_decay[..], &decay_view),
        (&mut raw_beta[..], &beta_view),
    ] {
        matvec_prequant_any(out, view, norm_hidden, prequant, has_q8k, has_q8_0)?;
    }
    let k = repeat_kv_for_q_heads(&k_raw, spec.n_heads_q, spec.n_heads_kv, head_d_even);
    let v = repeat_kv_for_q_heads(&v_raw, spec.n_heads_q, spec.n_heads_kv, head_d_even);

    Ok(DeltaNetStepInputs {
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

fn run_gated_deltanet_sublayer(
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    layer_cache: &QwenLayerCache,
    scratch: &mut QwenDecodeScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    rmsnorm(
        &mut scratch.norm_hidden,
        &scratch.hidden,
        &layer_cache.attn_norm,
        spec.rms_eps,
    )?;

    let inputs = project_deltanet_inputs(
        spec,
        layer,
        &scratch.norm_hidden,
        layer_kv.len(),
        &mut scratch.prequant,
        weights,
    )?;
    let mut out = vec![0.0_f32; inputs.q.len()];
    let state = &mut layer_kv[..inputs.state_len];
    if pos == 0 {
        state.fill(0.0);
    }
    gated_deltanet_step(
        state,
        &mut out,
        &inputs.q,
        &inputs.k,
        &inputs.v,
        &inputs.decay_gate,
        &inputs.beta,
        inputs.eff_heads,
        inputs.eff_head_dim,
    )?;

    let proj_attn = project_required(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
        &out,
        hidden_dim,
        "qwen35",
    )?;
    for (h, &r) in scratch.hidden.iter_mut().zip(proj_attn.iter()) {
        *h += r;
    }
    Ok(())
}

fn validate_qwen35_spec(arch: &str, base: &Qwen35Recipe) -> Result<DenseAttnLayerSpec, K3Error> {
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

#[expect(
    clippy::too_many_arguments,
    reason = "shared Gated-DeltaNet + full-attention Qwen3.5 step with cached norms and scratch"
)]
fn execute_qwen35_token_cached(
    arch: &str,
    base: &Qwen35Recipe,
    spec: DenseAttnLayerSpec,
    moe: Option<MoeLayerConfig>,
    pos: usize,
    seq_len: usize,
    cache: &QwenModelCache,
    scratch: &mut QwenDecodeScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    logits_out: Option<&mut [f32]>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let layers = base.num_layers;
    let eps = base.rms_eps;
    let layer_stride = kv_cache.len() / layers;

    for layer in 0..layers {
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        let layer_cache = &cache.layers[layer];
        let force_deltanet = weights.contains_tensor(&format!("blk.{layer}.ssm_a.weight"))
            || weights.contains_tensor(&format!("blk.{layer}.ssm_a"));
        let is_full = !force_deltanet && base.is_full_attention_layer(layer);
        if is_full {
            run_dense_attention_sublayer_cached(
                arch,
                spec,
                layer,
                pos,
                seq_len,
                layer_cache,
                scratch,
                layer_kv,
                weights,
                None,
                1.0,
            )?;
        } else {
            run_gated_deltanet_sublayer(spec, layer, pos, layer_cache, scratch, layer_kv, weights)?;
        }

        rmsnorm(
            &mut scratch.norm_hidden,
            &scratch.hidden,
            &layer_cache.ffn_norm,
            eps,
        )?;
        run_layer_moe_or_dense_ffn_cached(
            layer,
            base.ffn_dim,
            moe,
            layer_cache.exp_probs_bias.as_deref(),
            scratch,
            moe_scratch,
            weights,
        )?;
        for (h, &r) in scratch.hidden.iter_mut().zip(scratch.ffn_out.iter()) {
            *h += r;
        }
    }

    if let Some(logits) = logits_out
        && !logits.is_empty()
    {
        rmsnorm(
            &mut scratch.norm_hidden,
            &scratch.hidden,
            &cache.output_norm,
            eps,
        )?;
        project_lm_head(weights, &scratch.norm_hidden, logits)?;
    }
    Ok(())
}

fn execute_qwen35_prefill(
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
    let seq_end = bounds.seq_end;
    let total_new = num_soft + prompt.len();

    let cache = get_or_build_model_cache(
        qwen35_cache_spec(arch, base, moe.map(|m| m.num_experts)),
        weights,
    )?;
    let mut scratch = QwenDecodeScratch::new(spec);
    let mut moe_scratch = moe.map_or_else(
        || MoeScratch::new(hidden_dim, 0, 0),
        |m| MoeScratch::new(hidden_dim, m.expert_ffn_dim, m.num_experts),
    );

    let compute_logits = ctx.compute_logits();
    let mut final_logits = if compute_logits {
        vec![0.0_f32; ctx.logits().len()]
    } else {
        Vec::new()
    };

    for step_idx in 0..total_new {
        embed_prefill_chunk(
            &mut scratch.hidden,
            PrefillInput {
                soft_embeds: soft_owned.as_deref(),
                num_soft,
                prompt: &prompt,
            },
            step_idx,
            1,
            hidden_dim,
            weights,
        )?;
        let is_last = step_idx + 1 == total_new;
        execute_qwen35_token_cached(
            arch,
            base,
            spec,
            moe,
            start_pos + step_idx,
            seq_end,
            &cache,
            &mut scratch,
            &mut moe_scratch,
            ctx.kv_cache_mut(),
            (is_last && compute_logits).then_some(&mut final_logits[..]),
            weights,
        )?;
    }

    if compute_logits {
        ctx.logits_mut().copy_from_slice(&final_logits);
    }
    ctx.advance_position(total_new)?;
    Ok(())
}

fn execute_qwen35_decode(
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
    let cache = get_or_build_model_cache(
        qwen35_cache_spec(arch, base, moe.map(|m| m.num_experts)),
        weights,
    )?;
    let mut scratch = QwenDecodeScratch::new(spec);
    let mut moe_scratch = moe.map_or_else(
        || MoeScratch::new(base.hidden_dim, 0, 0),
        |m| MoeScratch::new(base.hidden_dim, m.expert_ffn_dim, m.num_experts),
    );
    embed_token_into(tok, &mut scratch.hidden, weights)?;
    let mut step_logits = vec![0.0_f32; ctx.logits().len()];
    execute_qwen35_token_cached(
        arch,
        base,
        spec,
        moe,
        pos,
        pos + 1,
        &cache,
        &mut scratch,
        &mut moe_scratch,
        ctx.kv_cache_mut(),
        Some(&mut step_logits[..]),
        weights,
    )?;
    ctx.logits_mut().copy_from_slice(&step_logits);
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
