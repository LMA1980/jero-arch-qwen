//! Sparse Mixture-of-Experts `Qwen3MoE` (`qwen3moe`) recipe and fail-closed top-`k` router/expert
//! dispatch shared with `DeepSeek2` and `Qwen3.5 MoE`.

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType, TensorView,
};

use crate::cache::{QwenCacheSpec, QwenModelCache, get_or_build_model_cache};
use crate::common::{
    PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch, QwenDecodeScratch, bounds_err,
    embed_prefill_chunk, embed_token_into, ensure_quant_supported, is_supported_quant, matvec_any,
    matvec_prequant_any, project_lm_head, read_required_1d_f32, resolve_tensor,
    run_batched_dense_attention_layer, run_dense_attention_sublayer_cached,
    run_dense_swiglu_ffn_cached, select_top_k_experts, validate_model_quant_and_adr023,
    validate_model_weights_adr023, validate_prefill_bounds,
};
use crate::kernels_compat::{PreQuantBuffers, prepare_prequant_for_views, rmsnorm, swiglu};
use crate::qwen2::Qwen3Recipe;

/// Sparse fine-grained Mixture-of-Experts recipe for `qwen3moe` (e.g. `Qwen3-30B-A3B`).
#[derive(Debug, Clone)]
pub struct Qwen3MoeRecipe {
    /// Base `Qwen3` dense attention configuration (`QK-norm`, no QKV bias).
    pub base: Qwen3Recipe,
    /// Total number of routed experts (`128` for `Qwen3-30B-A3B`).
    pub num_experts: usize,
    /// Number of active experts routed per token (`8` for `Qwen3-30B-A3B`).
    pub num_experts_per_tok: usize,
    /// Per-expert `SwiGLU` intermediate dimension (`768` for `Qwen3-30B-A3B`).
    pub expert_ffn_dim: usize,
}

impl Default for Qwen3MoeRecipe {
    fn default() -> Self {
        Self::new_30b_a3b()
    }
}

impl Qwen3MoeRecipe {
    /// Creates a baseline `qwen3moe` recipe matching `Qwen3-30B-A3B`.
    #[must_use]
    pub const fn new() -> Self {
        Self::new_30b_a3b()
    }

    /// Creates the canonical `Qwen3-30B-A3B` profile (`128` experts, top-`8` active).
    #[must_use]
    pub const fn new_30b_a3b() -> Self {
        Self {
            base: Qwen3Recipe {
                num_layers: 48,
                hidden_dim: 2048,
                ffn_dim: 6144,
                n_heads_q: 32,
                n_heads_kv: 4,
                head_dim: 128,
                vocab_size: 151_936,
                rms_eps: 1e-6,
                rope_theta: 1_000_000.0,
            },
            num_experts: 128,
            num_experts_per_tok: 8,
            expert_ffn_dim: 768,
        }
    }
}

impl ArchRecipe for Qwen3MoeRecipe {
    fn architecture_id(&self) -> &'static str {
        "qwen3moe"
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
        validate_model_quant_and_adr023("qwen3moe", |q| self.supports_quant(q), metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_qwen3_moe_prefill(self, ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        execute_qwen3_moe_decode(self, ctx, weights)
    }
}

pub(crate) struct MoeScratch {
    router_logits: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    expert_out: Vec<f32>,
    prequant: PreQuantBuffers,
}

impl MoeScratch {
    pub(crate) fn new(hidden_dim: usize, expert_ffn_dim: usize, num_experts: usize) -> Self {
        Self {
            router_logits: vec![0.0_f32; num_experts],
            gate: vec![0.0_f32; expert_ffn_dim],
            up: vec![0.0_f32; expert_ffn_dim],
            act: vec![0.0_f32; expert_ffn_dim],
            expert_out: vec![0.0_f32; hidden_dim],
            prequant: PreQuantBuffers::with_capacity(hidden_dim),
        }
    }
}

fn validate_qwen3_moe_spec(recipe: &Qwen3MoeRecipe) -> Result<(), K3Error> {
    let attn = recipe.base.attn_spec();
    if recipe.base.num_layers == 0
        || attn.hidden_dim == 0
        || attn.n_heads_q == 0
        || attn.n_heads_kv == 0
        || !attn.rms_eps.is_finite()
        || attn.rms_eps <= 0.0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen3moe".to_owned(),
            reason: format!(
                "invalid qwen3moe dimensions: num_layers={}, hidden_dim={}, n_heads_q={}, n_heads_kv={}",
                recipe.base.num_layers, attn.hidden_dim, attn.n_heads_q, attn.n_heads_kv
            ),
        });
    }
    Ok(())
}

struct MoeTokenRun<'a, 'b> {
    recipe: &'a Qwen3MoeRecipe,
    pos: usize,
    seq_len: usize,
    cache: &'a QwenModelCache,
    scratch: &'a mut QwenDecodeScratch,
    moe_scratch: &'a mut MoeScratch,
    kv_cache: &'a mut [f32],
    logits_out: Option<&'a mut [f32]>,
    weights: &'b dyn ModelWeights,
}

fn execute_qwen3_moe_token(run: MoeTokenRun<'_, '_>) -> Result<(), K3Error> {
    let MoeTokenRun {
        recipe,
        pos,
        seq_len,
        cache,
        scratch,
        moe_scratch,
        kv_cache,
        logits_out,
        weights,
    } = run;
    let num_layers = recipe.base.num_layers;
    let attn = recipe.base.attn_spec();
    let layer_stride = kv_cache.len() / num_layers;

    for layer in 0..num_layers {
        let layer_kv = if layer_stride > 0 {
            &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride]
        } else {
            &mut []
        };
        let layer_cache = &cache.layers[layer];
        run_dense_attention_sublayer_cached(
            "qwen3moe",
            attn,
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
        rmsnorm(
            &mut scratch.norm_hidden,
            &scratch.hidden,
            &layer_cache.ffn_norm,
            attn.rms_eps,
        )?;
        dispatch_qwen3_moe_ffn_cached(
            &mut scratch.ffn_out,
            &scratch.norm_hidden,
            layer,
            recipe.num_experts,
            recipe.num_experts_per_tok,
            recipe.expert_ffn_dim,
            false,
            layer_cache.exp_probs_bias.as_deref(),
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
            attn.rms_eps,
        )?;
        project_lm_head(weights, &scratch.norm_hidden, logits)?;
    }
    Ok(())
}

struct MoeBatchedCtx<'a, 'b> {
    recipe: &'a Qwen3MoeRecipe,
    start_pos: usize,
    seq_end: usize,
    total_new: usize,
    cache: &'a QwenModelCache,
    moe_scratch: &'a mut MoeScratch,
    kv_cache: &'a mut [f32],
    weights: &'b dyn ModelWeights,
}

fn run_qwen3_moe_batched_prefill(
    ctx: MoeBatchedCtx<'_, '_>,
    input: PrefillInput<'_>,
    mut final_logits: Option<&mut [f32]>,
) -> Result<(), K3Error> {
    let MoeBatchedCtx {
        recipe,
        start_pos,
        seq_end,
        total_new,
        cache,
        moe_scratch,
        kv_cache,
        weights,
    } = ctx;
    let attn = recipe.base.attn_spec();
    let hidden_dim = recipe.base.hidden_dim;
    let num_layers = recipe.base.num_layers;
    let mut bs = QwenBatchScratch::new(attn, total_new.min(PREFILL_CHUNK_TOKENS));
    let mut offset = 0usize;
    while offset < total_new {
        let chunk_len = (total_new - offset).min(PREFILL_CHUNK_TOKENS);
        embed_prefill_chunk(
            &mut bs.hidden[..chunk_len * hidden_dim],
            PrefillInput {
                soft_embeds: input.soft_embeds,
                num_soft: input.num_soft,
                prompt: input.prompt,
            },
            offset,
            chunk_len,
            hidden_dim,
            weights,
        )?;
        let layer_stride = kv_cache.len() / num_layers;
        for layer in 0..num_layers {
            let layer_kv = if layer_stride > 0 {
                &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride]
            } else {
                &mut []
            };
            let layer_cache = &cache.layers[layer];
            run_batched_dense_attention_layer(
                "qwen3moe",
                attn,
                layer,
                chunk_len,
                start_pos + offset,
                seq_end,
                layer_cache,
                &mut bs,
                layer_kv,
                weights,
            )?;
            for t in 0..chunk_len {
                let h_tok = &mut bs.hidden[t * hidden_dim..(t + 1) * hidden_dim];
                let norm_tok = &mut bs.norm[t * hidden_dim..(t + 1) * hidden_dim];
                let out_tok = &mut bs.proj[t * hidden_dim..(t + 1) * hidden_dim];
                rmsnorm(norm_tok, h_tok, &layer_cache.ffn_norm, attn.rms_eps)?;
                dispatch_qwen3_moe_ffn_cached(
                    out_tok,
                    norm_tok,
                    layer,
                    recipe.num_experts,
                    recipe.num_experts_per_tok,
                    recipe.expert_ffn_dim,
                    false,
                    layer_cache.exp_probs_bias.as_deref(),
                    moe_scratch,
                    weights,
                )?;
                for (h, &r) in h_tok.iter_mut().zip(out_tok.iter()) {
                    *h += r;
                }
            }
        }
        if offset + chunk_len == total_new
            && let Some(logits) = final_logits.as_deref_mut()
        {
            let last_hidden = &bs.hidden[(chunk_len - 1) * hidden_dim..chunk_len * hidden_dim];
            let normed_last = &mut bs.norm[..hidden_dim];
            rmsnorm(normed_last, last_hidden, &cache.output_norm, attn.rms_eps)?;
            project_lm_head(weights, normed_last, logits)?;
        }
        offset += chunk_len;
    }
    Ok(())
}

fn execute_qwen3_moe_prefill(
    recipe: &Qwen3MoeRecipe,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    validate_model_weights_adr023("qwen3moe", weights)?;
    validate_qwen3_moe_spec(recipe)?;

    let attn = recipe.base.attn_spec();
    let hidden_dim = recipe.base.hidden_dim;
    let num_layers = recipe.base.num_layers;
    let prompt = ctx
        .jump_forward_tokens()
        .unwrap_or_else(|| ctx.prompt_tokens())
        .to_vec();
    let bounds = validate_prefill_bounds(ctx, "qwen3moe", hidden_dim)?;
    let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
    let start_pos = bounds.start_pos;
    let seq_end = bounds.seq_end;
    let total_new = num_soft + prompt.len();

    let cache = get_or_build_model_cache(
        QwenCacheSpec {
            arch: "qwen3moe",
            num_layers,
            hidden_dim,
            n_heads_q: attn.n_heads_q,
            n_heads_kv: attn.n_heads_kv,
            head_dim: attn.head_dim,
            use_qkv_bias: attn.use_qkv_bias,
            use_qk_norm: attn.use_qk_norm,
            qwen35_full_interval: None,
            num_experts: Some(recipe.num_experts),
            mla: None,
        },
        weights,
    )?;

    let compute_logits = ctx.compute_logits();
    let mut final_logits = if compute_logits {
        vec![0.0_f32; ctx.logits().len()]
    } else {
        Vec::new()
    };

    let mut moe_scratch = MoeScratch::new(hidden_dim, recipe.expert_ffn_dim, recipe.num_experts);
    let input = PrefillInput {
        soft_embeds: soft_owned.as_deref(),
        num_soft,
        prompt: &prompt,
    };
    if total_new == 1 {
        let mut scratch = QwenDecodeScratch::new(attn);
        embed_prefill_chunk(&mut scratch.hidden, input, 0, 1, hidden_dim, weights)?;
        execute_qwen3_moe_token(MoeTokenRun {
            recipe,
            pos: start_pos,
            seq_len: seq_end,
            cache: &cache,
            scratch: &mut scratch,
            moe_scratch: &mut moe_scratch,
            kv_cache: ctx.kv_cache_mut(),
            logits_out: compute_logits.then_some(&mut final_logits[..]),
            weights,
        })?;
    } else {
        run_qwen3_moe_batched_prefill(
            MoeBatchedCtx {
                recipe,
                start_pos,
                seq_end,
                total_new,
                cache: &cache,
                moe_scratch: &mut moe_scratch,
                kv_cache: ctx.kv_cache_mut(),
                weights,
            },
            input,
            compute_logits.then_some(&mut final_logits[..]),
        )?;
    }

    if compute_logits {
        ctx.logits_mut().copy_from_slice(&final_logits);
    }
    ctx.advance_position(total_new)?;
    Ok(())
}

fn execute_qwen3_moe_decode(
    recipe: &Qwen3MoeRecipe,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    validate_model_weights_adr023("qwen3moe", weights)?;
    validate_qwen3_moe_spec(recipe)?;

    let tok = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "qwen3moe".to_owned(),
            reason: "decode_step called without a staged decode token".to_owned(),
        })?;
    let pos = ctx.position();
    let attn = recipe.base.attn_spec();
    let hidden_dim = recipe.base.hidden_dim;
    let cache = get_or_build_model_cache(
        QwenCacheSpec {
            arch: "qwen3moe",
            num_layers: recipe.base.num_layers,
            hidden_dim,
            n_heads_q: attn.n_heads_q,
            n_heads_kv: attn.n_heads_kv,
            head_dim: attn.head_dim,
            use_qkv_bias: attn.use_qkv_bias,
            use_qk_norm: attn.use_qk_norm,
            qwen35_full_interval: None,
            num_experts: Some(recipe.num_experts),
            mla: None,
        },
        weights,
    )?;

    let mut scratch = QwenDecodeScratch::new(attn);
    let mut moe_scratch = MoeScratch::new(hidden_dim, recipe.expert_ffn_dim, recipe.num_experts);
    embed_token_into(tok, &mut scratch.hidden, weights)?;
    let mut step_logits = vec![0.0_f32; ctx.logits().len()];
    execute_qwen3_moe_token(MoeTokenRun {
        recipe,
        pos,
        seq_len: pos + 1,
        cache: &cache,
        scratch: &mut scratch,
        moe_scratch: &mut moe_scratch,
        kv_cache: ctx.kv_cache_mut(),
        logits_out: Some(&mut step_logits[..]),
        weights,
    })?;
    ctx.logits_mut().copy_from_slice(&step_logits);
    ctx.advance_position(1)?;
    Ok(())
}

fn resolve_required_expert<'a>(
    weights: &'a dyn ModelWeights,
    stacked_name: &str,
    indexed_name: &str,
    hf_indexed_name: &str,
    expert_idx: usize,
    num_experts: usize,
) -> Result<TensorView<'a>, K3Error> {
    if weights.contains_tensor(stacked_name) {
        let stacked = weights.tensor(stacked_name)?;
        if stacked.shape().len() != 3 {
            return Err(bounds_err(
                stacked.name(),
                stacked.offset(),
                stacked.byte_len(),
                stacked.as_bytes().len(),
                format!(
                    "stacked expert tensor '{}' must be 3D, got {:?}",
                    stacked.name(),
                    stacked.shape()
                ),
            ));
        }
        return stacked.slice_expert(expert_idx, num_experts);
    }
    resolve_tensor(weights, indexed_name, &[hf_indexed_name])
}

fn run_single_swiglu_expert_into(
    expert_gate: &TensorView<'_>,
    expert_up: &TensorView<'_>,
    expert_down: &TensorView<'_>,
    norm_ffn_in: &[f32],
    expert_ffn_dim: usize,
    scratch: &mut MoeScratch,
    prequant_flags: (bool, bool),
) -> Result<(), K3Error> {
    let (has_q8k, has_q8_0) = prequant_flags;
    ensure_quant_supported("qwen3moe", expert_gate)?;
    ensure_quant_supported("qwen3moe", expert_up)?;
    ensure_quant_supported("qwen3moe", expert_down)?;

    let hidden_dim = norm_ffn_in.len();
    let expected_elems = hidden_dim.checked_mul(expert_ffn_dim).ok_or_else(|| {
        bounds_err(
            expert_gate.name(),
            0,
            usize::MAX,
            expert_gate.as_bytes().len(),
            "expert SwiGLU dimension product overflowed usize",
        )
    })?;
    for view in [expert_gate, expert_up, expert_down] {
        if view.num_elements() != expected_elems {
            return Err(bounds_err(
                view.name(),
                view.offset(),
                view.byte_len(),
                view.as_bytes().len(),
                format!(
                    "expert tensor '{}' elements {} != hidden_dim({hidden_dim}) * expert_ffn_dim({expert_ffn_dim})",
                    view.name(),
                    view.num_elements()
                ),
            ));
        }
    }

    if scratch.gate.len() != expert_ffn_dim {
        scratch.gate.resize(expert_ffn_dim, 0.0_f32);
        scratch.up.resize(expert_ffn_dim, 0.0_f32);
        scratch.act.resize(expert_ffn_dim, 0.0_f32);
    }
    if scratch.expert_out.len() != hidden_dim {
        scratch.expert_out.resize(hidden_dim, 0.0_f32);
    }
    let (use_q8k, use_q8_0) = if !has_q8k && !has_q8_0 {
        prepare_prequant_for_views(
            norm_ffn_in,
            &[expert_gate, expert_up],
            &mut scratch.prequant,
        )?
    } else {
        (has_q8k, has_q8_0)
    };
    matvec_prequant_any(
        &mut scratch.gate,
        expert_gate,
        norm_ffn_in,
        &scratch.prequant,
        use_q8k,
        use_q8_0,
    )?;
    matvec_prequant_any(
        &mut scratch.up,
        expert_up,
        norm_ffn_in,
        &scratch.prequant,
        use_q8k,
        use_q8_0,
    )?;
    swiglu(&mut scratch.act, &scratch.gate, &scratch.up)?;
    matvec_any(&mut scratch.expert_out, expert_down, &scratch.act)
}

fn select_experts_with_optional_bias(
    router_logits: &[f32],
    router_bias: Option<&[f32]>,
    top_k: usize,
) -> Vec<(usize, f32)> {
    let Some(bias) = router_bias else {
        return select_top_k_experts(router_logits, top_k, true);
    };
    let n = router_logits.len();
    if n == 0 || top_k == 0 {
        return Vec::new();
    }
    let biased: Vec<f32> = router_logits
        .iter()
        .enumerate()
        .map(|(idx, &l)| l + bias.get(idx).copied().unwrap_or(0.0))
        .collect();
    let chosen = select_top_k_experts(&biased, top_k, false);
    let max_logit = router_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = router_logits
        .iter()
        .map(|&l| {
            if l.is_finite() && max_logit.is_finite() {
                (l - max_logit).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum_probs: f32 = probs.iter().sum();
    let mut out: Vec<(usize, f32)> = chosen
        .into_iter()
        .map(|(idx, _)| {
            let p = if sum_probs > 0.0 && sum_probs.is_finite() {
                probs[idx] / sum_probs
            } else {
                0.0
            };
            (idx, p)
        })
        .collect();
    let sel_sum: f32 = out.iter().map(|&(_, w)| w).sum();
    if sel_sum > 0.0 && sel_sum.is_finite() {
        for (_, w) in &mut out {
            *w /= sel_sum;
        }
    } else {
        #[expect(clippy::cast_precision_loss, reason = "top_k fits cleanly in f32")]
        let uniform = 1.0_f32 / (out.len().max(1) as f32);
        for (_, w) in &mut out {
            *w = uniform;
        }
    }
    out
}

fn add_required_shared_expert_cached(
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    expert_ffn_dim: usize,
    scratch: &mut MoeScratch,
    prequant_flags: (bool, bool),
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let sg = resolve_tensor(
        weights,
        &format!("blk.{layer}.ffn_gate_shexp.weight"),
        &[&format!(
            "model.layers.{layer}.mlp.shared_expert.gate_proj.weight"
        )],
    )?;
    let su = resolve_tensor(
        weights,
        &format!("blk.{layer}.ffn_up_shexp.weight"),
        &[&format!(
            "model.layers.{layer}.mlp.shared_expert.up_proj.weight"
        )],
    )?;
    let sd = resolve_tensor(
        weights,
        &format!("blk.{layer}.ffn_down_shexp.weight"),
        &[&format!(
            "model.layers.{layer}.mlp.shared_expert.down_proj.weight"
        )],
    )?;
    run_single_swiglu_expert_into(
        &sg,
        &su,
        &sd,
        norm_ffn_in,
        expert_ffn_dim,
        scratch,
        prequant_flags,
    )?;
    for (dst, &src) in out.iter_mut().zip(scratch.expert_out.iter()) {
        *dst += src;
    }
    Ok(())
}

/// Evaluates a fine-grained sparse `MoE` layer (router gate + top-`k` `SwiGLU` experts) using
/// either 3D stacked tensors (`ffn_*_exps.weight`) or per-expert tensors (`ffn_*_exps.{e}.weight`),
/// plus optional required shared experts (`ffn_*_shexp.weight` when `use_shared_expert` is `true`).
///
/// Fails closed per ADR-045 if `num_experts == 0`, `top_k == 0`, `expert_ffn_dim == 0`,
/// `out.len() != norm_ffn_in.len()`, or any required router, shared-expert, or active expert
/// tensor is missing or dimension-mismatched.
///
/// Returns the selected `(expert_idx, normalized_weight)` pairs.
///
/// # Errors
///
/// Returns [`K3Error`] if router evaluation, expert tensor lookup/slicing, dimension checks,
/// or kernel math fails.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit layer MoE dispatch helper shared by Qwen3Moe, DeepSeek2, and Qwen35Moe"
)]
pub fn dispatch_qwen3_moe_ffn(
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    num_experts: usize,
    top_k: usize,
    expert_ffn_dim: usize,
    use_shared_expert: bool,
    weights: &dyn ModelWeights,
) -> Result<Vec<(usize, f32)>, K3Error> {
    let mut scratch = MoeScratch::new(norm_ffn_in.len(), expert_ffn_dim, num_experts);
    let bias_name = format!("blk.{layer}.exp_probs_b.bias");
    let bias_opt = if weights.contains_tensor(&bias_name) {
        Some(read_required_1d_f32(
            weights,
            &bias_name,
            &[],
            num_experts,
            "qwen3moe",
        )?)
    } else {
        None
    };
    dispatch_qwen3_moe_ffn_cached(
        out,
        norm_ffn_in,
        layer,
        num_experts,
        top_k,
        expert_ffn_dim,
        use_shared_expert,
        bias_opt.as_deref(),
        &mut scratch,
        weights,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "cached layer MoE dispatch reuses expert scratch, PreQuantBuffers, and router bias"
)]
pub(crate) fn dispatch_qwen3_moe_ffn_cached(
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    num_experts: usize,
    top_k: usize,
    expert_ffn_dim: usize,
    use_shared_expert: bool,
    exp_probs_bias: Option<&[f32]>,
    scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<Vec<(usize, f32)>, K3Error> {
    let hidden_dim = norm_ffn_in.len();
    if hidden_dim == 0 || out.len() != hidden_dim {
        return Err(bounds_err(
            "moe_ffn",
            0,
            size_of_val(out),
            size_of_val(norm_ffn_in),
            format!(
                "MoE hidden_dim ({hidden_dim}) must be non-zero and match out len ({})",
                out.len()
            ),
        ));
    }
    if num_experts == 0 || top_k == 0 || expert_ffn_dim == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen3moe".to_owned(),
            reason: format!(
                "invalid MoE configuration: num_experts={num_experts}, top_k={top_k}, expert_ffn_dim={expert_ffn_dim}"
            ),
        });
    }

    out.fill(0.0);

    let router_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.ffn_gate_inp.weight"),
        &[&format!("model.layers.{layer}.mlp.gate.weight")],
    )?;
    ensure_quant_supported("qwen3moe", &router_view)?;
    if scratch.router_logits.len() != num_experts {
        scratch.router_logits.resize(num_experts, 0.0_f32);
    }

    let (has_q8k, has_q8_0) =
        prepare_prequant_for_views(norm_ffn_in, &[&router_view], &mut scratch.prequant)?;

    if use_shared_expert {
        add_required_shared_expert_cached(
            out,
            norm_ffn_in,
            layer,
            expert_ffn_dim,
            scratch,
            (has_q8k, has_q8_0),
            weights,
        )?;
    }

    matvec_prequant_any(
        &mut scratch.router_logits,
        &router_view,
        norm_ffn_in,
        &scratch.prequant,
        has_q8k,
        has_q8_0,
    )?;

    let selected = select_experts_with_optional_bias(&scratch.router_logits, exp_probs_bias, top_k);

    let g_stack = format!("blk.{layer}.ffn_gate_exps.weight");
    let u_stack = format!("blk.{layer}.ffn_up_exps.weight");
    let d_stack = format!("blk.{layer}.ffn_down_exps.weight");

    for &(expert_idx, gate_weight) in &selected {
        let g_view = resolve_required_expert(
            weights,
            &g_stack,
            &format!("blk.{layer}.ffn_gate_exps.{expert_idx}.weight"),
            &format!("model.layers.{layer}.mlp.experts.{expert_idx}.gate_proj.weight"),
            expert_idx,
            num_experts,
        )?;
        let u_view = resolve_required_expert(
            weights,
            &u_stack,
            &format!("blk.{layer}.ffn_up_exps.{expert_idx}.weight"),
            &format!("model.layers.{layer}.mlp.experts.{expert_idx}.up_proj.weight"),
            expert_idx,
            num_experts,
        )?;
        let d_view = resolve_required_expert(
            weights,
            &d_stack,
            &format!("blk.{layer}.ffn_down_exps.{expert_idx}.weight"),
            &format!("model.layers.{layer}.mlp.experts.{expert_idx}.down_proj.weight"),
            expert_idx,
            num_experts,
        )?;
        run_single_swiglu_expert_into(
            &g_view,
            &u_view,
            &d_view,
            norm_ffn_in,
            expert_ffn_dim,
            scratch,
            (has_q8k, has_q8_0),
        )?;
        for (dst, &src) in out.iter_mut().zip(scratch.expert_out.iter()) {
            *dst += gate_weight * src;
        }
    }

    Ok(selected)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeLayerConfig {
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_ffn_dim: usize,
    pub(crate) use_shared: bool,
}

pub(crate) fn run_layer_moe_or_dense_ffn_cached(
    layer: usize,
    dense_ffn_dim: usize,
    moe: Option<MoeLayerConfig>,
    exp_probs_bias: Option<&[f32]>,
    scratch: &mut QwenDecodeScratch,
    moe_scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = scratch.hidden.len();
    let Some(moe_cfg) = moe else {
        return run_dense_swiglu_ffn_cached(layer, hidden_dim, dense_ffn_dim, scratch, weights);
    };
    let has_router = weights.contains_tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
        || weights.contains_tensor(&format!("model.layers.{layer}.mlp.gate.weight"));
    let has_dense = weights.contains_tensor(&format!("blk.{layer}.ffn_gate.weight"))
        || weights.contains_tensor(&format!("model.layers.{layer}.mlp.gate_proj.weight"));
    if has_router || !has_dense {
        dispatch_qwen3_moe_ffn_cached(
            &mut scratch.ffn_out,
            &scratch.norm_hidden,
            layer,
            moe_cfg.num_experts,
            moe_cfg.top_k,
            moe_cfg.expert_ffn_dim,
            moe_cfg.use_shared,
            exp_probs_bias,
            moe_scratch,
            weights,
        )?;
        Ok(())
    } else {
        run_dense_swiglu_ffn_cached(layer, hidden_dim, dense_ffn_dim, scratch, weights)
    }
}
