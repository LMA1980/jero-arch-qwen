//! Sparse Mixture-of-Experts `Qwen3MoE` (`qwen3moe`) recipe and fail-closed top-`k` router/expert
//! dispatch shared with `DeepSeek2` and `Qwen3.5 MoE`.

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType, TensorView,
};

use crate::cache::{
    CachedMoeLayer, QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache,
};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch, QwenDecodeScratch,
    bounds_err, embed_prefill_chunk, embed_token_into, ensure_quant_supported, is_supported_quant,
    matmul_prequant_any, matvec_prequant_any, project_lm_head_prequant, read_required_1d_f32,
    resolve_tensor, run_batched_dense_attention_layer, run_batched_dense_swiglu_layer,
    run_dense_attention_sublayer_cached, select_top_k_experts, sigmoid_f32, situ_activation,
    validate_model_quant_and_adr023, validate_model_weights_adr023, validate_prefill_bounds,
    with_qwen_decode_scratch,
};
use crate::kernels_compat::{PreQuantBuffers, rmsnorm, swiglu};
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
    fused_gate_up: Vec<f32>,
    prequant: PreQuantBuffers,
    act_prequant: PreQuantBuffers,
}

impl MoeScratch {
    pub(crate) fn new(hidden_dim: usize, expert_ffn_dim: usize, num_experts: usize) -> Self {
        Self {
            router_logits: vec![0.0_f32; num_experts],
            gate: vec![0.0_f32; expert_ffn_dim],
            up: vec![0.0_f32; expert_ffn_dim],
            act: vec![0.0_f32; expert_ffn_dim],
            expert_out: vec![0.0_f32; hidden_dim],
            fused_gate_up: Vec::new(),
            prequant: PreQuantBuffers::with_capacity(hidden_dim),
            act_prequant: PreQuantBuffers::with_capacity(expert_ffn_dim),
        }
    }

    pub(crate) fn ensure_dims(
        &mut self,
        hidden_dim: usize,
        expert_ffn_dim: usize,
        num_experts: usize,
    ) {
        self.router_logits.resize(num_experts, 0.0_f32);
        self.gate.resize(expert_ffn_dim, 0.0_f32);
        self.up.resize(expert_ffn_dim, 0.0_f32);
        self.act.resize(expert_ffn_dim, 0.0_f32);
        self.expert_out.resize(hidden_dim, 0.0_f32);
    }
}

std::thread_local! {
    static MOE_SCRATCH: std::cell::RefCell<Option<MoeScratch>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_moe_scratch<T>(
    hidden_dim: usize,
    expert_ffn_dim: usize,
    num_experts: usize,
    f: impl FnOnce(&mut MoeScratch) -> Result<T, K3Error>,
) -> Result<T, K3Error> {
    let mut scratch = MOE_SCRATCH
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| MoeScratch::new(hidden_dim, expert_ffn_dim, num_experts));
    scratch.ensure_dims(hidden_dim, expert_ffn_dim, num_experts);
    let res = f(&mut scratch);
    MOE_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(scratch);
        }
    });
    res
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeGatingFunc {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MoeActivation {
    SwiGlu,
    Situ { beta: f32, linear_beta: f32 },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeOptions<'a> {
    pub(crate) gating: MoeGatingFunc,
    pub(crate) shexp_gate: Option<&'a [f32]>,
    pub(crate) exp_probs_bias: Option<&'a [f32]>,
    pub(crate) expert_weights_scale: f32,
    pub(crate) expert_weights_norm: bool,
    pub(crate) activation: MoeActivation,
    pub(crate) moe_cache: Option<&'a CachedMoeLayer>,
}

impl Default for MoeOptions<'static> {
    fn default() -> Self {
        Self {
            gating: MoeGatingFunc::Softmax,
            shexp_gate: None,
            exp_probs_bias: None,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            activation: MoeActivation::SwiGlu,
            moe_cache: None,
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
        dispatch_moe_ffn_with_options(
            &mut scratch.ffn_out,
            &scratch.norm_hidden,
            layer,
            recipe.num_experts,
            recipe.num_experts_per_tok,
            recipe.expert_ffn_dim,
            false,
            MoeOptions {
                exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
                moe_cache: layer_cache.moe.as_ref(),
                ..MoeOptions::default()
            },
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
        project_lm_head_prequant(weights, &scratch.norm_hidden, logits, &mut scratch.prequant)?;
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
            let moe_cfg = MoeLayerConfig {
                num_experts: recipe.num_experts,
                top_k: recipe.num_experts_per_tok,
                expert_ffn_dim: recipe.expert_ffn_dim,
                use_shared: false,
            };
            run_batched_moe_or_dense_ffn_cached(
                attn,
                layer,
                Some(moe_cfg),
                MoeOptions {
                    exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
                    shexp_gate: layer_cache.shexp_gate.as_deref(),
                    ..MoeOptions::default()
                },
                layer_cache,
                chunk_len,
                &mut bs,
                moe_scratch,
                weights,
            )?;
        }
        if offset + chunk_len == total_new
            && let Some(logits) = final_logits.as_deref_mut()
        {
            let last_hidden = &bs.hidden[(chunk_len - 1) * hidden_dim..chunk_len * hidden_dim];
            let normed_last = &mut bs.norm[..hidden_dim];
            rmsnorm(normed_last, last_hidden, &cache.output_norm, attn.rms_eps)?;
            project_lm_head_prequant(weights, normed_last, logits, &mut bs.prequant)?;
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
    let mut moe_scratch = MoeScratch::new(hidden_dim, recipe.expert_ffn_dim, recipe.num_experts);
    let input = PrefillInput {
        soft_embeds: soft_owned.as_deref(),
        num_soft,
        prompt: &prompt,
    };
    let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
    let final_logits = compute_logits.then_some(logits_buf);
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
            kv_cache,
            logits_out: final_logits,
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
                kv_cache,
                weights,
            },
            input,
            final_logits,
        )?;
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

    with_qwen_decode_scratch(attn, |scratch| {
        with_moe_scratch(
            hidden_dim,
            recipe.expert_ffn_dim,
            recipe.num_experts,
            |moe_scratch| {
                embed_token_into(tok, &mut scratch.hidden, weights)?;
                let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
                execute_qwen3_moe_token(MoeTokenRun {
                    recipe,
                    pos,
                    seq_len: pos + 1,
                    cache: &cache,
                    scratch,
                    moe_scratch,
                    kv_cache,
                    logits_out: Some(logits_buf),
                    weights,
                })
            },
        )
    })?;
    ctx.advance_position(1)?;
    Ok(())
}

fn slice_stacked_expert<'a>(
    weights: &'a dyn ModelWeights,
    stacked_name: &str,
    expert_idx: usize,
    num_experts: usize,
) -> Result<TensorView<'a>, K3Error> {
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
    stacked.slice_expert(expert_idx, num_experts)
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
        return slice_stacked_expert(weights, stacked_name, expert_idx, num_experts);
    }
    resolve_tensor(weights, indexed_name, &[hf_indexed_name])
}

fn resolve_moe_router<'a>(
    weights: &'a dyn ModelWeights,
    layer: usize,
    moe_cache: Option<&CachedMoeLayer>,
) -> Result<TensorView<'a>, K3Error> {
    if let Some(mc) = moe_cache {
        return resolve_tensor(weights, &mc.router_name, &[]);
    }
    resolve_tensor(
        weights,
        &format!("blk.{layer}.ffn_gate_inp.weight"),
        &[&format!("model.layers.{layer}.mlp.gate.weight")],
    )
}

fn resolve_moe_shared_experts<'a>(
    weights: &'a dyn ModelWeights,
    layer: usize,
    moe_cache: Option<&CachedMoeLayer>,
) -> Result<[TensorView<'a>; 3], K3Error> {
    if let Some(mc) = moe_cache {
        return Ok([
            resolve_tensor(weights, &mc.shexp_gate_name, &[])?,
            resolve_tensor(weights, &mc.shexp_up_name, &[])?,
            resolve_tensor(weights, &mc.shexp_down_name, &[])?,
        ]);
    }
    Ok([
        resolve_tensor(
            weights,
            &format!("blk.{layer}.ffn_gate_shexp.weight"),
            &[&format!(
                "model.layers.{layer}.mlp.shared_expert.gate_proj.weight"
            )],
        )?,
        resolve_tensor(
            weights,
            &format!("blk.{layer}.ffn_up_shexp.weight"),
            &[&format!(
                "model.layers.{layer}.mlp.shared_expert.up_proj.weight"
            )],
        )?,
        resolve_tensor(
            weights,
            &format!("blk.{layer}.ffn_down_shexp.weight"),
            &[&format!(
                "model.layers.{layer}.mlp.shared_expert.down_proj.weight"
            )],
        )?,
    ])
}

fn resolve_down_expert<'a>(
    weights: &'a dyn ModelWeights,
    layer: usize,
    expert_idx: usize,
    num_experts: usize,
    moe_cache: Option<&CachedMoeLayer>,
) -> Result<TensorView<'a>, K3Error> {
    if let Some(mc) = moe_cache {
        if mc.down_is_stacked {
            return slice_stacked_expert(weights, &mc.down_stack, expert_idx, num_experts);
        }
        if let Some(name) = mc.expert_down_names.get(expert_idx) {
            return resolve_tensor(weights, name, &[]);
        }
    }
    resolve_required_expert(
        weights,
        &format!("blk.{layer}.ffn_down_exps.weight"),
        &format!("blk.{layer}.ffn_down_exps.{expert_idx}.weight"),
        &format!("model.layers.{layer}.mlp.experts.{expert_idx}.down_proj.weight"),
        expert_idx,
        num_experts,
    )
}

fn resolve_gate_up_expert<'a>(
    weights: &'a dyn ModelWeights,
    layer: usize,
    expert_idx: usize,
    num_experts: usize,
    moe_cache: Option<&CachedMoeLayer>,
) -> Result<TensorView<'a>, K3Error> {
    if let Some(mc) = moe_cache {
        if mc.gu_is_stacked {
            return slice_stacked_expert(weights, &mc.fused_gu_stack, expert_idx, num_experts);
        }
        if let Some(name) = mc.expert_gate_up_names.get(expert_idx) {
            return resolve_tensor(weights, name, &[]);
        }
    }
    resolve_required_expert(
        weights,
        &format!("blk.{layer}.ffn_gate_up_exps.weight"),
        &format!("blk.{layer}.ffn_gate_up_exps.{expert_idx}.weight"),
        &format!("model.layers.{layer}.mlp.experts.{expert_idx}.gate_up_proj.weight"),
        expert_idx,
        num_experts,
    )
}

fn resolve_gate_and_up_experts<'a>(
    weights: &'a dyn ModelWeights,
    layer: usize,
    expert_idx: usize,
    num_experts: usize,
    moe_cache: Option<&CachedMoeLayer>,
) -> Result<(TensorView<'a>, TensorView<'a>), K3Error> {
    if let Some(mc) = moe_cache {
        if mc.gu_is_stacked {
            return Ok((
                slice_stacked_expert(weights, &mc.gate_stack, expert_idx, num_experts)?,
                slice_stacked_expert(weights, &mc.up_stack, expert_idx, num_experts)?,
            ));
        }
        if let (Some(g_name), Some(u_name)) = (
            mc.expert_gate_names.get(expert_idx),
            mc.expert_up_names.get(expert_idx),
        ) {
            return Ok((
                resolve_tensor(weights, g_name, &[])?,
                resolve_tensor(weights, u_name, &[])?,
            ));
        }
    }
    Ok((
        resolve_required_expert(
            weights,
            &format!("blk.{layer}.ffn_gate_exps.weight"),
            &format!("blk.{layer}.ffn_gate_exps.{expert_idx}.weight"),
            &format!("model.layers.{layer}.mlp.experts.{expert_idx}.gate_proj.weight"),
            expert_idx,
            num_experts,
        )?,
        resolve_required_expert(
            weights,
            &format!("blk.{layer}.ffn_up_exps.weight"),
            &format!("blk.{layer}.ffn_up_exps.{expert_idx}.weight"),
            &format!("model.layers.{layer}.mlp.experts.{expert_idx}.up_proj.weight"),
            expert_idx,
            num_experts,
        )?,
    ))
}

fn apply_moe_activation(
    activation: MoeActivation,
    act: &mut [f32],
    gate: &[f32],
    up: &[f32],
) -> Result<(), K3Error> {
    match activation {
        MoeActivation::SwiGlu => swiglu(act, gate, up),
        MoeActivation::Situ { beta, linear_beta } => {
            situ_activation(act, gate, up, beta, linear_beta)
        }
    }
}

fn validate_expert_tensor_elems(
    view: &TensorView<'_>,
    expected_elems: usize,
    hidden_dim: usize,
    expert_ffn_dim: usize,
) -> Result<(), K3Error> {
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
    Ok(())
}

fn run_single_swiglu_expert_into(
    expert_gate: &TensorView<'_>,
    expert_up: &TensorView<'_>,
    expert_down: &TensorView<'_>,
    norm_ffn_in: &[f32],
    expert_ffn_dim: usize,
    activation: MoeActivation,
    scratch: &mut MoeScratch,
) -> Result<(), K3Error> {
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
        validate_expert_tensor_elems(view, expected_elems, hidden_dim, expert_ffn_dim)?;
    }

    if scratch.gate.len() != expert_ffn_dim {
        scratch.gate.resize(expert_ffn_dim, 0.0_f32);
        scratch.up.resize(expert_ffn_dim, 0.0_f32);
        scratch.act.resize(expert_ffn_dim, 0.0_f32);
    }
    if scratch.expert_out.len() != hidden_dim {
        scratch.expert_out.resize(hidden_dim, 0.0_f32);
    }
    matvec_prequant_any(
        &mut scratch.gate,
        expert_gate,
        norm_ffn_in,
        &mut scratch.prequant,
    )?;
    matvec_prequant_any(
        &mut scratch.up,
        expert_up,
        norm_ffn_in,
        &mut scratch.prequant,
    )?;
    apply_moe_activation(activation, &mut scratch.act, &scratch.gate, &scratch.up)?;
    scratch.act_prequant.begin_batch(1, expert_ffn_dim);
    matvec_prequant_any(
        &mut scratch.expert_out,
        expert_down,
        &scratch.act,
        &mut scratch.act_prequant,
    )
}

fn run_single_fused_expert_into(
    expert_gate_up: &TensorView<'_>,
    expert_down: &TensorView<'_>,
    norm_ffn_in: &[f32],
    expert_ffn_dim: usize,
    activation: MoeActivation,
    scratch: &mut MoeScratch,
) -> Result<(), K3Error> {
    ensure_quant_supported("qwen3moe", expert_gate_up)?;
    ensure_quant_supported("qwen3moe", expert_down)?;

    let hidden_dim = norm_ffn_in.len();
    let expected_gu = hidden_dim.checked_mul(expert_ffn_dim * 2).ok_or_else(|| {
        bounds_err(
            expert_gate_up.name(),
            0,
            usize::MAX,
            expert_gate_up.as_bytes().len(),
            "fused gate_up dimension product overflowed usize",
        )
    })?;
    let expected_down = hidden_dim * expert_ffn_dim;
    validate_expert_tensor_elems(expert_gate_up, expected_gu, hidden_dim, expert_ffn_dim * 2)?;
    validate_expert_tensor_elems(expert_down, expected_down, hidden_dim, expert_ffn_dim)?;

    if scratch.fused_gate_up.len() != expert_ffn_dim * 2 {
        scratch.fused_gate_up.resize(expert_ffn_dim * 2, 0.0_f32);
    }
    if scratch.act.len() != expert_ffn_dim {
        scratch.act.resize(expert_ffn_dim, 0.0_f32);
    }
    if scratch.expert_out.len() != hidden_dim {
        scratch.expert_out.resize(hidden_dim, 0.0_f32);
    }
    matvec_prequant_any(
        &mut scratch.fused_gate_up,
        expert_gate_up,
        norm_ffn_in,
        &mut scratch.prequant,
    )?;
    let (gate_half, up_half) = scratch.fused_gate_up.split_at(expert_ffn_dim);
    apply_moe_activation(activation, &mut scratch.act, gate_half, up_half)?;
    scratch.act_prequant.begin_batch(1, expert_ffn_dim);
    matvec_prequant_any(
        &mut scratch.expert_out,
        expert_down,
        &scratch.act,
        &mut scratch.act_prequant,
    )
}

fn normalize_and_scale_selected(out: &mut [(usize, f32)], normalize: bool, scale: f32) {
    if normalize {
        let sum: f32 = out.iter().map(|&(_, w)| w).sum();
        if sum > 0.0 && sum.is_finite() {
            for (_, w) in &mut *out {
                *w /= sum;
            }
        } else {
            #[expect(clippy::cast_precision_loss, reason = "top_k fits cleanly in f32")]
            let uniform = 1.0_f32 / (out.len().max(1) as f32);
            for (_, w) in &mut *out {
                *w = uniform;
            }
        }
    }
    if (scale - 1.0).abs() > f32::EPSILON {
        for (_, w) in out {
            *w *= scale;
        }
    }
}

fn select_sigmoid_experts(
    router_logits: &[f32],
    top_k: usize,
    options: MoeOptions<'_>,
) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = router_logits.iter().map(|&l| sigmoid_f32(l)).collect();
    let chosen = if let Some(bias) = options.exp_probs_bias {
        let biased: Vec<f32> = scores
            .iter()
            .enumerate()
            .map(|(idx, &s)| s + bias.get(idx).copied().unwrap_or(0.0))
            .collect();
        select_top_k_experts(&biased, top_k, false)
    } else {
        select_top_k_experts(&scores, top_k, false)
    };
    let mut out: Vec<(usize, f32)> = chosen
        .into_iter()
        .map(|(idx, _)| (idx, scores[idx]))
        .collect();
    normalize_and_scale_selected(
        &mut out,
        options.expert_weights_norm,
        options.expert_weights_scale,
    );
    out
}

fn select_experts_with_options(
    router_logits: &[f32],
    top_k: usize,
    options: MoeOptions<'_>,
) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }
    if options.gating == MoeGatingFunc::Sigmoid {
        return select_sigmoid_experts(router_logits, top_k, options);
    }

    let mut out = if let Some(bias) = options.exp_probs_bias {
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
        chosen
            .into_iter()
            .map(|(idx, _)| {
                let p = if sum_probs > 0.0 && sum_probs.is_finite() {
                    probs[idx] / sum_probs
                } else {
                    0.0
                };
                (idx, p)
            })
            .collect()
    } else {
        select_top_k_experts(router_logits, top_k, options.expert_weights_norm)
    };
    if options.exp_probs_bias.is_some() {
        normalize_and_scale_selected(
            &mut out,
            options.expert_weights_norm,
            options.expert_weights_scale,
        );
    } else if (options.expert_weights_scale - 1.0).abs() > f32::EPSILON {
        for (_, w) in &mut out {
            *w *= options.expert_weights_scale;
        }
    }
    out
}

fn infer_shexp_ffn_dim(sg: &TensorView<'_>, hidden_dim: usize, fallback: usize) -> usize {
    if hidden_dim > 0 && sg.num_elements() >= hidden_dim && sg.num_elements() % hidden_dim == 0 {
        sg.num_elements() / hidden_dim
    } else {
        fallback
    }
}

fn shexp_gate_scale(gate_weight: Option<&[f32]>, norm_ffn_in: &[f32]) -> f32 {
    let Some(w) = gate_weight else {
        return 1.0;
    };
    let mut dot = 0.0_f32;
    for (&wi, &xi) in w.iter().zip(norm_ffn_in.iter()) {
        dot += wi * xi;
    }
    sigmoid_f32(dot)
}

fn add_required_shared_expert_cached(
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    expert_ffn_dim: usize,
    options: MoeOptions<'_>,
    scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let [sg, su, sd] = resolve_moe_shared_experts(weights, layer, options.moe_cache)?;
    let shexp_dim = infer_shexp_ffn_dim(&sg, norm_ffn_in.len(), expert_ffn_dim);
    run_single_swiglu_expert_into(
        &sg,
        &su,
        &sd,
        norm_ffn_in,
        shexp_dim,
        options.activation,
        scratch,
    )?;
    let scale = shexp_gate_scale(options.shexp_gate, norm_ffn_in);
    for (dst, &src) in out.iter_mut().zip(scratch.expert_out.iter()) {
        *dst += scale * src;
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
    dispatch_moe_ffn_with_options(
        out,
        norm_ffn_in,
        layer,
        num_experts,
        top_k,
        expert_ffn_dim,
        use_shared_expert,
        MoeOptions {
            exp_probs_bias,
            ..MoeOptions::default()
        },
        scratch,
        weights,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-token selected-expert accumulator reuses prequantized input and scratch buffers"
)]
fn accumulate_selected_experts(
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    num_experts: usize,
    expert_ffn_dim: usize,
    options: MoeOptions<'_>,
    selected: &[(usize, f32)],
    scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let use_fused_gu = options.moe_cache.map_or_else(
        || weights.contains_tensor(&format!("blk.{layer}.ffn_gate_up_exps.weight")),
        |mc| mc.use_fused_gu,
    );

    for &(expert_idx, gate_weight) in selected {
        let d_view =
            resolve_down_expert(weights, layer, expert_idx, num_experts, options.moe_cache)?;
        if use_fused_gu {
            let gu_view =
                resolve_gate_up_expert(weights, layer, expert_idx, num_experts, options.moe_cache)?;
            run_single_fused_expert_into(
                &gu_view,
                &d_view,
                norm_ffn_in,
                expert_ffn_dim,
                options.activation,
                scratch,
            )?;
        } else {
            let (g_view, u_view) = resolve_gate_and_up_experts(
                weights,
                layer,
                expert_idx,
                num_experts,
                options.moe_cache,
            )?;
            run_single_swiglu_expert_into(
                &g_view,
                &u_view,
                &d_view,
                norm_ffn_in,
                expert_ffn_dim,
                options.activation,
                scratch,
            )?;
        }
        for (dst, &src) in out.iter_mut().zip(scratch.expert_out.iter()) {
            *dst += gate_weight * src;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "configurable MoE dispatch helper shared across Qwen3MoE, Qwen35MoE, DeepSeek2, MiniCPM5, Flint, and Qwen4Exp"
)]
pub(crate) fn dispatch_moe_ffn_with_options(
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    num_experts: usize,
    top_k: usize,
    expert_ffn_dim: usize,
    use_shared_expert: bool,
    options: MoeOptions<'_>,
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

    let router_view = resolve_moe_router(weights, layer, options.moe_cache)?;
    ensure_quant_supported("qwen3moe", &router_view)?;
    if scratch.router_logits.len() != num_experts {
        scratch.router_logits.resize(num_experts, 0.0_f32);
    }

    scratch.prequant.begin_batch(1, hidden_dim);

    if use_shared_expert {
        add_required_shared_expert_cached(
            out,
            norm_ffn_in,
            layer,
            expert_ffn_dim,
            options,
            scratch,
            weights,
        )?;
    }

    matvec_prequant_any(
        &mut scratch.router_logits,
        &router_view,
        norm_ffn_in,
        &mut scratch.prequant,
    )?;

    let selected = select_experts_with_options(&scratch.router_logits, top_k, options);
    accumulate_selected_experts(
        out,
        norm_ffn_in,
        layer,
        num_experts,
        expert_ffn_dim,
        options,
        &selected,
        scratch,
        weights,
    )?;

    Ok(selected)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeLayerConfig {
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_ffn_dim: usize,
    pub(crate) use_shared: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched shared expert prefill helper shares prequantized norm inputs"
)]
fn add_batched_shared_expert(
    out_chunk: &mut [f32],
    norm_chunk: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    layer: usize,
    fallback_ffn_dim: usize,
    options: MoeOptions<'_>,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let [sg, su, sd] = resolve_moe_shared_experts(weights, layer, options.moe_cache)?;
    let shexp_dim = infer_shexp_ffn_dim(&sg, hidden_dim, fallback_ffn_dim);
    let expected = hidden_dim * shexp_dim;
    for v in [&sg, &su, &sd] {
        validate_expert_tensor_elems(v, expected, hidden_dim, shexp_dim)?;
    }

    let mut gate = vec![0.0_f32; seq_len * shexp_dim];
    let mut up = vec![0.0_f32; seq_len * shexp_dim];
    let mut act = vec![0.0_f32; seq_len * shexp_dim];
    matmul_prequant_any(&mut gate, &sg, norm_chunk, prequant, seq_len)?;
    matmul_prequant_any(&mut up, &su, norm_chunk, prequant, seq_len)?;
    apply_moe_activation(options.activation, &mut act, &gate, &up)?;
    prequant.begin_batch(seq_len, shexp_dim);
    matmul_prequant_any(out_chunk, &sd, &act, prequant, seq_len)?;
    if let Some(gate_w) = options.shexp_gate {
        for t in 0..seq_len {
            let scale = shexp_gate_scale(
                Some(gate_w),
                &norm_chunk[t * hidden_dim..(t + 1) * hidden_dim],
            );
            for v in &mut out_chunk[t * hidden_dim..(t + 1) * hidden_dim] {
                *v *= scale;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched single-expert group GEMM helper keeps run_batched_moe_ffn_cached concise"
)]
fn run_batched_expert_group(
    out_chunk: &mut [f32],
    norm_chunk: &[f32],
    hidden_dim: usize,
    layer: usize,
    expert_idx: usize,
    hits: &[(usize, f32)],
    moe: MoeLayerConfig,
    options: MoeOptions<'_>,
    use_fused_gu: bool,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m = hits.len();
    let e_dim = moe.expert_ffn_dim;
    let activation = options.activation;
    let mut x_batch = Vec::with_capacity(m * hidden_dim);
    for &(tok, _) in hits {
        x_batch.extend_from_slice(&norm_chunk[tok * hidden_dim..(tok + 1) * hidden_dim]);
    }
    let d_view = resolve_down_expert(
        weights,
        layer,
        expert_idx,
        moe.num_experts,
        options.moe_cache,
    )?;
    prequant.begin_batch(m, hidden_dim);

    let mut act = vec![0.0_f32; m * e_dim];
    if use_fused_gu {
        let gu_view = resolve_gate_up_expert(
            weights,
            layer,
            expert_idx,
            moe.num_experts,
            options.moe_cache,
        )?;
        let mut gu = vec![0.0_f32; m * e_dim * 2];
        matmul_prequant_any(&mut gu, &gu_view, &x_batch, prequant, m)?;
        for row in 0..m {
            let row_gu = &gu[row * e_dim * 2..(row + 1) * e_dim * 2];
            let (g_half, u_half) = row_gu.split_at(e_dim);
            apply_moe_activation(
                activation,
                &mut act[row * e_dim..(row + 1) * e_dim],
                g_half,
                u_half,
            )?;
        }
    } else {
        let (g_view, u_view) = resolve_gate_and_up_experts(
            weights,
            layer,
            expert_idx,
            moe.num_experts,
            options.moe_cache,
        )?;
        let mut g_buf = vec![0.0_f32; m * e_dim];
        let mut u_buf = vec![0.0_f32; m * e_dim];
        matmul_prequant_any(&mut g_buf, &g_view, &x_batch, prequant, m)?;
        matmul_prequant_any(&mut u_buf, &u_view, &x_batch, prequant, m)?;
        apply_moe_activation(activation, &mut act, &g_buf, &u_buf)?;
    }

    prequant.begin_batch(m, e_dim);
    let mut e_out = vec![0.0_f32; m * hidden_dim];
    matmul_prequant_any(&mut e_out, &d_view, &act, prequant, m)?;
    for (row, &(tok, gate_w)) in hits.iter().enumerate() {
        let dst = &mut out_chunk[tok * hidden_dim..(tok + 1) * hidden_dim];
        let src = &e_out[row * hidden_dim..(row + 1) * hidden_dim];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += gate_w * s;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched MoE prefill helper groups tokens per expert for parallel GEMM"
)]
pub(crate) fn run_batched_moe_ffn_cached(
    out_chunk: &mut [f32],
    norm_chunk: &[f32],
    seq_len: usize,
    layer: usize,
    moe: MoeLayerConfig,
    options: MoeOptions<'_>,
    scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if seq_len == 0 {
        return Ok(());
    }
    let hidden_dim = norm_chunk.len() / seq_len;
    if moe.num_experts == 0 || moe.top_k == 0 || moe.expert_ffn_dim == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen3moe".to_owned(),
            reason: format!(
                "invalid MoE configuration: num_experts={}, top_k={}, expert_ffn_dim={}",
                moe.num_experts, moe.top_k, moe.expert_ffn_dim
            ),
        });
    }
    out_chunk.fill(0.0);

    let router_view = resolve_moe_router(weights, layer, options.moe_cache)?;
    ensure_quant_supported("qwen3moe", &router_view)?;
    scratch.prequant.begin_batch(seq_len, hidden_dim);

    if moe.use_shared {
        add_batched_shared_expert(
            out_chunk,
            norm_chunk,
            seq_len,
            hidden_dim,
            layer,
            moe.expert_ffn_dim,
            options,
            &mut scratch.prequant,
            weights,
        )?;
        scratch.prequant.begin_batch(seq_len, hidden_dim);
    }

    let mut router_logits = vec![0.0_f32; seq_len * moe.num_experts];
    matmul_prequant_any(
        &mut router_logits,
        &router_view,
        norm_chunk,
        &mut scratch.prequant,
        seq_len,
    )?;

    let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); moe.num_experts];
    for t in 0..seq_len {
        let logits = &router_logits[t * moe.num_experts..(t + 1) * moe.num_experts];
        let selected = select_experts_with_options(logits, moe.top_k, options);
        for (e_idx, w) in selected {
            per_expert[e_idx].push((t, w));
        }
    }

    let use_fused_gu = options.moe_cache.map_or_else(
        || weights.contains_tensor(&format!("blk.{layer}.ffn_gate_up_exps.weight")),
        |mc| mc.use_fused_gu,
    );
    for (expert_idx, hits) in per_expert.iter().enumerate() {
        if !hits.is_empty() {
            run_batched_expert_group(
                out_chunk,
                norm_chunk,
                hidden_dim,
                layer,
                expert_idx,
                hits,
                moe,
                options,
                use_fused_gu,
                &mut scratch.prequant,
                weights,
            )?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched dense-or-MoE FFN prefill helper shared across hybrid and MoE architectures"
)]
pub(crate) fn run_batched_moe_or_dense_ffn_cached(
    spec: DenseAttnLayerSpec,
    layer: usize,
    moe: Option<MoeLayerConfig>,
    options: MoeOptions<'_>,
    layer_cache: &QwenLayerCache,
    seq_len: usize,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if seq_len == 0 {
        return Ok(());
    }
    let Some(moe_cfg) = moe else {
        return run_batched_dense_swiglu_layer(spec, layer, seq_len, layer_cache, bs, weights);
    };
    let mut options = options;
    if options.moe_cache.is_none() {
        options.moe_cache = layer_cache.moe.as_ref();
    }
    let (has_router, has_dense) = if let Some(mc) = options.moe_cache {
        (mc.has_router, mc.has_dense_ffn)
    } else {
        (
            weights.contains_tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
                || weights.contains_tensor(&format!("model.layers.{layer}.mlp.gate.weight")),
            weights.contains_tensor(&format!("blk.{layer}.ffn_gate.weight"))
                || weights.contains_tensor(&format!("model.layers.{layer}.mlp.gate_proj.weight")),
        )
    };
    if has_router || !has_dense {
        let h_dim = spec.hidden_dim;
        crate::common::norm_rows(
            &mut bs.norm[..seq_len * h_dim],
            &bs.hidden[..seq_len * h_dim],
            &layer_cache.ffn_norm,
            h_dim,
            spec.rms_eps,
        )?;
        run_batched_moe_ffn_cached(
            &mut bs.proj[..seq_len * h_dim],
            &bs.norm[..seq_len * h_dim],
            seq_len,
            layer,
            moe_cfg,
            options,
            moe_scratch,
            weights,
        )?;
        for (h, &r) in bs.hidden[..seq_len * h_dim]
            .iter_mut()
            .zip(bs.proj[..seq_len * h_dim].iter())
        {
            *h += r;
        }
        Ok(())
    } else {
        run_batched_dense_swiglu_layer(spec, layer, seq_len, layer_cache, bs, weights)
    }
}
