//! `MiniCPM5-MoE` (`minicpm5_moe`) sigmoid-gated `GQA` + dense-lead / `MoE` execution recipe.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};

use crate::cache::{QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch,
    apply_per_head_rmsnorm_into, apply_rope_batch, embed_prefill_chunk, embed_token_into,
    ensure_quant_supported, even_head_dim, is_supported_quant, matmul_prequant_any, norm_rows,
    project_lm_head_prequant, read_required_1d_f32, resolve_checked_2d, resolve_tensor,
    run_batched_dense_swiglu_layer, run_gqa_causal_batched, sigmoid_f32, validate_prefill_bounds,
    with_qwen_batch_scratch,
};
use crate::kernels_compat::rmsnorm;
use crate::qwen3_moe::{
    MoeGatingFunc, MoeLayerConfig, MoeOptions, MoeScratch, run_batched_moe_ffn_cached,
    with_moe_scratch,
};

/// `MiniCPM5-MoE` (`minicpm5_moe`) architecture recipe supporting sigmoid-gated attention,
/// optional decoupled `k_rope` normalization, depth/embedding scaling, dense lead layers,
/// and sigmoid-gated sparse + shared `MoE`.
#[derive(Debug, Clone)]
pub struct MiniCPM5MoeRecipe {
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension (for leading dense layers).
    pub ffn_dim: usize,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value attention head count.
    pub n_heads_kv: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Standard `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency.
    pub rope_theta: f32,
    /// Number of leading dense FFN layers before `MoE` layers begin.
    pub leading_dense_block_count: usize,
    /// Total routed expert count on `MoE` layers.
    pub num_experts: usize,
    /// Number of routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts on `MoE` layers.
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
    /// Whether top-`k` sigmoid router weights are normalized to unit sum.
    pub expert_weights_norm: bool,
    /// Optional input token embedding scale multiplier (`1.0` = disabled).
    pub emb_scale: f32,
    /// Optional residual depth numerator (`scale = scale_depth / sqrt(num_layers)`).
    pub scale_depth: Option<f32>,
}

impl Default for MiniCPM5MoeRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl MiniCPM5MoeRecipe {
    /// Creates a baseline `minicpm5_moe` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 32,
            hidden_dim: 2560,
            ffn_dim: 6912,
            n_heads_q: 20,
            n_heads_kv: 4,
            head_dim: 128,
            vocab_size: 73_440,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            leading_dense_block_count: 1,
            num_experts: 64,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 1024,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            emb_scale: 1.0,
            scale_depth: None,
        }
    }

    fn attn_spec(&self) -> DenseAttnLayerSpec {
        DenseAttnLayerSpec {
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            use_qkv_bias: false,
            use_qk_norm: false,
        }
    }

    fn residual_scale(&self) -> f32 {
        match self.scale_depth {
            Some(depth) if depth.is_finite() && self.num_layers > 0 => {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "layer count fits cleanly in f32"
                )]
                let denom = (self.num_layers as f32).sqrt();
                depth / denom
            }
            _ => 1.0,
        }
    }

    const fn cache_spec(&self) -> QwenCacheSpec {
        QwenCacheSpec {
            arch: "minicpm5_moe",
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            use_qkv_bias: false,
            use_qk_norm: false,
            qwen35_full_interval: None,
            num_experts: Some(self.num_experts),
            mla: None,
        }
    }
}

fn validate_minicpm5_spec(recipe: &MiniCPM5MoeRecipe) -> Result<(), K3Error> {
    if recipe.num_layers == 0
        || recipe.hidden_dim == 0
        || recipe.n_heads_q == 0
        || recipe.n_heads_kv == 0
        || recipe.head_dim < 2
        || !recipe.rms_eps.is_finite()
        || recipe.rms_eps <= 0.0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "minicpm5_moe".to_owned(),
            reason: "MiniCPM5MoeRecipe contains zero or non-finite geometry parameters".to_owned(),
        });
    }
    Ok(())
}

fn project_minicpm5_k_rope_and_gate(
    recipe: &MiniCPM5MoeRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<Option<Vec<f32>>, K3Error> {
    let head_d_even = even_head_dim(recipe.head_dim);
    let q_dim = recipe.n_heads_q * head_d_even;
    let kv_dim = recipe.n_heads_kv * head_d_even;
    let hidden_dim = recipe.hidden_dim;

    let k_rope_name = format!("blk.{layer}.attn_k_rope.weight");
    let has_k_rope = weights.contains_tensor(&k_rope_name);
    if has_k_rope {
        let k_rope_view = resolve_checked_2d(
            weights,
            &k_rope_name,
            &[],
            hidden_dim,
            kv_dim,
            "minicpm5_moe",
        )?;
        let mut k_rope = vec![0.0_f32; m * kv_dim];
        matmul_prequant_any(
            &mut k_rope,
            &k_rope_view,
            &bs.norm[..m * hidden_dim],
            &mut bs.prequant,
            m,
        )?;
        let k_rope_norm_name = format!("blk.{layer}.k_rope_norm.weight");
        if weights.contains_tensor(&k_rope_norm_name) {
            let norm_w =
                read_required_1d_f32(weights, &k_rope_norm_name, &[], head_d_even, "minicpm5_moe")?;
            apply_per_head_rmsnorm_into(
                &mut k_rope,
                head_d_even,
                &norm_w,
                recipe.rms_eps,
                &mut bs.head_tmp,
            )?;
        }
        let rope_seq = (start_pos + m).max(start_pos + 1);
        apply_rope_batch(
            &mut k_rope,
            recipe.n_heads_kv,
            head_d_even,
            start_pos,
            rope_seq,
            recipe.rope_theta,
        )?;
        for (dst, &src) in bs.k[..m * kv_dim].iter_mut().zip(k_rope.iter()) {
            *dst += src;
        }
    } else {
        let k_rope_norm_name = format!("blk.{layer}.k_rope_norm.weight");
        if weights.contains_tensor(&k_rope_norm_name) {
            let norm_w =
                read_required_1d_f32(weights, &k_rope_norm_name, &[], head_d_even, "minicpm5_moe")?;
            apply_per_head_rmsnorm_into(
                &mut bs.k[..m * kv_dim],
                head_d_even,
                &norm_w,
                recipe.rms_eps,
                &mut bs.head_tmp,
            )?;
        }
        let rope_seq = (start_pos + m).max(start_pos + 1);
        apply_rope_batch(
            &mut bs.k[..m * kv_dim],
            recipe.n_heads_kv,
            head_d_even,
            start_pos,
            rope_seq,
            recipe.rope_theta,
        )?;
    }

    let gate_name = format!("blk.{layer}.attn_gate.weight");
    if weights.contains_tensor(&gate_name) {
        let gate_view =
            resolve_checked_2d(weights, &gate_name, &[], hidden_dim, q_dim, "minicpm5_moe")?;
        let mut gate = vec![0.0_f32; m * q_dim];
        matmul_prequant_any(
            &mut gate,
            &gate_view,
            &bs.norm[..m * hidden_dim],
            &mut bs.prequant,
            m,
        )?;
        return Ok(Some(gate));
    }
    Ok(None)
}

fn project_minicpm5_qkv_gate(
    recipe: &MiniCPM5MoeRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<Option<Vec<f32>>, K3Error> {
    let head_d_even = even_head_dim(recipe.head_dim);
    let q_dim = recipe.n_heads_q * head_d_even;
    let kv_dim = recipe.n_heads_kv * head_d_even;
    let hidden_dim = recipe.hidden_dim;

    let q_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_q.weight"),
        &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
        hidden_dim,
        q_dim,
        "minicpm5_moe",
    )?;
    let k_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_k.weight"),
        &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
        hidden_dim,
        kv_dim,
        "minicpm5_moe",
    )?;
    let v_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_v.weight"),
        &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
        hidden_dim,
        kv_dim,
        "minicpm5_moe",
    )?;

    bs.prequant.begin_batch(m, hidden_dim);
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

    project_minicpm5_k_rope_and_gate(recipe, layer, start_pos, m, bs, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched MiniCPM5-MoE sigmoid-gated attention sublayer"
)]
fn run_minicpm5_attn_batch(
    recipe: &MiniCPM5MoeRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    residual_scale: f32,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let spec = recipe.attn_spec();
    let hidden_dim = recipe.hidden_dim;
    let head_d_even = even_head_dim(recipe.head_dim);
    let q_dim = recipe.n_heads_q * head_d_even;
    let kv_dim = recipe.n_heads_kv * head_d_even;

    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        recipe.rms_eps,
    )?;

    let gate = project_minicpm5_qkv_gate(recipe, layer, start_pos, m, bs, weights)?;
    let rope_seq = (start_pos + m).max(start_pos + 1);
    apply_rope_batch(
        &mut bs.q[..m * q_dim],
        recipe.n_heads_q,
        head_d_even,
        start_pos,
        rope_seq,
        recipe.rope_theta,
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

    if let Some(gate_vals) = gate {
        for (dst, &g) in bs.attn_out[..m * q_dim].iter_mut().zip(gate_vals.iter()) {
            *dst *= sigmoid_f32(g);
        }
    }

    let o_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
    )?;
    ensure_quant_supported("minicpm5_moe", &o_view)?;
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
        *h += residual_scale * r;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched MiniCPM5-MoE FFN chunk runner applies depth residual scaling"
)]
fn run_minicpm5_ffn_batch(
    recipe: &MiniCPM5MoeRecipe,
    layer: usize,
    chunk_len: usize,
    residual_scale: f32,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let is_dense = layer < recipe.leading_dense_block_count
        || (!weights.contains_tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
            && weights.contains_tensor(&format!("blk.{layer}.ffn_gate.weight")));

    if is_dense {
        let mut pre = Vec::new();
        let scale_needed = (residual_scale - 1.0).abs() > f32::EPSILON;
        if scale_needed {
            pre = bs.hidden[..chunk_len * hidden_dim].to_vec();
        }
        run_batched_dense_swiglu_layer(
            recipe.attn_spec(),
            layer,
            chunk_len,
            layer_cache,
            bs,
            weights,
        )?;
        if scale_needed {
            for (h, &p) in bs.hidden[..chunk_len * hidden_dim]
                .iter_mut()
                .zip(pre.iter())
            {
                let delta = *h - p;
                *h = p + residual_scale * delta;
            }
        }
        return Ok(());
    }

    norm_rows(
        &mut bs.norm[..chunk_len * hidden_dim],
        &bs.hidden[..chunk_len * hidden_dim],
        &layer_cache.ffn_norm,
        hidden_dim,
        recipe.rms_eps,
    )?;
    let moe = MoeLayerConfig {
        num_experts: recipe.num_experts,
        top_k: recipe.num_experts_per_tok,
        expert_ffn_dim: recipe.expert_ffn_dim,
        use_shared: recipe.num_shared_experts > 0,
    };
    let options = MoeOptions {
        gating: MoeGatingFunc::Sigmoid,
        exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
        shexp_gate: layer_cache.shexp_gate.as_deref(),
        expert_weights_scale: recipe.expert_weights_scale,
        expert_weights_norm: recipe.expert_weights_norm,
        moe_cache: layer_cache.moe.as_ref(),
        ..MoeOptions::default()
    };
    run_batched_moe_ffn_cached(
        &mut bs.proj[..chunk_len * hidden_dim],
        &bs.norm[..chunk_len * hidden_dim],
        chunk_len,
        layer,
        moe,
        options,
        moe_scratch,
        weights,
    )?;
    for (h, &r) in bs.hidden[..chunk_len * hidden_dim]
        .iter_mut()
        .zip(bs.proj[..chunk_len * hidden_dim].iter())
    {
        *h += residual_scale * r;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "layer loop passes recipe, cache, shared batch/MoE scratch, KV cache, and weights"
)]
fn run_minicpm5_chunk(
    recipe: &MiniCPM5MoeRecipe,
    start_pos: usize,
    chunk_len: usize,
    cache: &QwenModelCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    if (recipe.emb_scale - 1.0).abs() > f32::EPSILON {
        for v in &mut bs.hidden[..chunk_len * hidden_dim] {
            *v *= recipe.emb_scale;
        }
    }
    let residual_scale = recipe.residual_scale();
    let layers = recipe.num_layers;
    let layer_stride = kv_cache.len() / layers.max(1);

    for layer in 0..layers {
        let layer_cache = &cache.layers[layer];
        if layer_cache.is_mtp {
            continue;
        }
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        run_minicpm5_attn_batch(
            recipe,
            layer,
            start_pos,
            chunk_len,
            residual_scale,
            layer_cache,
            bs,
            layer_kv,
            weights,
        )?;
        run_minicpm5_ffn_batch(
            recipe,
            layer,
            chunk_len,
            residual_scale,
            layer_cache,
            bs,
            moe_scratch,
            weights,
        )?;
    }
    Ok(())
}

impl ArchRecipe for MiniCPM5MoeRecipe {
    fn architecture_id(&self) -> &'static str {
        "minicpm5_moe"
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
        validate_minicpm5_spec(self)?;
        let hidden_dim = self.hidden_dim;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        let bounds = validate_prefill_bounds(ctx, "minicpm5_moe", hidden_dim)?;
        let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
        let start_pos = bounds.start_pos;
        let total_new = num_soft + prompt.len();

        let cache = get_or_build_model_cache(self.cache_spec(), weights)?;
        let max_chunk = total_new.clamp(1, PREFILL_CHUNK_TOKENS);
        let mut bs = QwenBatchScratch::new(self.attn_spec(), max_chunk);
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
            run_minicpm5_chunk(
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
        validate_minicpm5_spec(self)?;
        let tok = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "minicpm5_moe".to_owned(),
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
        with_qwen_batch_scratch(self.attn_spec(), 1, |bs| {
            with_moe_scratch(
                self.hidden_dim,
                self.expert_ffn_dim,
                self.num_experts,
                |moe_scratch| {
                    embed_token_into(tok, &mut bs.hidden[..self.hidden_dim], weights)?;
                    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
                    run_minicpm5_chunk(self, pos, 1, &cache, bs, moe_scratch, kv_cache, weights)?;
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
