//! `Flint` (`flint`) hybrid `SWA`/`NoPE`/`RoPE` + optional query `LoRA` + `attn_sinks`
//! + `SITU` dense/sparse+shared `MoE` execution recipe.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};

use crate::cache::{QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch,
    apply_per_head_rmsnorm_into, apply_rope_batch, bounds_err, embed_prefill_chunk,
    embed_token_into, ensure_quant_supported, even_head_dim, is_supported_quant,
    matmul_prequant_any, norm_rows, project_lm_head_prequant, read_required_1d_f32,
    resolve_checked_2d, resolve_tensor, run_gqa_causal_batched, situ_activation,
    validate_prefill_bounds, with_qwen_batch_scratch,
};
use crate::kernels_compat::{dot_product_f32, rmsnorm};
use crate::qwen3_moe::{
    MoeActivation, MoeGatingFunc, MoeLayerConfig, MoeOptions, MoeScratch,
    run_batched_moe_ffn_cached, with_moe_scratch,
};

/// `Flint` (`flint`) architecture recipe supporting sliding-window attention patterns,
/// mixed `NoPE`/`RoPE` layers, optional query `LoRA` (`attn_q_a`/`attn_q_b`), per-head
/// attention sinks (`attn_sinks`), optional post-attention/post-MLP norms, and bounded `SITU`
/// FFN/`MoE`.
#[derive(Debug, Clone)]
pub struct FlintRecipe {
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension.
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
    /// Number of leading dense FFN layers before `MoE` begins.
    pub leading_dense_block_count: usize,
    /// Total routed expert count (`0` for dense-only variants).
    pub num_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts on `MoE` layers.
    pub num_shared_experts: usize,
    /// Per-expert intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
    /// Whether selected router weights are normalized to unit sum.
    pub expert_weights_norm: bool,
    /// When `true`, router gating uses `sigmoid`; when `false`, `softmax` (unless `exp_probs_b.bias` exists).
    pub expert_gating_sigmoid: bool,
    /// Sliding-window attention span (`0` disables windowing).
    pub sliding_window: usize,
    /// Per-layer sliding-window boolean pattern (indexed modulo pattern length; empty enables SWA iff `sliding_window > 0`).
    pub sliding_window_pattern: Vec<bool>,
    /// Per-layer `RoPE` enable pattern (`false` = `NoPE`; empty enables `RoPE` on all layers).
    pub rope_pattern: Vec<bool>,
    /// Optional query low-rank projection rank (`attn_q_a` / `attn_q_b`).
    pub q_lora_rank: Option<usize>,
    /// `LLM_FFN_SITU` gate `tanh` bound parameter (`beta > 0`, `<= 0` leaves gate unbounded).
    pub situ_beta: f32,
    /// `LLM_FFN_SITU` up `tanh` bound parameter (`linear_beta > 0`, `<= 0` leaves up linear).
    pub situ_linear_beta: f32,
}

impl Default for FlintRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl FlintRecipe {
    /// Creates a baseline `flint` hybrid `SWA`/`NoPE`/`MoE` recipe.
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
            leading_dense_block_count: 1,
            num_experts: 64,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 1024,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            expert_gating_sigmoid: false,
            sliding_window: 512,
            sliding_window_pattern: Vec::new(),
            rope_pattern: Vec::new(),
            q_lora_rank: None,
            situ_beta: 2.0,
            situ_linear_beta: 2.0,
        }
    }

    /// Returns `true` when `layer` uses sliding-window attention.
    #[must_use]
    pub fn is_swa_layer(&self, layer: usize) -> bool {
        if self.sliding_window == 0 {
            return false;
        }
        if self.sliding_window_pattern.is_empty() {
            return true;
        }
        self.sliding_window_pattern[layer % self.sliding_window_pattern.len()]
    }

    /// Returns `true` when `layer` applies rotary embeddings (`false` = `NoPE`).
    #[must_use]
    pub fn uses_rope_layer(&self, layer: usize) -> bool {
        if self.rope_pattern.is_empty() {
            return true;
        }
        self.rope_pattern[layer % self.rope_pattern.len()]
    }

    const fn attn_spec(&self) -> DenseAttnLayerSpec {
        DenseAttnLayerSpec {
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            use_qkv_bias: false,
            use_qk_norm: true,
        }
    }

    const fn cache_spec(&self) -> QwenCacheSpec {
        QwenCacheSpec {
            arch: "flint",
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            use_qkv_bias: false,
            use_qk_norm: true,
            qwen35_full_interval: None,
            num_experts: if self.num_experts > 0 {
                Some(self.num_experts)
            } else {
                None
            },
            mla: None,
        }
    }
}

fn validate_flint_spec(recipe: &FlintRecipe) -> Result<(), K3Error> {
    if recipe.num_layers == 0
        || recipe.hidden_dim == 0
        || recipe.n_heads_q == 0
        || recipe.n_heads_kv == 0
        || recipe.head_dim < 2
        || !recipe.rms_eps.is_finite()
        || recipe.rms_eps <= 0.0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "flint".to_owned(),
            reason: "FlintRecipe contains zero or non-finite geometry parameters".to_owned(),
        });
    }
    Ok(())
}

fn project_flint_q_only(
    recipe: &FlintRecipe,
    layer: usize,
    m: usize,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let q_dim = recipe.n_heads_q * even_head_dim(recipe.head_dim);
    let q_a_name = format!("blk.{layer}.attn_q_a.weight");
    let use_q_lora =
        recipe.q_lora_rank.is_some_and(|rank| rank > 0) || weights.contains_tensor(&q_a_name);
    if use_q_lora && weights.contains_tensor(&q_a_name) {
        let q_a_view = resolve_tensor(weights, &q_a_name, &[])?;
        ensure_quant_supported("flint", &q_a_view)?;
        let q_rank = recipe
            .q_lora_rank
            .filter(|&rank| rank > 0)
            .unwrap_or_else(|| q_a_view.num_elements() / hidden_dim.max(1));
        let mut q_lat = vec![0.0_f32; m * q_rank];
        matmul_prequant_any(
            &mut q_lat,
            &q_a_view,
            &bs.norm[..m * hidden_dim],
            &mut bs.prequant,
            m,
        )?;
        let q_a_norm_name = format!("blk.{layer}.attn_q_a_norm.weight");
        let q_b_in = if weights.contains_tensor(&q_a_norm_name) {
            let norm_w = read_required_1d_f32(weights, &q_a_norm_name, &[], q_rank, "flint")?;
            let mut normed = vec![0.0_f32; m * q_rank];
            norm_rows(&mut normed, &q_lat, &norm_w, q_rank, recipe.rms_eps)?;
            normed
        } else {
            q_lat
        };
        let lora_qb_view = resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_q_b.weight"),
            &[],
            q_rank,
            q_dim,
            "flint",
        )?;
        bs.prequant.begin_batch(m, q_rank);
        return matmul_prequant_any(
            &mut bs.q[..m * q_dim],
            &lora_qb_view,
            &q_b_in,
            &mut bs.prequant,
            m,
        );
    }

    let q_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_q.weight"),
        &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
        hidden_dim,
        q_dim,
        "flint",
    )?;
    matmul_prequant_any(
        &mut bs.q[..m * q_dim],
        &q_view,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        m,
    )
}

fn project_flint_qkv(
    recipe: &FlintRecipe,
    layer: usize,
    m: usize,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let head_d_even = even_head_dim(recipe.head_dim);
    let kv_dim = recipe.n_heads_kv * head_d_even;

    let k_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_k.weight"),
        &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
        hidden_dim,
        kv_dim,
        "flint",
    )?;
    let v_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_v.weight"),
        &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
        hidden_dim,
        kv_dim,
        "flint",
    )?;

    bs.prequant.begin_batch(m, hidden_dim);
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
    project_flint_q_only(recipe, layer, m, bs, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-token SWA+sinks causal GQA accumulator across active window"
)]
fn attend_flint_token_with_sinks(
    spec: DenseAttnLayerSpec,
    t: usize,
    earliest_abs: usize,
    abs_pos: usize,
    capacity_slots: usize,
    sinks: Option<&[f32]>,
    bs: &mut QwenBatchScratch,
    layer_kv: &[f32],
) {
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    let slot_stride = 2 * kv_dim;
    let eff_len = (abs_pos + 1) - earliest_abs;
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
    let scale = 1.0_f32 / (head_d_even as f32).sqrt();
    let ratio = (spec.n_heads_q / spec.n_heads_kv).max(1);

    for q_h in 0..spec.n_heads_q {
        let kv_h = (q_h / ratio).min(spec.n_heads_kv - 1);
        let q_vec = &bs.q[t * q_dim + q_h * head_d_even..t * q_dim + (q_h + 1) * head_d_even];
        let mut max_score = sinks
            .and_then(|s| s.get(q_h).copied())
            .unwrap_or(f32::NEG_INFINITY);

        for (step, p) in (earliest_abs..=abs_pos).enumerate() {
            let p_slot = p % capacity_slots;
            let k_off = p_slot * slot_stride + kv_h * head_d_even;
            let s = dot_product_f32(q_vec, &layer_kv[k_off..k_off + head_d_even]) * scale;
            bs.scores_scratch[step] = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut sum_exp = sinks
            .and_then(|s| s.get(q_h).copied())
            .map_or(0.0_f32, |sink_logit| (sink_logit - max_score).exp());
        for score in &mut bs.scores_scratch[..eff_len] {
            let w = (*score - max_score).exp();
            *score = w;
            sum_exp += w;
        }
        let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
            1.0_f32 / sum_exp
        } else {
            0.0_f32
        };

        let dst =
            &mut bs.attn_out[t * q_dim + q_h * head_d_even..t * q_dim + (q_h + 1) * head_d_even];
        dst.fill(0.0);
        for (step, p) in (earliest_abs..=abs_pos).enumerate() {
            let weight = bs.scores_scratch[step] * inv_sum;
            let p_slot = p % capacity_slots;
            let v_off = p_slot * slot_stride + kv_dim + kv_h * head_d_even;
            for (d, &vv) in dst
                .iter_mut()
                .zip(layer_kv[v_off..v_off + head_d_even].iter())
            {
                *d += weight * vv;
            }
        }
    }
}

fn run_flint_swa_sinks_gqa(
    spec: DenseAttnLayerSpec,
    start_pos: usize,
    m: usize,
    window: Option<usize>,
    sinks: Option<&[f32]>,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
) -> Result<(), K3Error> {
    if window.is_none() && sinks.is_none() {
        let hd = even_head_dim(spec.head_dim);
        return run_gqa_causal_batched(
            spec,
            start_pos,
            m,
            &bs.q[..m * spec.n_heads_q * hd],
            &bs.k[..m * spec.n_heads_kv * hd],
            &bs.v[..m * spec.n_heads_kv * hd],
            &mut bs.attn_out[..m * spec.n_heads_q * hd],
            layer_kv,
            None,
            &mut bs.scores_scratch,
        );
    }

    let head_d_even = even_head_dim(spec.head_dim);
    let kv_dim = spec.n_heads_kv * head_d_even;
    let slot_stride = 2 * kv_dim;
    let capacity_slots = layer_kv.len() / slot_stride.max(1);
    if capacity_slots == 0 {
        return Err(bounds_err(
            "kv_cache",
            0,
            slot_stride.saturating_mul(size_of::<f32>()),
            size_of_val(layer_kv),
            "Flint layer KV cache smaller than 1 token slot",
        ));
    }

    for t in 0..m {
        let abs_pos = start_pos + t;
        let slot = abs_pos % capacity_slots;
        let slot_slice = &mut layer_kv[slot * slot_stride..(slot + 1) * slot_stride];
        slot_slice[..kv_dim].copy_from_slice(&bs.k[t * kv_dim..(t + 1) * kv_dim]);
        slot_slice[kv_dim..].copy_from_slice(&bs.v[t * kv_dim..(t + 1) * kv_dim]);

        let active_total = (abs_pos + 1).min(capacity_slots);
        let eff_len = window.map_or(active_total, |w| active_total.min(w.max(1)));
        let earliest_abs = (abs_pos + 1) - eff_len;
        if bs.scores_scratch.len() < eff_len {
            bs.scores_scratch.resize(eff_len, 0.0);
        }
        attend_flint_token_with_sinks(
            spec,
            t,
            earliest_abs,
            abs_pos,
            capacity_slots,
            sinks,
            bs,
            layer_kv,
        );
    }
    Ok(())
}

fn finish_flint_attn_output(
    recipe: &FlintRecipe,
    layer: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let q_dim = recipe.n_heads_q * even_head_dim(recipe.head_dim);
    let o_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
    )?;
    ensure_quant_supported("flint", &o_view)?;
    bs.prequant.begin_batch(m, q_dim);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &o_view,
        &bs.attn_out[..m * q_dim],
        &mut bs.prequant,
        m,
    )?;
    if let Some(post_norm) = &layer_cache.attn_post_norm {
        norm_rows(
            &mut bs.norm[..m * hidden_dim],
            &bs.proj[..m * hidden_dim],
            post_norm,
            hidden_dim,
            recipe.rms_eps,
        )?;
        bs.proj[..m * hidden_dim].copy_from_slice(&bs.norm[..m * hidden_dim]);
    }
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
    reason = "Flint attention runner handles SWA/NoPE/RoPE, optional Q-LoRA, sinks, and post-norm"
)]
fn run_flint_attn_batch(
    recipe: &FlintRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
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

    project_flint_qkv(recipe, layer, m, bs, weights)?;

    if let (Some(qw), Some(kw)) = (&layer_cache.q_norm, &layer_cache.k_norm) {
        apply_per_head_rmsnorm_into(
            &mut bs.q[..m * q_dim],
            head_d_even,
            qw,
            recipe.rms_eps,
            &mut bs.head_tmp,
        )?;
        apply_per_head_rmsnorm_into(
            &mut bs.k[..m * kv_dim],
            head_d_even,
            kw,
            recipe.rms_eps,
            &mut bs.head_tmp,
        )?;
    }

    if recipe.uses_rope_layer(layer) {
        let rope_seq = (start_pos + m).max(start_pos + 1);
        apply_rope_batch(
            &mut bs.q[..m * q_dim],
            recipe.n_heads_q,
            head_d_even,
            start_pos,
            rope_seq,
            recipe.rope_theta,
        )?;
        apply_rope_batch(
            &mut bs.k[..m * kv_dim],
            recipe.n_heads_kv,
            head_d_even,
            start_pos,
            rope_seq,
            recipe.rope_theta,
        )?;
    }

    let window = recipe.is_swa_layer(layer).then_some(recipe.sliding_window);
    run_flint_swa_sinks_gqa(
        spec,
        start_pos,
        m,
        window,
        layer_cache.attn_sinks.as_deref(),
        bs,
        layer_kv,
    )?;

    finish_flint_attn_output(recipe, layer, m, layer_cache, bs, weights)
}

fn run_flint_dense_situ_ffn(
    recipe: &FlintRecipe,
    layer: usize,
    m: usize,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let ffn_dim = recipe.ffn_dim;
    let g_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.ffn_gate.weight"),
        &[&format!("model.layers.{layer}.mlp.gate_proj.weight")],
        hidden_dim,
        ffn_dim,
        "flint",
    )?;
    let u_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.ffn_up.weight"),
        &[&format!("model.layers.{layer}.mlp.up_proj.weight")],
        hidden_dim,
        ffn_dim,
        "flint",
    )?;
    let d_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.ffn_down.weight"),
        &[&format!("model.layers.{layer}.mlp.down_proj.weight")],
        ffn_dim,
        hidden_dim,
        "flint",
    )?;
    bs.prequant.begin_batch(m, hidden_dim);
    matmul_prequant_any(
        &mut bs.gate[..m * ffn_dim],
        &g_view,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        m,
    )?;
    matmul_prequant_any(
        &mut bs.up[..m * ffn_dim],
        &u_view,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        m,
    )?;
    situ_activation(
        &mut bs.act[..m * ffn_dim],
        &bs.gate[..m * ffn_dim],
        &bs.up[..m * ffn_dim],
        recipe.situ_beta,
        recipe.situ_linear_beta,
    )?;
    bs.prequant.begin_batch(m, ffn_dim);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &d_view,
        &bs.act[..m * ffn_dim],
        &mut bs.prequant,
        m,
    )
}

fn run_flint_ffn_batch(
    recipe: &FlintRecipe,
    layer: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.ffn_norm,
        hidden_dim,
        recipe.rms_eps,
    )?;

    let (has_router, has_dense) = if let Some(mc) = layer_cache.moe.as_ref() {
        (mc.has_router, mc.has_dense_ffn)
    } else {
        (
            weights.contains_tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
                || weights.contains_tensor(&format!("model.layers.{layer}.mlp.gate.weight")),
            weights.contains_tensor(&format!("blk.{layer}.ffn_gate.weight")),
        )
    };
    let is_dense = recipe.num_experts == 0
        || (layer < recipe.leading_dense_block_count && !has_router)
        || (!has_router && has_dense);

    if is_dense {
        run_flint_dense_situ_ffn(recipe, layer, m, bs, weights)?;
    } else {
        let gating = if recipe.expert_gating_sigmoid || layer_cache.exp_probs_bias.is_some() {
            MoeGatingFunc::Sigmoid
        } else {
            MoeGatingFunc::Softmax
        };
        run_batched_moe_ffn_cached(
            &mut bs.proj[..m * hidden_dim],
            &bs.norm[..m * hidden_dim],
            m,
            layer,
            MoeLayerConfig {
                num_experts: recipe.num_experts,
                top_k: recipe.num_experts_per_tok,
                expert_ffn_dim: recipe.expert_ffn_dim,
                use_shared: recipe.num_shared_experts > 0,
            },
            MoeOptions {
                gating,
                shexp_gate: layer_cache.shexp_gate.as_deref(),
                exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
                expert_weights_scale: recipe.expert_weights_scale,
                expert_weights_norm: recipe.expert_weights_norm,
                activation: MoeActivation::Situ {
                    beta: recipe.situ_beta,
                    linear_beta: recipe.situ_linear_beta,
                },
                moe_cache: layer_cache.moe.as_ref(),
            },
            moe_scratch,
            weights,
        )?;
    }

    if let Some(post_norm) = &layer_cache.ffn_post_norm {
        norm_rows(
            &mut bs.norm[..m * hidden_dim],
            &bs.proj[..m * hidden_dim],
            post_norm,
            hidden_dim,
            recipe.rms_eps,
        )?;
        bs.proj[..m * hidden_dim].copy_from_slice(&bs.norm[..m * hidden_dim]);
    }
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
    reason = "layer loop passes recipe, cache, shared batch/MoE scratch, KV cache, and weights"
)]
fn run_flint_chunk(
    recipe: &FlintRecipe,
    start_pos: usize,
    chunk_len: usize,
    cache: &QwenModelCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let layers = recipe.num_layers;
    let layer_stride = kv_cache.len() / layers.max(1);
    for layer in 0..layers {
        let layer_cache = &cache.layers[layer];
        if layer_cache.is_mtp {
            continue;
        }
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        run_flint_attn_batch(
            recipe,
            layer,
            start_pos,
            chunk_len,
            layer_cache,
            bs,
            layer_kv,
            weights,
        )?;
        run_flint_ffn_batch(
            recipe,
            layer,
            chunk_len,
            layer_cache,
            bs,
            moe_scratch,
            weights,
        )?;
    }
    Ok(())
}

impl ArchRecipe for FlintRecipe {
    fn architecture_id(&self) -> &'static str {
        "flint"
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
        validate_flint_spec(self)?;
        let hidden_dim = self.hidden_dim;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        let bounds = validate_prefill_bounds(ctx, "flint", hidden_dim)?;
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
            run_flint_chunk(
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
        validate_flint_spec(self)?;
        let tok = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "flint".to_owned(),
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
                    run_flint_chunk(self, pos, 1, &cache, bs, moe_scratch, kv_cache, weights)?;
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
