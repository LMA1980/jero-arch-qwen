//! `DeepSeek-V2` / `DeepSeek-R1-Distill` (`deepseek2`) Multi-Head Latent Attention (`MLA`)
//! matrix absorption with shared + routed `MoE` execution recipe.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};

use crate::cache::{
    CachedMlaLayer, MlaCacheDims, QwenCacheSpec, QwenLayerCache, QwenModelCache,
    get_or_build_model_cache,
};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch, apply_rope_batch,
    bounds_err, embed_prefill_chunk, embed_token_into, ensure_quant_supported, even_head_dim,
    is_supported_quant, matmul_prequant_any, norm_rows, project_lm_head_prequant, resolve_tensor,
    validate_prefill_bounds, with_qwen_batch_scratch,
};
use crate::kernels_compat::{PreQuantBuffers, mla_absorbed_attention, rmsnorm};
use crate::qwen3_moe::{
    MoeGatingFunc, MoeLayerConfig, MoeOptions, MoeScratch, run_batched_moe_or_dense_ffn_cached,
    with_moe_scratch,
};

/// Multi-Head Latent Attention (`MLA`) projection geometry for `deepseek2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepSeek2MlaConfig {
    /// Low-rank compressed KV latent rank (`d_c`, e.g. `512`).
    pub kv_lora_rank: usize,
    /// Optional query low-rank compression dimension (`1536` on full DeepSeek-V2, `None` on Lite).
    pub q_lora_rank: Option<usize>,
    /// Non-rotary per-head query/key dimension (`d_nope`, e.g. `128`).
    pub qk_nope_head_dim: usize,
    /// Decoupled `RoPE` per-head key/query dimension (`d_R`, e.g. `64`).
    pub qk_rope_head_dim: usize,
    /// Per-head value dimension (`d_v`, e.g. `128`).
    pub v_head_dim: usize,
}

impl Default for DeepSeek2MlaConfig {
    fn default() -> Self {
        Self {
            kv_lora_rank: 512,
            q_lora_rank: None,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
        }
    }
}

/// `DeepSeek-V2` / `DeepSeek-R1-Distill` (`deepseek2`) `MLA` + Shared/Routed `MoE` recipe.
#[derive(Debug, Clone)]
pub struct DeepSeek2Recipe {
    /// Transformer block layer count (`27` for DeepSeek-V2-Lite).
    pub num_layers: usize,
    /// Model embedding and hidden dimension (`2048` for DeepSeek-V2-Lite).
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension (first layer / non-MoE layers).
    pub ffn_dim: usize,
    /// Attention query head count (`16` for DeepSeek-V2-Lite).
    pub n_heads: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Standard `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency (`10_000.0`).
    pub rope_theta: f32,
    /// Multi-Head Latent Attention configuration.
    pub mla: DeepSeek2MlaConfig,
    /// Total routed expert count (`64` for DeepSeek-V2-Lite).
    pub num_experts: usize,
    /// Active routed expert count per token (`6` for DeepSeek-V2-Lite).
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts (`2` for DeepSeek-V2-Lite).
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension (`1408` for DeepSeek-V2-Lite).
    pub expert_ffn_dim: usize,
}

/// Canonical alias for [`DeepSeek2Recipe`] (`deepseek2` Multi-Head Latent Attention).
pub type DeepSeek2MlaRecipe = DeepSeek2Recipe;

impl Default for DeepSeek2Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl DeepSeek2Recipe {
    /// Creates a baseline `deepseek2` recipe matching `DeepSeek-V2-Lite-16B-A2.4B`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 27,
            hidden_dim: 2048,
            ffn_dim: 10_944,
            n_heads: 16,
            vocab_size: 102_400,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            mla: DeepSeek2MlaConfig {
                kv_lora_rank: 512,
                q_lora_rank: None,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
            },
            num_experts: 64,
            num_experts_per_tok: 6,
            num_shared_experts: 2,
            expert_ffn_dim: 1408,
        }
    }
}

/// Absorbs `W^{UK}` (`[n_heads, d_nope, kv_lora_rank]`) into query non-rotary projections
/// (`[n_heads * d_nope]`), runs absorbed `MLA` attention directly over compressed latent KV cache
/// entries (`[c_kv, k_rope]`), and projects per-head latent context outputs through absorbed
/// `W^{UV}` (`[n_heads, v_head_dim, kv_lora_rank]`).
///
/// # Errors
///
/// Returns [`K3Error`] if slice lengths do not match the configured `MLA` head dimensions or if
/// latent KV attention fails bounds checks.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit matrix-absorption reference contract for DeepSeek2 MLA verification"
)]
pub fn run_mla_absorbed_attention(
    out_heads: &mut [f32],
    q_nope: &[f32],
    q_rotary: &[f32],
    kv_latent_cache: &[f32],
    k_up_proj: &[f32],
    v_up_proj: &[f32],
    n_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    rope_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
) -> Result<(), K3Error> {
    if n_heads == 0
        || kv_lora_rank == 0
        || qk_nope_head_dim == 0
        || rope_head_dim == 0
        || v_head_dim == 0
        || q_nope.len() != n_heads * qk_nope_head_dim
        || q_rotary.len() != n_heads * rope_head_dim
        || out_heads.len() != n_heads * v_head_dim
        || k_up_proj.len() != n_heads * qk_nope_head_dim * kv_lora_rank
        || v_up_proj.len() != n_heads * v_head_dim * kv_lora_rank
    {
        return Err(bounds_err(
            "mla_absorbed",
            0,
            size_of_val(out_heads),
            size_of_val(kv_latent_cache),
            "MLA absorbed attention slice dimensions do not match configuration",
        ));
    }

    let mut q_absorbed = vec![0.0_f32; n_heads * kv_lora_rank];
    for h in 0..n_heads {
        let q_h = &q_nope[h * qk_nope_head_dim..(h + 1) * qk_nope_head_dim];
        let k_up_head = &k_up_proj
            [h * qk_nope_head_dim * kv_lora_rank..(h + 1) * qk_nope_head_dim * kv_lora_rank];
        let dst = &mut q_absorbed[h * kv_lora_rank..(h + 1) * kv_lora_rank];
        for (d, &q_val) in q_h.iter().enumerate() {
            let row = &k_up_head[d * kv_lora_rank..(d + 1) * kv_lora_rank];
            for (r, slot) in dst.iter_mut().enumerate() {
                *slot += q_val * row[r];
            }
        }
    }

    let mut out_latent = vec![0.0_f32; n_heads * kv_lora_rank];
    #[expect(
        clippy::cast_precision_loss,
        reason = "head dim sums fit comfortably in f32"
    )]
    let scale = 1.0_f32 / ((qk_nope_head_dim + rope_head_dim) as f32).sqrt();
    mla_absorbed_attention(
        &mut out_latent,
        &q_absorbed,
        q_rotary,
        kv_latent_cache,
        n_heads,
        kv_lora_rank,
        rope_head_dim,
        seq_len,
        scale,
    )?;

    out_heads.fill(0.0);
    for h in 0..n_heads {
        let lat_h = &out_latent[h * kv_lora_rank..(h + 1) * kv_lora_rank];
        let v_up_head =
            &v_up_proj[h * v_head_dim * kv_lora_rank..(h + 1) * v_head_dim * kv_lora_rank];
        let dst_h = &mut out_heads[h * v_head_dim..(h + 1) * v_head_dim];
        for (v_idx, dst) in dst_h.iter_mut().enumerate() {
            let row = &v_up_head[v_idx * kv_lora_rank..(v_idx + 1) * kv_lora_rank];
            let mut acc = 0.0_f32;
            for (&w, &lat) in row.iter().zip(lat_h.iter()) {
                acc += w * lat;
            }
            *dst = acc;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "MLA query projection supports optional LoRA down/up projections and split rope tensors"
)]
fn project_mla_queries_batch(
    arch: &str,
    recipe: &DeepSeek2Recipe,
    layer: usize,
    m: usize,
    norm_chunk: &[f32],
    mla_cache: &CachedMlaLayer,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<(Vec<f32>, Vec<f32>), K3Error> {
    let n_heads = recipe.n_heads;
    let d_nope = recipe.mla.qk_nope_head_dim;
    let d_r = even_head_dim(recipe.mla.qk_rope_head_dim);
    let q_a_name = format!("blk.{layer}.attn_q_a.weight");
    let hf_q_a_name = format!("model.layers.{layer}.self_attn.q_a_proj.weight");
    let has_q_a = weights.contains_tensor(&q_a_name) || weights.contains_tensor(&hf_q_a_name);
    let use_q_lora = recipe.mla.q_lora_rank.is_some_and(|rank| rank > 0) || has_q_a;

    if use_q_lora && has_q_a {
        let lora_down_view = resolve_tensor(weights, &q_a_name, &[&hf_q_a_name])?;
        let lora_up_view = resolve_tensor(
            weights,
            &format!("blk.{layer}.attn_q_b.weight"),
            &[&format!("model.layers.{layer}.self_attn.q_b_proj.weight")],
        )?;
        ensure_quant_supported(arch, &lora_down_view)?;
        ensure_quant_supported(arch, &lora_up_view)?;
        let q_rank = recipe
            .mla
            .q_lora_rank
            .filter(|&rank| rank > 0)
            .unwrap_or_else(|| lora_down_view.num_elements() / recipe.hidden_dim.max(1));
        let q_norm_w = mla_cache.q_a_norm.as_deref().ok_or_else(|| {
            bounds_err(
                &format!("blk.{layer}.attn_q_a_norm.weight"),
                0,
                0,
                0,
                "missing cached attn_q_a_norm.weight",
            )
        })?;
        let mut q_latent = vec![0.0_f32; m * q_rank];
        matmul_prequant_any(&mut q_latent, &lora_down_view, norm_chunk, prequant, m)?;
        let mut q_normed = vec![0.0_f32; m * q_rank];
        norm_rows(&mut q_normed, &q_latent, q_norm_w, q_rank, recipe.rms_eps)?;
        prequant.begin_batch(m, q_rank);
        let q_full_dim = n_heads * (d_nope + d_r);
        let mut q_full = vec![0.0_f32; m * q_full_dim];
        matmul_prequant_any(&mut q_full, &lora_up_view, &q_normed, prequant, m)?;
        let mut q_nope = Vec::with_capacity(m * n_heads * d_nope);
        let mut q_rotary = Vec::with_capacity(m * n_heads * d_r);
        for head in q_full.chunks_exact(d_nope + d_r) {
            q_nope.extend_from_slice(&head[..d_nope]);
            q_rotary.extend_from_slice(&head[d_nope..]);
        }
        return Ok((q_nope, q_rotary));
    }

    let q_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_q.weight"),
        &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
    )?;
    ensure_quant_supported(arch, &q_view)?;
    let q_rope_name = format!("blk.{layer}.attn_q_rope.weight");
    if weights.contains_tensor(&q_rope_name) {
        let rotary_view = resolve_tensor(weights, &q_rope_name, &[])?;
        ensure_quant_supported(arch, &rotary_view)?;
        let mut q_nope = vec![0.0_f32; m * n_heads * d_nope];
        let mut q_rotary = vec![0.0_f32; m * n_heads * d_r];
        matmul_prequant_any(&mut q_nope, &q_view, norm_chunk, prequant, m)?;
        matmul_prequant_any(&mut q_rotary, &rotary_view, norm_chunk, prequant, m)?;
        return Ok((q_nope, q_rotary));
    }

    let q_full_dim = n_heads * (d_nope + d_r);
    let mut q_full = vec![0.0_f32; m * q_full_dim];
    matmul_prequant_any(&mut q_full, &q_view, norm_chunk, prequant, m)?;
    let mut q_nope = Vec::with_capacity(m * n_heads * d_nope);
    let mut q_rotary = Vec::with_capacity(m * n_heads * d_r);
    for head in q_full.chunks_exact(d_nope + d_r) {
        q_nope.extend_from_slice(&head[..d_nope]);
        q_rotary.extend_from_slice(&head[d_nope..]);
    }
    Ok((q_nope, q_rotary))
}

#[expect(
    clippy::too_many_arguments,
    reason = "MLA KV latent projection needs recipe dims, batch bounds, cache, scratch, and weights"
)]
fn project_mla_kv_latent_batch(
    arch: &str,
    recipe: &DeepSeek2Recipe,
    layer: usize,
    m: usize,
    start_pos: usize,
    norm_chunk: &[f32],
    mla_cache: &CachedMlaLayer,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<(Vec<f32>, Vec<f32>), K3Error> {
    let d_c = recipe.mla.kv_lora_rank;
    let d_r = even_head_dim(recipe.mla.qk_rope_head_dim);
    let latent_dim = d_c + d_r;
    let kv_a_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_kv_a_mqa.weight"),
        &[&format!(
            "model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight"
        )],
    )?;
    ensure_quant_supported(arch, &kv_a_view)?;
    let mut kv_compressed = vec![0.0_f32; m * latent_dim];
    matmul_prequant_any(&mut kv_compressed, &kv_a_view, norm_chunk, prequant, m)?;

    let mut c_kv_raw = vec![0.0_f32; m * d_c];
    let mut k_rope = vec![0.0_f32; m * d_r];
    for t in 0..m {
        let row = &kv_compressed[t * latent_dim..(t + 1) * latent_dim];
        c_kv_raw[t * d_c..(t + 1) * d_c].copy_from_slice(&row[..d_c]);
        k_rope[t * d_r..(t + 1) * d_r].copy_from_slice(&row[d_c..latent_dim]);
    }
    let mut c_kv = vec![0.0_f32; m * d_c];
    norm_rows(
        &mut c_kv,
        &c_kv_raw,
        &mla_cache.kv_a_norm,
        d_c,
        recipe.rms_eps,
    )?;
    let rope_seq = (start_pos + m).max(start_pos + 1);
    apply_rope_batch(&mut k_rope, 1, d_r, start_pos, rope_seq, recipe.rope_theta)?;
    Ok((c_kv, k_rope))
}

#[expect(
    clippy::too_many_arguments,
    reason = "sequential KV ring write + absorbed MLA call across chunk tokens"
)]
fn run_mla_batch_token_loop(
    recipe: &DeepSeek2Recipe,
    start_pos: usize,
    m: usize,
    c_kv: &[f32],
    k_rope: &[f32],
    q_nope: &[f32],
    q_rotary: &[f32],
    mla_cache: &CachedMlaLayer,
    layer_kv: &mut [f32],
) -> Result<Vec<f32>, K3Error> {
    let n_heads = recipe.n_heads;
    let d_c = recipe.mla.kv_lora_rank;
    let d_r = even_head_dim(recipe.mla.qk_rope_head_dim);
    let d_nope = recipe.mla.qk_nope_head_dim;
    let d_v = recipe.mla.v_head_dim;
    let latent_dim = d_c + d_r;
    let capacity_slots = layer_kv.len() / latent_dim;
    let mut attn_heads_all = vec![0.0_f32; m * n_heads * d_v];

    for t in 0..m {
        let pos = start_pos + t;
        let slot = pos % capacity_slots;
        let active_len = (pos + 1).min(capacity_slots);
        let slot_slice = &mut layer_kv[slot * latent_dim..(slot + 1) * latent_dim];
        slot_slice[..d_c].copy_from_slice(&c_kv[t * d_c..(t + 1) * d_c]);
        slot_slice[d_c..].copy_from_slice(&k_rope[t * d_r..(t + 1) * d_r]);
        run_mla_absorbed_attention(
            &mut attn_heads_all[t * n_heads * d_v..(t + 1) * n_heads * d_v],
            &q_nope[t * n_heads * d_nope..(t + 1) * n_heads * d_nope],
            &q_rotary[t * n_heads * d_r..(t + 1) * n_heads * d_r],
            &layer_kv[..active_len * latent_dim],
            &mla_cache.k_up_proj,
            &mla_cache.v_up_proj,
            n_heads,
            d_c,
            d_nope,
            d_r,
            d_v,
            active_len,
        )?;
    }
    Ok(attn_heads_all)
}

#[expect(
    clippy::too_many_arguments,
    reason = "MLA KV+Q projection + RoPE + absorbed attention helper"
)]
fn run_mla_projected_attention(
    arch: &str,
    recipe: &DeepSeek2Recipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    mla_cache: &CachedMlaLayer,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<Vec<f32>, K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let n_heads = recipe.n_heads;
    let d_r = even_head_dim(recipe.mla.qk_rope_head_dim);
    bs.prequant.begin_batch(m, hidden_dim);
    let (c_kv, k_rope) = project_mla_kv_latent_batch(
        arch,
        recipe,
        layer,
        m,
        start_pos,
        &bs.norm[..m * hidden_dim],
        mla_cache,
        &mut bs.prequant,
        weights,
    )?;
    let (q_nope, mut q_rotary) = project_mla_queries_batch(
        arch,
        recipe,
        layer,
        m,
        &bs.norm[..m * hidden_dim],
        mla_cache,
        &mut bs.prequant,
        weights,
    )?;
    let rope_seq = (start_pos + m).max(start_pos + 1);
    apply_rope_batch(
        &mut q_rotary,
        n_heads,
        d_r,
        start_pos,
        rope_seq,
        recipe.rope_theta,
    )?;
    run_mla_batch_token_loop(
        recipe, start_pos, m, &c_kv, &k_rope, &q_nope, &q_rotary, mla_cache, layer_kv,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched MLA sublayer projects KV+Q with shared input quantization and runs absorbed attention"
)]
pub(crate) fn run_deepseek2_mla_sublayer_batch(
    arch: &str,
    recipe: &DeepSeek2Recipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let n_heads = recipe.n_heads;
    let d_c = recipe.mla.kv_lora_rank;
    let d_r = even_head_dim(recipe.mla.qk_rope_head_dim);
    let d_v = recipe.mla.v_head_dim;
    let latent_dim = d_c + d_r;

    if layer_kv.len() < latent_dim {
        return Err(bounds_err(
            "mla_kv_cache",
            0,
            latent_dim.saturating_mul(size_of::<f32>()),
            size_of_val(layer_kv),
            format!(
                "{arch} layer KV cache length {} < latent_dim {latent_dim}",
                layer_kv.len()
            ),
        ));
    }

    let mla_cache = layer_cache.mla.as_ref().ok_or_else(|| {
        bounds_err(
            "mla_cache",
            0,
            0,
            0,
            format!("missing cached {arch} MLA layer tensors"),
        )
    })?;
    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        recipe.rms_eps,
    )?;

    let attn_heads_all = run_mla_projected_attention(
        arch, recipe, layer, start_pos, m, mla_cache, bs, layer_kv, weights,
    )?;

    let o_view = resolve_tensor(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
    )?;
    ensure_quant_supported(arch, &o_view)?;
    bs.prequant.begin_batch(m, n_heads * d_v);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &o_view,
        &attn_heads_all,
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

fn validate_deepseek2_spec(recipe: &DeepSeek2Recipe) -> Result<(), K3Error> {
    if recipe.num_layers == 0
        || recipe.hidden_dim == 0
        || recipe.n_heads == 0
        || recipe.mla.kv_lora_rank == 0
        || recipe.mla.qk_nope_head_dim == 0
        || recipe.mla.qk_rope_head_dim < 2
        || recipe.mla.v_head_dim == 0
        || !recipe.rms_eps.is_finite()
        || recipe.rms_eps <= 0.0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "deepseek2".to_owned(),
            reason: "DeepSeek2Recipe contains zero or non-finite geometry parameters".to_owned(),
        });
    }
    Ok(())
}

fn deepseek2_cache_spec(recipe: &DeepSeek2Recipe) -> QwenCacheSpec {
    QwenCacheSpec {
        arch: "deepseek2",
        num_layers: recipe.num_layers,
        hidden_dim: recipe.hidden_dim,
        n_heads_q: recipe.n_heads,
        n_heads_kv: recipe.n_heads,
        head_dim: recipe.mla.qk_nope_head_dim + recipe.mla.qk_rope_head_dim,
        use_qkv_bias: false,
        use_qk_norm: false,
        qwen35_full_interval: None,
        num_experts: Some(recipe.num_experts),
        mla: Some(MlaCacheDims::from_config(recipe.n_heads, &recipe.mla)),
    }
}

fn deepseek2_scratch_spec(recipe: &DeepSeek2Recipe) -> DenseAttnLayerSpec {
    DenseAttnLayerSpec {
        hidden_dim: recipe.hidden_dim,
        ffn_dim: recipe.ffn_dim,
        n_heads_q: recipe.n_heads,
        n_heads_kv: recipe.n_heads,
        head_dim: recipe.mla.qk_nope_head_dim + recipe.mla.qk_rope_head_dim,
        rms_eps: recipe.rms_eps,
        rope_theta: recipe.rope_theta,
        use_qkv_bias: false,
        use_qk_norm: false,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "chunk runner passes recipe, batch bounds, caches, scratch buffers, and weights"
)]
fn run_deepseek2_batched_chunk(
    recipe: &DeepSeek2Recipe,
    start_pos: usize,
    chunk_len: usize,
    cache: &QwenModelCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let layers = recipe.num_layers;
    let spec = deepseek2_scratch_spec(recipe);
    let layer_stride = kv_cache.len() / layers.max(1);
    let moe_cfg = Some(MoeLayerConfig {
        num_experts: recipe.num_experts,
        top_k: recipe.num_experts_per_tok,
        expert_ffn_dim: recipe.expert_ffn_dim,
        use_shared: recipe.num_shared_experts > 0,
    });

    for layer in 0..layers {
        let layer_cache = &cache.layers[layer];
        if layer_cache.is_mtp {
            continue;
        }
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        run_deepseek2_mla_sublayer_batch(
            "deepseek2",
            recipe,
            layer,
            start_pos,
            chunk_len,
            layer_cache,
            bs,
            layer_kv,
            weights,
        )?;

        let gating = if layer_cache.exp_probs_bias.is_some() {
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

impl ArchRecipe for DeepSeek2Recipe {
    fn architecture_id(&self) -> &'static str {
        "deepseek2"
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
        validate_deepseek2_spec(self)?;
        let hidden_dim = self.hidden_dim;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        let bounds = validate_prefill_bounds(ctx, "deepseek2", hidden_dim)?;
        let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
        let start_pos = bounds.start_pos;
        let total_new = num_soft + prompt.len();

        let cache = get_or_build_model_cache(deepseek2_cache_spec(self), weights)?;
        let max_chunk = total_new.clamp(1, PREFILL_CHUNK_TOKENS);
        let mut bs = QwenBatchScratch::new(deepseek2_scratch_spec(self), max_chunk);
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
            run_deepseek2_batched_chunk(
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
        validate_deepseek2_spec(self)?;
        let tok = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "deepseek2".to_owned(),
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
        let cache = get_or_build_model_cache(deepseek2_cache_spec(self), weights)?;
        with_qwen_batch_scratch(deepseek2_scratch_spec(self), 1, |bs| {
            with_moe_scratch(
                self.hidden_dim,
                self.expert_ffn_dim,
                self.num_experts,
                |moe_scratch| {
                    embed_token_into(tok, &mut bs.hidden[..self.hidden_dim], weights)?;
                    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
                    run_deepseek2_batched_chunk(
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
