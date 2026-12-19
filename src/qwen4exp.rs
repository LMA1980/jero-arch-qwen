//! `Qwen4-Exp` (`qwen4exp`) Hyper-Connections + sigmoid-gated `Gated-DeltaNet` + `QSA`
//! full-attention (`KV` layer sharing + optional lightning indexer) + optional `PLE` n-gram
//! conv + dense/`MoE` execution recipe.

use std::sync::{Arc, Mutex, OnceLock, RwLock};

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};

use crate::cache::{CachedDeltaNetLayer, CachedMoeLayer, build_cached_moe_layer};
use crate::common::{
    DenseAttnLayerSpec, PREFILL_CHUNK_TOKENS, PrefillInput, QwenBatchScratch,
    apply_per_head_rmsnorm_into, apply_rope_batch, bounds_err, embed_prefill_chunk,
    embed_token_into, ensure_quant_supported, even_head_dim, is_supported_quant,
    matmul_prequant_any, norm_rows, project_lm_head_prequant, read_required_1d_f32,
    read_required_matrix_f32, resolve_checked_2d, resolve_tensor, run_gqa_causal_batched,
    sigmoid_f32, validate_prefill_bounds, with_qwen_batch_scratch,
};
use crate::kernels_compat::{PreQuantBuffers, dot_product_f32, rmsnorm, silu_scalar, swiglu};
use crate::qwen3_moe::{
    MoeGatingFunc, MoeLayerConfig, MoeOptions, MoeScratch, run_batched_moe_ffn_cached,
    with_moe_scratch,
};
use crate::qwen35::{DeltaNetZGate, run_gguf_deltanet_prenormed_batch};

const MAX_CACHED_MODELS: usize = 8;

/// `Qwen4-Exp` (`qwen4exp`) experimental architecture recipe.
#[derive(Debug, Clone)]
pub struct Qwen4ExpRecipe {
    /// Transformer block layer count.
    pub num_layers: usize,
    /// Model embedding and hidden dimension per stream.
    pub hidden_dim: usize,
    /// Dense FFN intermediate dimension (used when `num_experts == 0` or dense fallback).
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
    /// Interval at which `QSA` full-attention layers appear (`4` => 3 linear + 1 full attention).
    pub full_attention_interval: usize,
    /// Hyper-Connections residual stream multiplicity (`hc`, >= 1).
    pub hc_mult: usize,
    /// Hyper-Connections low-rank bottleneck dimension.
    pub hc_low_rank: usize,
    /// Total routed expert count (`0` disables `MoE` for dense FFN layers).
    pub num_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts on `MoE` layers.
    pub num_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Multiplier applied to routed expert weights (`1.0` default).
    pub expert_weights_scale: f32,
    /// Whether top-`k` router weights are normalized to unit sum.
    pub expert_weights_norm: bool,
    /// Optional per-layer `KV` sharing target (`kv_layer_idx[l] < l` reuses source layer's KV cache).
    pub kv_layer_idx: Vec<usize>,
    /// Lightning indexer head count (`0` disables indexer selection -> dense `QSA`).
    pub indexer_n_head: usize,
    /// Lightning indexer head dimension.
    pub indexer_head_size: usize,
    /// Number of top keys/blocks selected by lightning indexer.
    pub indexer_top_k: usize,
    /// Compression pool ratio per indexer block (`1` = unpooled).
    pub indexer_kpool: usize,
    /// Per-layer embedding (`PLE`) head dimension (`0` disables `PLE`).
    pub ple_head_dim: usize,
    /// Number of `PLE` hash heads.
    pub ple_n_heads: usize,
    /// Causal dilated conv kernel size for `PLE`.
    pub ple_conv_kernel: usize,
    /// N-gram window / dilation factor for `PLE`.
    pub ple_ngram_size: usize,
    /// Multipliers used by n-gram XOR hashing for `PLE`.
    pub ple_layer_multipliers: Vec<u64>,
    /// Row offsets in `per_layer_token_embd` per `PLE` head.
    pub ple_head_offsets: Vec<usize>,
    /// Vocabulary modulus per `PLE` head.
    pub ple_head_vocab_sizes: Vec<usize>,
    /// End-of-sequence token ID used to reset n-gram context boundaries.
    pub eos_token_id: u32,
}

impl Default for Qwen4ExpRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen4ExpRecipe {
    /// Creates a baseline `qwen4exp` recipe.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 24,
            hidden_dim: 2048,
            ffn_dim: 5632,
            n_heads_q: 16,
            n_heads_kv: 2,
            head_dim: 128,
            vocab_size: 151_936,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            full_attention_interval: 4,
            hc_mult: 4,
            hc_low_rank: 32,
            num_experts: 64,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            expert_ffn_dim: 512,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            kv_layer_idx: Vec::new(),
            indexer_n_head: 0,
            indexer_head_size: 64,
            indexer_top_k: 64,
            indexer_kpool: 1,
            ple_head_dim: 0,
            ple_n_heads: 0,
            ple_conv_kernel: 2,
            ple_ngram_size: 2,
            ple_layer_multipliers: Vec::new(),
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            eos_token_id: 151_645,
        }
    }

    /// Returns `true` when `layer_idx` runs `QSA` full attention instead of linear `DeltaNet`.
    #[must_use]
    pub const fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        let interval = if self.full_attention_interval == 0 {
            4
        } else {
            self.full_attention_interval
        };
        (layer_idx + 1) % interval == 0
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Qwen4ExpCacheKey {
    weights_ptr: usize,
    tensor_count: usize,
    total_weight_bytes: usize,
    num_layers: usize,
    hidden_dim: usize,
    hc_mult: usize,
    num_experts: usize,
    ple_conv_kernel: usize,
}

#[derive(Debug)]
struct Qwen4ExpLayerCache {
    is_mtp: bool,
    hc_attn_norm: Option<Arc<[f32]>>,
    hc_ffn_norm: Option<Arc<[f32]>>,
    fallback_attn_norm: Option<Arc<[f32]>>,
    fallback_ffn_norm: Option<Arc<[f32]>>,
    q_norm: Option<Arc<[f32]>>,
    k_norm: Option<Arc<[f32]>>,
    idx_query_norm: Option<Arc<[f32]>>,
    idx_key_norm: Option<Arc<[f32]>>,
    ple_norm_key: Option<Arc<[f32]>>,
    ple_norm_query: Option<Arc<[f32]>>,
    ple_norm_conv: Option<Arc<[f32]>>,
    ple_conv1d: Option<Arc<[f32]>>,
    ple_conv_kernel: usize,
    exp_probs_bias: Option<Arc<[f32]>>,
    shexp_gate: Option<Arc<[f32]>>,
    deltanet: Option<CachedDeltaNetLayer>,
    moe: Option<CachedMoeLayer>,
}

#[derive(Debug)]
struct Qwen4ExpModelCache {
    output_hc_norm: Option<Arc<[f32]>>,
    fallback_output_norm: Option<Arc<[f32]>>,
    ple_scale: f32,
    layers: Vec<Qwen4ExpLayerCache>,
}

const MAX_QWEN4EXP_STATE_ENTRIES: usize = 32;
type Qwen4ExpModelCacheList = Vec<(Qwen4ExpCacheKey, Arc<Qwen4ExpModelCache>)>;
type Qwen4ExpRuntimeState = std::collections::VecDeque<((usize, usize), Vec<f32>)>;
type Qwen4ExpTokenHistory = std::collections::VecDeque<(usize, Vec<u32>)>;
type OptionalTensorVec = (Arc<[f32]>, usize);

static QWEN4EXP_MODEL_CACHE: OnceLock<RwLock<Qwen4ExpModelCacheList>> = OnceLock::new();

fn qwen4exp_cache_store() -> &'static RwLock<Qwen4ExpModelCacheList> {
    QWEN4EXP_MODEL_CACHE.get_or_init(|| RwLock::new(Vec::new()))
}

static PLE_IDX_STORE: OnceLock<Mutex<Qwen4ExpRuntimeState>> = OnceLock::new();
static PLE_TOK_STORE: OnceLock<Mutex<Qwen4ExpTokenHistory>> = OnceLock::new();

fn runtime_state_store() -> &'static Mutex<Qwen4ExpRuntimeState> {
    PLE_IDX_STORE.get_or_init(|| Mutex::new(std::collections::VecDeque::new()))
}

fn token_history_store() -> &'static Mutex<Qwen4ExpTokenHistory> {
    PLE_TOK_STORE.get_or_init(|| Mutex::new(std::collections::VecDeque::new()))
}

fn take_runtime_vec(key: (usize, usize), needed: usize, exact: bool, reset: bool) -> Vec<f32> {
    if key.0 == 0 {
        return vec![0.0_f32; needed];
    }
    let mut vec = if let Ok(mut guard) = runtime_state_store().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard
                .remove(pos)
                .map_or_else(|| vec![0.0_f32; needed], |(_, v)| v)
        } else {
            vec![0.0_f32; needed]
        }
    } else {
        vec![0.0_f32; needed]
    };
    if exact {
        if vec.len() != needed {
            vec.resize(needed, 0.0);
        }
    } else if vec.len() < needed {
        vec.resize(needed, 0.0);
    }
    if reset {
        vec.fill(0.0);
    }
    vec
}

fn store_runtime_vec(key: (usize, usize), vec: Vec<f32>) {
    if key.0 == 0 {
        return;
    }
    if let Ok(mut guard) = runtime_state_store().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard.remove(pos);
        }
        while guard.len() >= MAX_QWEN4EXP_STATE_ENTRIES * 8 {
            guard.pop_front();
        }
        guard.push_back((key, vec));
    }
}

fn update_token_history(kv_ptr_key: usize, start_pos: usize, tokens: &[u32]) -> Vec<u32> {
    if kv_ptr_key == 0 {
        return tokens.to_vec();
    }
    let mut hist = if let Ok(mut guard) = token_history_store().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == kv_ptr_key) {
            guard.remove(pos).map_or_else(Vec::new, |(_, v)| v)
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    if start_pos == 0 {
        hist.clear();
    } else if hist.len() > start_pos {
        hist.truncate(start_pos);
    } else if hist.len() < start_pos {
        hist.resize(start_pos, 0);
    }
    hist.extend_from_slice(tokens);
    let snapshot = hist.clone();
    if let Ok(mut guard) = token_history_store().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == kv_ptr_key) {
            guard.remove(pos);
        }
        while guard.len() >= MAX_QWEN4EXP_STATE_ENTRIES {
            guard.pop_front();
        }
        guard.push_back((kv_ptr_key, hist));
    }
    snapshot
}

fn read_opt_vec(
    weights: &dyn ModelWeights,
    name: &str,
    aliases: &[&str],
) -> Result<Option<OptionalTensorVec>, K3Error> {
    let found = weights.contains_tensor(name) || aliases.iter().any(|a| weights.contains_tensor(a));
    if !found {
        return Ok(None);
    }
    let view = resolve_tensor(weights, name, aliases)?;
    let shape = view.shape().to_vec();
    let total: usize = shape.iter().product();
    let data = read_required_matrix_f32(weights, name, aliases, total, "qwen4exp")?;
    let dim0 = shape.first().copied().unwrap_or(1);
    Ok(Some((Arc::from(data), dim0)))
}

fn build_qwen4exp_deltanet_cache(
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<Option<CachedDeltaNetLayer>, K3Error> {
    let a_name = format!("blk.{layer}.ssm_a");
    let a_alt = format!("blk.{layer}.ssm_a.weight");
    let Some((ssm_a, _)) = read_opt_vec(weights, &a_name, &[&a_alt])? else {
        return Ok(None);
    };
    let ssm_dt_bias = read_opt_vec(weights, &format!("blk.{layer}.ssm_dt.bias"), &[])?.map(|v| v.0);
    let ssm_norm =
        read_opt_vec(weights, &format!("blk.{layer}.ssm_norm.weight"), &[])?.map(|v| v.0);
    let conv_opt = read_opt_vec(weights, &format!("blk.{layer}.ssm_conv1d.weight"), &[])?;
    let (ssm_conv1d, ssm_conv1d_shape) = if let Some((c, _)) = conv_opt {
        let view = weights.tensor(&format!("blk.{layer}.ssm_conv1d.weight"))?;
        let s0 = view.shape().first().copied().unwrap_or(1);
        let s1 = view.shape().get(1).copied().unwrap_or(1);
        (Some(c), [s0, s1])
    } else {
        (None, [0, 0])
    };
    Ok(Some(CachedDeltaNetLayer::from_parts(
        layer,
        weights,
        ssm_a,
        ssm_dt_bias,
        ssm_norm,
        ssm_conv1d,
        ssm_conv1d_shape,
    )))
}

fn build_qwen4exp_layer_cache(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<Qwen4ExpLayerCache, K3Error> {
    let is_mtp = weights.contains_tensor(&format!("blk.{layer}.nextn.eh_proj.weight"))
        || weights.contains_tensor(&format!("blk.{layer}.nextn.enorm.weight"));
    if is_mtp {
        return Ok(Qwen4ExpLayerCache {
            is_mtp: true,
            hc_attn_norm: None,
            hc_ffn_norm: None,
            fallback_attn_norm: None,
            fallback_ffn_norm: None,
            q_norm: None,
            k_norm: None,
            idx_query_norm: None,
            idx_key_norm: None,
            ple_norm_key: None,
            ple_norm_query: None,
            ple_norm_conv: None,
            ple_conv1d: None,
            ple_conv_kernel: 0,
            exp_probs_bias: None,
            shexp_gate: None,
            deltanet: None,
            moe: None,
        });
    }
    let hc_attn_norm =
        read_opt_vec(weights, &format!("blk.{layer}.hc_attn_norm.weight"), &[])?.map(|v| v.0);
    let fallback_attn_norm =
        read_opt_vec(weights, &format!("blk.{layer}.attn_norm.weight"), &[])?.map(|v| v.0);

    let hc_ffn_norm =
        read_opt_vec(weights, &format!("blk.{layer}.hc_ffn_norm.weight"), &[])?.map(|v| v.0);
    let fallback_ffn_norm = read_opt_vec(
        weights,
        &format!("blk.{layer}.ffn_norm.weight"),
        &[&format!("blk.{layer}.post_attention_norm.weight")],
    )?
    .map(|v| v.0);
    let q_norm =
        read_opt_vec(weights, &format!("blk.{layer}.attn_q_norm.weight"), &[])?.map(|v| v.0);
    let k_norm =
        read_opt_vec(weights, &format!("blk.{layer}.attn_k_norm.weight"), &[])?.map(|v| v.0);
    let idx_query_norm =
        read_opt_vec(weights, &format!("blk.{layer}.index_q_norm.weight"), &[])?.map(|v| v.0);
    let idx_key_norm =
        read_opt_vec(weights, &format!("blk.{layer}.index_k_norm.weight"), &[])?.map(|v| v.0);
    let ple_norm_key =
        read_opt_vec(weights, &format!("blk.{layer}.ple_norm_key.weight"), &[])?.map(|v| v.0);
    let ple_norm_query =
        read_opt_vec(weights, &format!("blk.{layer}.ple_norm_query.weight"), &[])?.map(|v| v.0);
    let ple_norm_conv =
        read_opt_vec(weights, &format!("blk.{layer}.ple_norm_conv.weight"), &[])?.map(|v| v.0);
    let ple_conv = read_opt_vec(weights, &format!("blk.{layer}.ple_conv1d.weight"), &[])?;
    let (ple_conv1d, ple_conv_kernel) = match ple_conv {
        Some((w, k0)) => (Some(w), k0.min(recipe.ple_conv_kernel.max(1))),
        None => (None, recipe.ple_conv_kernel.max(1)),
    };
    let exp_probs_bias =
        read_opt_vec(weights, &format!("blk.{layer}.exp_probs_b.bias"), &[])?.map(|v| v.0);
    let shexp_gate = read_opt_vec(
        weights,
        &format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
        &[],
    )?
    .map(|v| v.0);
    let deltanet = build_qwen4exp_deltanet_cache(layer, weights)?;
    let moe = (recipe.num_experts > 0)
        .then(|| build_cached_moe_layer(layer, recipe.num_experts, weights));

    Ok(Qwen4ExpLayerCache {
        is_mtp: false,
        hc_attn_norm,
        hc_ffn_norm,
        fallback_attn_norm,
        fallback_ffn_norm,
        q_norm,
        k_norm,
        idx_query_norm,
        idx_key_norm,
        ple_norm_key,
        ple_norm_query,
        ple_norm_conv,
        ple_conv1d,
        ple_conv_kernel,
        exp_probs_bias,
        shexp_gate,
        deltanet,
        moe,
    })
}

fn get_or_build_qwen4exp_cache(
    recipe: &Qwen4ExpRecipe,
    weights: &dyn ModelWeights,
) -> Result<Arc<Qwen4ExpModelCache>, K3Error> {
    let key = Qwen4ExpCacheKey {
        weights_ptr: std::ptr::from_ref::<dyn ModelWeights>(weights).cast::<()>() as usize,
        tensor_count: weights.tensor_count(),
        total_weight_bytes: weights.total_weight_bytes(),
        num_layers: recipe.num_layers,
        hidden_dim: recipe.hidden_dim,
        hc_mult: recipe.hc_mult,
        num_experts: recipe.num_experts,
        ple_conv_kernel: recipe.ple_conv_kernel,
    };
    if let Ok(guard) = qwen4exp_cache_store().read()
        && let Some((_, cached)) = guard.iter().find(|(k, _)| *k == key)
    {
        return Ok(Arc::clone(cached));
    }

    let output_hc_norm = read_opt_vec(weights, "output_hc_norm.weight", &[])?.map(|v| v.0);
    let fallback_output_norm =
        read_opt_vec(weights, "output_norm.weight", &["model.norm.weight"])?.map(|v| v.0);
    let ple_scale = if weights.contains_tensor("per_layer_token_embd.scale") {
        read_required_1d_f32(weights, "per_layer_token_embd.scale", &[], 1, "qwen4exp")?[0]
    } else {
        1.0
    };
    let mut layers = Vec::with_capacity(recipe.num_layers);
    for l in 0..recipe.num_layers {
        layers.push(build_qwen4exp_layer_cache(recipe, l, weights)?);
    }
    let built = Arc::new(Qwen4ExpModelCache {
        output_hc_norm,
        fallback_output_norm,
        ple_scale,
        layers,
    });
    if let Ok(mut guard) = qwen4exp_cache_store().write() {
        if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
            return Ok(Arc::clone(existing));
        }
        if guard.len() >= MAX_CACHED_MODELS {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&built)));
    }
    Ok(built)
}

fn validate_qwen4exp_spec(recipe: &Qwen4ExpRecipe) -> Result<(), K3Error> {
    if recipe.num_layers == 0
        || recipe.hidden_dim == 0
        || recipe.n_heads_q == 0
        || recipe.n_heads_kv == 0
        || recipe.head_dim < 2
        || recipe.hc_mult == 0
        || !recipe.rms_eps.is_finite()
        || recipe.rms_eps <= 0.0
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen4exp".to_owned(),
            reason: "Qwen4ExpRecipe contains zero or non-finite geometry parameters".to_owned(),
        });
    }
    Ok(())
}

fn grouped_hc_rmsnorm(
    out: &mut [f32],
    res_hc: &[f32],
    norm_w: &[f32],
    m: usize,
    hc: usize,
    hidden_dim: usize,
    rms_eps: f32,
) -> Result<(), K3Error> {
    let hc_dim = hc * hidden_dim;
    for t in 0..m {
        for c in 0..hc {
            let off = t * hc_dim + c * hidden_dim;
            let w_slice = if norm_w.len() >= hc_dim {
                &norm_w[c * hidden_dim..(c + 1) * hidden_dim]
            } else if norm_w.len() >= hidden_dim {
                &norm_w[..hidden_dim]
            } else {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "hc_norm".to_owned(),
                    offset: 0,
                    byte_len: hidden_dim,
                    buffer_len: norm_w.len(),
                    reason: format!(
                        "grouped HC norm len {} < hidden_dim {hidden_dim}",
                        norm_w.len()
                    ),
                });
            };
            rmsnorm(
                &mut out[off..off + hidden_dim],
                &res_hc[off..off + hidden_dim],
                w_slice,
                rms_eps,
            )?;
        }
    }
    Ok(())
}

struct HcTensorNames<'a> {
    down_inject: &'a str,
    down: &'a str,
    up: &'a str,
    inject: &'a str,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Hyper-Connections mixer reduces hc streams to [m * hidden_dim] plus [m * hc] inject weights"
)]
fn run_hc_mix_batch(
    res_hc: &[f32],
    norm_w: &[f32],
    names: &HcTensorNames<'_>,
    m: usize,
    hc: usize,
    hidden_dim: usize,
    rms_eps: f32,
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<(Vec<f32>, Option<Vec<f32>>), K3Error> {
    let hc_dim = hc * hidden_dim;
    let mut xn = vec![0.0_f32; m * hc_dim];
    grouped_hc_rmsnorm(&mut xn, res_hc, norm_w, m, hc, hidden_dim, rms_eps)?;

    prequant.begin_batch(m, hc_dim);
    #[expect(clippy::cast_precision_loss, reason = "hc_mult is small integer")]
    let inv_hc = 1.0_f32 / (hc as f32);

    let up_view = resolve_tensor(weights, names.up, &[])?;
    ensure_quant_supported("qwen4exp", &up_view)?;
    let hc_lr = up_view.num_elements() / hc_dim.max(1);

    let mut lo = vec![0.0_f32; m * hc_lr];
    let mut inject_out: Option<Vec<f32>> = None;

    if weights.contains_tensor(names.down_inject) {
        let di_view = resolve_checked_2d(
            weights,
            names.down_inject,
            &[],
            hc_dim,
            hc_lr + hc,
            "qwen4exp",
        )?;
        let mut combined = vec![0.0_f32; m * (hc_lr + hc)];
        matmul_prequant_any(&mut combined, &di_view, &xn, prequant, m)?;
        let mut inject = vec![0.0_f32; m * hc];
        for t in 0..m {
            let row = &combined[t * (hc_lr + hc)..(t + 1) * (hc_lr + hc)];
            for (dst, &v) in lo[t * hc_lr..(t + 1) * hc_lr]
                .iter_mut()
                .zip(row[..hc_lr].iter())
            {
                *dst = silu_scalar(v * inv_hc);
            }
            for (dst, &v) in inject[t * hc..(t + 1) * hc]
                .iter_mut()
                .zip(row[hc_lr..].iter())
            {
                *dst = v * inv_hc;
            }
        }
        inject_out = Some(inject);
    } else {
        let down_view = resolve_checked_2d(weights, names.down, &[], hc_dim, hc_lr, "qwen4exp")?;
        matmul_prequant_any(&mut lo, &down_view, &xn, prequant, m)?;
        for v in &mut lo {
            *v = silu_scalar(*v * inv_hc);
        }
        if !names.inject.is_empty() && weights.contains_tensor(names.inject) {
            let inj_view = resolve_checked_2d(weights, names.inject, &[], hc_dim, hc, "qwen4exp")?;
            let mut inj = vec![0.0_f32; m * hc];
            matmul_prequant_any(&mut inj, &inj_view, &xn, prequant, m)?;
            for v in &mut inj {
                *v *= inv_hc;
            }
            inject_out = Some(inj);
        }
    }

    prequant.begin_batch(m, hc_lr);
    let mut gate = vec![0.0_f32; m * hc_dim];
    matmul_prequant_any(&mut gate, &up_view, &lo, prequant, m)?;

    let mut mixed = vec![0.0_f32; m * hidden_dim];
    for t in 0..m {
        let dst = &mut mixed[t * hidden_dim..(t + 1) * hidden_dim];
        for c in 0..hc {
            let off = t * hc_dim + c * hidden_dim;
            for ((d, &xv), &gv) in dst
                .iter_mut()
                .zip(xn[off..off + hidden_dim].iter())
                .zip(gate[off..off + hidden_dim].iter())
            {
                *d += xv * sigmoid_f32(gv);
            }
        }
        for d in dst {
            *d *= inv_hc;
        }
    }
    Ok((mixed, inject_out))
}

fn apply_hc_combine(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: Option<&[f32]>,
    m: usize,
    hc: usize,
    hidden_dim: usize,
) {
    let hc_dim = hc * hidden_dim;
    for t in 0..m {
        let src = &block_out[t * hidden_dim..(t + 1) * hidden_dim];
        for c in 0..hc {
            let w = inject.map_or(1.0_f32, |inj| 2.0_f32 * sigmoid_f32(inj[t * hc + c]));
            let dst = &mut res_hc[t * hc_dim + c * hidden_dim..t * hc_dim + (c + 1) * hidden_dim];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += w * s;
            }
        }
    }
}

fn gather_ple_embeddings(
    recipe: &Qwen4ExpRecipe,
    cache: &Qwen4ExpModelCache,
    prompt_tokens: Option<&[u32]>,
    decode_token: Option<u32>,
    offset: usize,
    m: usize,
    weights: &dyn ModelWeights,
) -> Result<Vec<f32>, K3Error> {
    let ple_view = resolve_tensor(weights, "per_layer_token_embd.weight", &[])?;
    let head_dim = recipe.ple_head_dim;
    let n_heads = recipe.ple_n_heads;
    let emb_dim = head_dim * n_heads;
    let ple_rows = ple_view.shape().get(1).copied().unwrap_or(1).max(1);
    let mut out = vec![0.0_f32; m * emb_dim];

    let has_hash_params = recipe.ple_layer_multipliers.len() >= recipe.ple_ngram_size
        && recipe.ple_head_offsets.len() >= n_heads
        && recipe.ple_head_vocab_sizes.len() >= n_heads
        && recipe.ple_ngram_size >= 2;

    for t in 0..m {
        let cur_tok = if let Some(toks) = prompt_tokens {
            toks.get(offset + t).copied().unwrap_or(recipe.eos_token_id)
        } else {
            decode_token.unwrap_or(recipe.eos_token_id)
        };
        for h_idx in 0..n_heads {
            let row_idx = if has_hash_params {
                let per_gram = (n_heads / (recipe.ple_ngram_size - 1)).max(1);
                let gram_n = 2 + (h_idx / per_gram).min(recipe.ple_ngram_size - 2);
                let mut mixed = u64::from(cur_tok).wrapping_mul(recipe.ple_layer_multipliers[0]);
                let mut cut = false;
                for s in 1..gram_n {
                    let prev_tok = if let Some(toks) = prompt_tokens
                        && offset + t >= s
                    {
                        toks[offset + t - s]
                    } else {
                        cut = true;
                        recipe.eos_token_id
                    };
                    if prev_tok == recipe.eos_token_id {
                        cut = true;
                    }
                    let used = if cut { recipe.eos_token_id } else { prev_tok };
                    mixed ^= u64::from(used).wrapping_mul(recipe.ple_layer_multipliers[s]);
                }
                let vocab = recipe.ple_head_vocab_sizes[h_idx].max(1) as u64;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "modulo ple_head_vocab_sizes[h_idx] fits cleanly within usize"
                )]
                let bucket = (mixed % vocab) as usize;
                (bucket + recipe.ple_head_offsets[h_idx]) % ple_rows
            } else {
                (usize::try_from(cur_tok).unwrap_or(0) + h_idx) % ple_rows
            };
            let dst =
                &mut out[t * emb_dim + h_idx * head_dim..t * emb_dim + (h_idx + 1) * head_dim];
            crate::kernels_compat::dequantize_row(&ple_view, row_idx, dst)?;
            if (cache.ple_scale - 1.0).abs() > f32::EPSILON {
                for v in dst {
                    *v *= cache.ple_scale;
                }
            }
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "causal dilated PLE conv1d updates layer rolling state in store"
)]
fn run_ple_dilated_conv(
    conv_w: &[f32],
    normalized: &[f32],
    m: usize,
    hc_dim: usize,
    kern: usize,
    dil: usize,
    start_pos: usize,
    layer: usize,
    kv_ptr_key: usize,
) -> Vec<f32> {
    let hist_len = kern.saturating_sub(1) * dil;
    let state_elems = hist_len * hc_dim;
    let key = (kv_ptr_key, 10_000 + layer);
    let mut hist = take_runtime_vec(key, state_elems, true, start_pos == 0);
    let needed_conv_w = hc_dim.saturating_mul(kern);
    let mut conv_out = vec![0.0_f32; m * hc_dim];
    if conv_w.len() >= needed_conv_w && kern > 0 {
        for t in 0..m {
            let row = &normalized[t * hc_dim..(t + 1) * hc_dim];
            for ch in 0..hc_dim {
                let mut acc = 0.0_f32;
                for k in 0..kern.saturating_sub(1) {
                    let lag_steps = (kern - 1 - k) * dil;
                    let slot = hist_len - lag_steps;
                    acc += conv_w[ch * kern + k] * hist[slot * hc_dim + ch];
                }
                acc += conv_w[ch * kern + (kern - 1)] * row[ch];
                conv_out[t * hc_dim + ch] = silu_scalar(acc);
            }
            if hist_len > 0 {
                if hist_len > 1 {
                    hist.copy_within(hc_dim..hist_len * hc_dim, 0);
                }
                hist[(hist_len - 1) * hc_dim..hist_len * hc_dim].copy_from_slice(row);
            }
        }
    }
    store_runtime_vec(key, hist);
    conv_out
}

#[expect(
    clippy::too_many_arguments,
    reason = "PLE n-gram conv layer injects gated per-layer embeddings into HC residual streams"
)]
fn run_qwen4exp_ple_layer(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    ple_emb: &[f32],
    res_hc: &mut [f32],
    prequant: &mut PreQuantBuffers,
    kv_ptr_key: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let key_name = format!("blk.{layer}.ple_key.weight");
    if recipe.ple_head_dim == 0 || recipe.ple_n_heads == 0 || !weights.contains_tensor(&key_name) {
        return Ok(());
    }
    let hidden_dim = recipe.hidden_dim;
    let hc = recipe.hc_mult;
    let hc_dim = hc * hidden_dim;
    let ple_dim = recipe.ple_head_dim * recipe.ple_n_heads;

    let key_w = resolve_checked_2d(weights, &key_name, &[], ple_dim, hc_dim, "qwen4exp")?;
    let val_w = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.ple_value.weight"),
        &[],
        ple_dim,
        hidden_dim,
        "qwen4exp",
    )?;
    prequant.begin_batch(m, ple_dim);
    let mut keys = vec![0.0_f32; m * hc_dim];
    let mut values = vec![0.0_f32; m * hidden_dim];
    matmul_prequant_any(&mut keys, &key_w, ple_emb, prequant, m)?;
    matmul_prequant_any(&mut values, &val_w, ple_emb, prequant, m)?;

    let (Some(nk), Some(nq), Some(nc)) = (
        &layer_cache.ple_norm_key,
        &layer_cache.ple_norm_query,
        &layer_cache.ple_norm_conv,
    ) else {
        return Ok(());
    };
    let mut k_norm = vec![0.0_f32; m * hc_dim];
    let mut q_norm = vec![0.0_f32; m * hc_dim];
    grouped_hc_rmsnorm(&mut k_norm, &keys, nk, m, hc, hidden_dim, recipe.rms_eps)?;
    grouped_hc_rmsnorm(&mut q_norm, res_hc, nq, m, hc, hidden_dim, recipe.rms_eps)?;

    #[expect(clippy::cast_precision_loss, reason = "hidden_dim fits cleanly in f32")]
    let inv_sqrt = 1.0_f32 / (hidden_dim as f32).sqrt();
    let mut gated = vec![0.0_f32; m * hc_dim];
    for t in 0..m {
        let val_t = &values[t * hidden_dim..(t + 1) * hidden_dim];
        for c in 0..hc {
            let off = t * hc_dim + c * hidden_dim;
            let s = dot_product_f32(
                &k_norm[off..off + hidden_dim],
                &q_norm[off..off + hidden_dim],
            ) * inv_sqrt;
            let gate = sigmoid_f32(s.signum() * s.abs().max(1e-6).sqrt());
            for (dst, &vv) in gated[off..off + hidden_dim].iter_mut().zip(val_t.iter()) {
                *dst = vv * gate;
            }
        }
    }

    let mut normalized = vec![0.0_f32; m * hc_dim];
    grouped_hc_rmsnorm(
        &mut normalized,
        &gated,
        nc,
        m,
        hc,
        hidden_dim,
        recipe.rms_eps,
    )?;

    let conv_out = layer_cache.ple_conv1d.as_deref().map_or_else(
        || vec![0.0_f32; m * hc_dim],
        |conv_w| {
            run_ple_dilated_conv(
                conv_w,
                &normalized,
                m,
                hc_dim,
                layer_cache.ple_conv_kernel.max(1),
                recipe.ple_ngram_size.max(1),
                start_pos,
                layer,
                kv_ptr_key,
            )
        },
    );

    for ((r, &g), &c) in res_hc.iter_mut().zip(gated.iter()).zip(conv_out.iter()) {
        *r += g + c;
    }
    Ok(())
}

fn attend_selected_positions_for_token(
    recipe: &Qwen4ExpRecipe,
    t: usize,
    positions: &[usize],
    kv_src_slice: &[f32],
    capacity_slots: usize,
    bs: &mut QwenBatchScratch,
) {
    let head_d_even = even_head_dim(recipe.head_dim);
    let q_dim = recipe.n_heads_q * head_d_even;
    let kv_dim = recipe.n_heads_kv * head_d_even;
    let slot_stride = 2 * kv_dim;
    let ratio = (recipe.n_heads_q / recipe.n_heads_kv).max(1);
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
    let attn_scale = 1.0_f32 / (head_d_even as f32).sqrt();

    for q_h in 0..recipe.n_heads_q {
        let kv_h = (q_h / ratio).min(recipe.n_heads_kv - 1);
        let qv = &bs.q[t * q_dim + q_h * head_d_even..t * q_dim + (q_h + 1) * head_d_even];
        let mut scores = Vec::with_capacity(positions.len());
        let mut max_s = f32::NEG_INFINITY;
        for &p in positions {
            let k_off = (p % capacity_slots) * slot_stride + kv_h * head_d_even;
            let s = dot_product_f32(qv, &kv_src_slice[k_off..k_off + head_d_even]) * attn_scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut sum_exp = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        let inv = if sum_exp > 0.0 && sum_exp.is_finite() {
            1.0 / sum_exp
        } else {
            0.0
        };
        let dst =
            &mut bs.attn_out[t * q_dim + q_h * head_d_even..t * q_dim + (q_h + 1) * head_d_even];
        dst.fill(0.0);
        for (&p, &w) in positions.iter().zip(scores.iter()) {
            let v_off = (p % capacity_slots) * slot_stride + kv_dim + kv_h * head_d_even;
            let prob = w * inv;
            for (d, &vv) in dst
                .iter_mut()
                .zip(kv_src_slice[v_off..v_off + head_d_even].iter())
            {
                *d += prob * vv;
            }
        }
    }
}

fn project_qsa_indexer_qk(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(Vec<f32>, Vec<f32>), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let idx_dim = recipe.indexer_head_size.max(2);
    let idx_h = recipe.indexer_n_head;
    let q_idx_w = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.index_q_proj.weight"),
        &[],
        hidden_dim,
        idx_h * idx_dim,
        "qwen4exp",
    )?;
    let k_idx_w = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.index_k_proj.weight"),
        &[],
        hidden_dim,
        idx_dim,
        "qwen4exp",
    )?;

    bs.prequant.begin_batch(m, hidden_dim);
    let mut q_idx = vec![0.0_f32; m * idx_h * idx_dim];
    let mut k_idx = vec![0.0_f32; m * idx_dim];
    matmul_prequant_any(
        &mut q_idx,
        &q_idx_w,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        m,
    )?;
    matmul_prequant_any(
        &mut k_idx,
        &k_idx_w,
        &bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        m,
    )?;

    let mut idx_tmp = vec![0.0_f32; idx_dim];
    if let Some(qn) = &layer_cache.idx_query_norm {
        apply_per_head_rmsnorm_into(&mut q_idx, idx_dim, qn, recipe.rms_eps, &mut idx_tmp)?;
    }
    if let Some(kn) = &layer_cache.idx_key_norm {
        apply_per_head_rmsnorm_into(&mut k_idx, idx_dim, kn, recipe.rms_eps, &mut idx_tmp)?;
    }
    let rope_seq = (start_pos + m).max(start_pos + 1);
    apply_rope_batch(
        &mut q_idx,
        idx_h,
        idx_dim,
        start_pos,
        rope_seq,
        recipe.rope_theta,
    )?;
    apply_rope_batch(
        &mut k_idx,
        1,
        idx_dim,
        start_pos,
        rope_seq,
        recipe.rope_theta,
    )?;
    Ok((q_idx, k_idx))
}

#[expect(
    clippy::too_many_arguments,
    reason = "QSA lightning-indexer sparse causal attention helper"
)]
fn run_qsa_indexed_attention(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    kv_src_slice: &[f32],
    kv_ptr_key: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let idx_dim = recipe.indexer_head_size.max(2);
    let idx_h = recipe.indexer_n_head;
    let rope_seq = (start_pos + m).max(start_pos + 1);
    let (q_idx, k_idx) =
        project_qsa_indexer_qk(recipe, layer, start_pos, m, layer_cache, bs, weights)?;

    let key = (kv_ptr_key, 20_000 + layer);
    let needed = rope_seq * idx_dim;
    let mut k_hist = take_runtime_vec(key, needed, false, start_pos == 0);
    k_hist[start_pos * idx_dim..(start_pos + m) * idx_dim].copy_from_slice(&k_idx);

    let head_d_even = even_head_dim(recipe.head_dim);
    let slot_stride = 2 * recipe.n_heads_kv * head_d_even;
    let capacity_slots = kv_src_slice.len() / slot_stride.max(1);
    #[expect(clippy::cast_precision_loss, reason = "head dims fit cleanly in f32")]
    let idx_scale = 1.0_f32 / (idx_dim as f32).sqrt();
    let kpool = recipe.indexer_kpool.max(1);
    let keep_k = recipe.indexer_top_k.max(1);

    for t in 0..m {
        let abs_pos = start_pos + t;
        let active_len = (abs_pos + 1).min(capacity_slots);
        let earliest = (abs_pos + 1) - active_len;
        let mut pos_scores: Vec<(usize, f32)> = (earliest..=abs_pos)
            .map(|p| {
                let block_start = p - (p % kpool);
                let kv_p = &k_hist[block_start * idx_dim..(block_start + 1) * idx_dim];
                let sum_relu: f32 = (0..idx_h)
                    .map(|ih| {
                        let qv = &q_idx[(t * idx_h + ih) * idx_dim..(t * idx_h + ih + 1) * idx_dim];
                        dot_product_f32(qv, kv_p).max(0.0) * idx_scale
                    })
                    .sum();
                (p, sum_relu)
            })
            .collect();
        if pos_scores.len() > keep_k {
            pos_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            pos_scores.truncate(keep_k);
        }
        let chosen: Vec<usize> = pos_scores.into_iter().map(|(p, _)| p).collect();
        attend_selected_positions_for_token(recipe, t, &chosen, kv_src_slice, capacity_slots, bs);
    }
    store_runtime_vec(key, k_hist);
    Ok(())
}

fn project_qsa_kv(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let head_d_even = even_head_dim(recipe.head_dim);
    let kv_dim = recipe.n_heads_kv * head_d_even;
    let k_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_k.weight"),
        &[],
        hidden_dim,
        kv_dim,
        "qwen4exp",
    )?;
    let v_view = resolve_checked_2d(
        weights,
        &format!("blk.{layer}.attn_v.weight"),
        &[],
        hidden_dim,
        kv_dim,
        "qwen4exp",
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
    if let Some(kw) = &layer_cache.k_norm {
        apply_per_head_rmsnorm_into(
            &mut bs.k[..m * kv_dim],
            head_d_even,
            kw,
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
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "projects QSA queries and optional KV pairs for a chunk"
)]
fn project_qsa_q_and_kv(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    shares_kv: bool,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<Option<Vec<f32>>, K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let head_d_even = even_head_dim(recipe.head_dim);
    let q_dim = recipe.n_heads_q * head_d_even;
    bs.prequant.begin_batch(m, hidden_dim);

    let q_view = resolve_tensor(weights, &format!("blk.{layer}.attn_q.weight"), &[])?;
    ensure_quant_supported("qwen4exp", &q_view)?;
    let gated_q = q_view.num_elements() == hidden_dim * 2 * q_dim;
    let gate = if gated_q {
        let mut q_full = vec![0.0_f32; m * 2 * q_dim];
        matmul_prequant_any(
            &mut q_full,
            &q_view,
            &bs.norm[..m * hidden_dim],
            &mut bs.prequant,
            m,
        )?;
        let mut g = vec![0.0_f32; m * q_dim];
        for (h_idx, pair) in q_full.chunks_exact(2 * head_d_even).enumerate() {
            let dst = h_idx * head_d_even;
            bs.q[dst..dst + head_d_even].copy_from_slice(&pair[..head_d_even]);
            g[dst..dst + head_d_even].copy_from_slice(&pair[head_d_even..]);
        }
        Some(g)
    } else {
        matmul_prequant_any(
            &mut bs.q[..m * q_dim],
            &q_view,
            &bs.norm[..m * hidden_dim],
            &mut bs.prequant,
            m,
        )?;
        None
    };
    if let Some(qw) = &layer_cache.q_norm {
        apply_per_head_rmsnorm_into(
            &mut bs.q[..m * q_dim],
            head_d_even,
            qw,
            recipe.rms_eps,
            &mut bs.head_tmp,
        )?;
    }
    let rope_seq = (start_pos + m).max(start_pos + 1);
    apply_rope_batch(
        &mut bs.q[..m * q_dim],
        recipe.n_heads_q,
        head_d_even,
        start_pos,
        rope_seq,
        recipe.rope_theta,
    )?;

    if !shares_kv {
        project_qsa_kv(recipe, layer, start_pos, m, layer_cache, bs, weights)?;
    }
    Ok(gate)
}

#[expect(
    clippy::too_many_arguments,
    reason = "executes shared or indexed QSA attention over source KV slice"
)]
fn run_qsa_shared_or_indexed(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    shares_kv: bool,
    has_indexer: bool,
    src_kv_layer: usize,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    kv_cache: &mut [f32],
    layer_stride: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let kv_dim = recipe.n_heads_kv * even_head_dim(recipe.head_dim);
    if !shares_kv {
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        let slot_stride = 2 * kv_dim;
        let capacity_slots = layer_kv.len() / slot_stride.max(1);
        if capacity_slots == 0 {
            return Err(bounds_err(
                "kv_cache",
                0,
                slot_stride,
                layer_kv.len(),
                "KV cache too small",
            ));
        }
        for t in 0..m {
            let slot = (start_pos + t) % capacity_slots;
            let dst = &mut layer_kv[slot * slot_stride..(slot + 1) * slot_stride];
            dst[..kv_dim].copy_from_slice(&bs.k[t * kv_dim..(t + 1) * kv_dim]);
            dst[kv_dim..].copy_from_slice(&bs.v[t * kv_dim..(t + 1) * kv_dim]);
        }
    }
    let kv_ptr = if kv_cache.is_empty() {
        0
    } else {
        kv_cache.as_ptr() as usize
    };
    let kv_src_slice = &kv_cache[src_kv_layer * layer_stride..(src_kv_layer + 1) * layer_stride];
    if has_indexer {
        return run_qsa_indexed_attention(
            recipe,
            layer,
            start_pos,
            m,
            layer_cache,
            bs,
            kv_src_slice,
            kv_ptr,
            weights,
        );
    }
    let slot_stride = 2 * kv_dim;
    let capacity_slots = kv_src_slice.len() / slot_stride.max(1);
    if capacity_slots == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: slot_stride,
            buffer_len: kv_src_slice.len(),
            reason: "qwen4exp QSA KV cache slice has zero slot capacity".to_owned(),
        });
    }
    for t in 0..m {
        let abs_pos = start_pos + t;
        let active = (abs_pos + 1).min(capacity_slots);
        let earliest = (abs_pos + 1) - active;
        let positions: Vec<usize> = (earliest..=abs_pos).collect();
        attend_selected_positions_for_token(
            recipe,
            t,
            &positions,
            kv_src_slice,
            capacity_slots,
            bs,
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "QSA full-attention layer supports [Q|gate], KV layer sharing, and optional indexer"
)]
fn run_qwen4exp_qsa_batch(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    kv_cache: &mut [f32],
    layer_stride: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let head_d_even = even_head_dim(recipe.head_dim);
    let q_dim = recipe.n_heads_q * head_d_even;
    let kv_dim = recipe.n_heads_kv * head_d_even;

    let src_kv_layer = recipe
        .kv_layer_idx
        .get(layer)
        .copied()
        .unwrap_or(layer)
        .min(layer);
    let shares_kv = src_kv_layer < layer;
    let mut gate = project_qsa_q_and_kv(
        recipe,
        layer,
        start_pos,
        m,
        shares_kv,
        layer_cache,
        bs,
        weights,
    )?;

    let has_indexer = recipe.indexer_n_head > 0
        && weights.contains_tensor(&format!("blk.{layer}.index_q_proj.weight"))
        && weights.contains_tensor(&format!("blk.{layer}.index_k_proj.weight"));

    if !shares_kv && !has_indexer {
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        run_gqa_causal_batched(
            recipe.attn_spec(),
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
    } else {
        run_qsa_shared_or_indexed(
            recipe,
            layer,
            start_pos,
            m,
            shares_kv,
            has_indexer,
            src_kv_layer,
            layer_cache,
            bs,
            kv_cache,
            layer_stride,
            weights,
        )?;
    }

    if let Some(g) = gate.take() {
        for (dst, &gv) in bs.attn_out[..m * q_dim].iter_mut().zip(g.iter()) {
            *dst *= sigmoid_f32(gv);
        }
    }

    let o_view = resolve_tensor(weights, &format!("blk.{layer}.attn_output.weight"), &[])?;
    ensure_quant_supported("qwen4exp", &o_view)?;
    bs.prequant.begin_batch(m, q_dim);
    matmul_prequant_any(
        &mut bs.proj[..m * hidden_dim],
        &o_view,
        &bs.attn_out[..m * q_dim],
        &mut bs.prequant,
        m,
    )
}

fn run_qwen4exp_ffn_batch(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let has_router = layer_cache.moe.as_ref().is_some_and(|mc| mc.has_router);
    if recipe.num_experts == 0 || !has_router {
        let ffn_dim = recipe.ffn_dim;
        let g_view = resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_gate.weight"),
            &[&format!("model.layers.{layer}.mlp.gate_proj.weight")],
            hidden_dim,
            ffn_dim,
            "qwen4exp",
        )?;
        let u_view = resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_up.weight"),
            &[&format!("model.layers.{layer}.mlp.up_proj.weight")],
            hidden_dim,
            ffn_dim,
            "qwen4exp",
        )?;
        let d_view = resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_down.weight"),
            &[&format!("model.layers.{layer}.mlp.down_proj.weight")],
            ffn_dim,
            hidden_dim,
            "qwen4exp",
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
        swiglu(
            &mut bs.act[..m * ffn_dim],
            &bs.gate[..m * ffn_dim],
            &bs.up[..m * ffn_dim],
        )?;
        bs.prequant.begin_batch(m, ffn_dim);
        return matmul_prequant_any(
            &mut bs.proj[..m * hidden_dim],
            &d_view,
            &bs.act[..m * ffn_dim],
            &mut bs.prequant,
            m,
        );
    }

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
            gating: MoeGatingFunc::Softmax,
            shexp_gate: layer_cache.shexp_gate.as_deref(),
            exp_probs_bias: layer_cache.exp_probs_bias.as_deref(),
            expert_weights_scale: recipe.expert_weights_scale,
            expert_weights_norm: recipe.expert_weights_norm,
            moe_cache: layer_cache.moe.as_ref(),
            ..MoeOptions::default()
        },
        moe_scratch,
        weights,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper selects Hyper-Connections mix vs fallback RMSNorm for a layer sub-block"
)]
fn mix_layer_hc_or_norm(
    res_hc: &[f32],
    hc_norm: Option<&Arc<[f32]>>,
    fallback_norm: Option<&Arc<[f32]>>,
    names: &HcTensorNames<'_>,
    m: usize,
    hc: usize,
    hidden_dim: usize,
    rms_eps: f32,
    norm_out: &mut [f32],
    prequant: &mut PreQuantBuffers,
    weights: &dyn ModelWeights,
) -> Result<Option<Vec<f32>>, K3Error> {
    if let Some(hc_w) = hc_norm {
        let (mixed, inject) = run_hc_mix_batch(
            res_hc, hc_w, names, m, hc, hidden_dim, rms_eps, prequant, weights,
        )?;
        norm_out.copy_from_slice(&mixed);
        Ok(inject)
    } else {
        let norm_w = fallback_norm
            .map(Arc::as_ref)
            .ok_or_else(|| bounds_err("hc_norm", 0, 0, 0, "missing hc norm weight"))?;
        norm_rows(
            norm_out,
            &res_hc[..m * hidden_dim],
            norm_w,
            hidden_dim,
            rms_eps,
        )?;
        Ok(None)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs HC-Attn mix, DeltaNet/QSA mixer, and HC residual combine for one layer"
)]
fn run_qwen4exp_layer_attn(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    res_hc: &mut [f32],
    bs: &mut QwenBatchScratch,
    kv_cache: &mut [f32],
    layer_stride: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let hc = recipe.hc_mult;
    let down_inj = format!("blk.{layer}.hc_attn_down_inject.weight");
    let down = format!("blk.{layer}.hc_attn_down.weight");
    let up = format!("blk.{layer}.hc_attn_up.weight");
    let inj = format!("blk.{layer}.hc_attn_inject.weight");
    let attn_inject = mix_layer_hc_or_norm(
        res_hc,
        layer_cache.hc_attn_norm.as_ref(),
        layer_cache.fallback_attn_norm.as_ref(),
        &HcTensorNames {
            down_inject: &down_inj,
            down: &down,
            up: &up,
            inject: &inj,
        },
        m,
        hc,
        hidden_dim,
        recipe.rms_eps,
        &mut bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        weights,
    )?;

    let force_deltanet = layer_cache.deltanet.is_some();
    let has_qsa_q = weights.contains_tensor(&format!("blk.{layer}.attn_q.weight"));
    let is_full = !force_deltanet && (recipe.is_full_attention_layer(layer) || has_qsa_q);
    if is_full {
        run_qwen4exp_qsa_batch(
            recipe,
            layer,
            start_pos,
            m,
            layer_cache,
            bs,
            kv_cache,
            layer_stride,
            weights,
        )?;
    } else {
        bs.hidden[..m * hidden_dim].fill(0.0);
        let layer_kv = &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride];
        run_gguf_deltanet_prenormed_batch(
            "qwen4exp",
            recipe.attn_spec(),
            layer,
            start_pos,
            m,
            layer_cache.deltanet.as_ref(),
            bs,
            layer_kv,
            DeltaNetZGate::Sigmoid,
            weights,
        )?;
        bs.proj[..m * hidden_dim].copy_from_slice(&bs.hidden[..m * hidden_dim]);
    }
    apply_hc_combine(
        res_hc,
        &bs.proj[..m * hidden_dim],
        attn_inject.as_deref(),
        m,
        hc,
        hidden_dim,
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "executes one transformer block in qwen4exp (PLE + HC-Attn + mixer + HC-FFN)"
)]
fn run_qwen4exp_layer(
    recipe: &Qwen4ExpRecipe,
    layer: usize,
    start_pos: usize,
    m: usize,
    layer_cache: &Qwen4ExpLayerCache,
    ple_emb: Option<&[f32]>,
    res_hc: &mut [f32],
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    layer_stride: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if layer_cache.is_mtp {
        return Ok(());
    }
    let hidden_dim = recipe.hidden_dim;
    let hc = recipe.hc_mult;
    let kv_ptr = if kv_cache.is_empty() {
        0
    } else {
        kv_cache.as_ptr() as usize
    };
    if let Some(ple) = ple_emb {
        run_qwen4exp_ple_layer(
            recipe,
            layer,
            start_pos,
            m,
            layer_cache,
            ple,
            res_hc,
            &mut bs.prequant,
            kv_ptr,
            weights,
        )?;
    }

    run_qwen4exp_layer_attn(
        recipe,
        layer,
        start_pos,
        m,
        layer_cache,
        res_hc,
        bs,
        kv_cache,
        layer_stride,
        weights,
    )?;

    let f_down_inj = format!("blk.{layer}.hc_ffn_down_inject.weight");
    let f_down = format!("blk.{layer}.hc_ffn_down.weight");
    let f_up = format!("blk.{layer}.hc_ffn_up.weight");
    let f_inj = format!("blk.{layer}.hc_ffn_inject.weight");
    let ffn_inject = mix_layer_hc_or_norm(
        res_hc,
        layer_cache.hc_ffn_norm.as_ref(),
        layer_cache.fallback_ffn_norm.as_ref(),
        &HcTensorNames {
            down_inject: &f_down_inj,
            down: &f_down,
            up: &f_up,
            inject: &f_inj,
        },
        m,
        hc,
        hidden_dim,
        recipe.rms_eps,
        &mut bs.norm[..m * hidden_dim],
        &mut bs.prequant,
        weights,
    )?;

    run_qwen4exp_ffn_batch(recipe, layer, m, layer_cache, bs, moe_scratch, weights)?;
    apply_hc_combine(
        res_hc,
        &bs.proj[..m * hidden_dim],
        ffn_inject.as_deref(),
        m,
        hc,
        hidden_dim,
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "qwen4exp chunk runner drives HC residual streams, PLE, DeltaNet/QSA, and MoE/dense FFN"
)]
fn run_qwen4exp_chunk(
    recipe: &Qwen4ExpRecipe,
    start_pos: usize,
    m: usize,
    cache: &Qwen4ExpModelCache,
    ple_emb: Option<&[f32]>,
    res_hc: &mut [f32],
    bs: &mut QwenBatchScratch,
    moe_scratch: &mut MoeScratch,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let layer_stride = kv_cache.len() / recipe.num_layers.max(1);
    for (layer, layer_cache) in cache.layers.iter().enumerate().take(recipe.num_layers) {
        run_qwen4exp_layer(
            recipe,
            layer,
            start_pos,
            m,
            layer_cache,
            ple_emb,
            res_hc,
            bs,
            moe_scratch,
            kv_cache,
            layer_stride,
            weights,
        )?;
    }
    Ok(())
}

fn finalize_qwen4exp_head(
    recipe: &Qwen4ExpRecipe,
    cache: &Qwen4ExpModelCache,
    last_res_hc: &[f32],
    logits_out: &mut [f32],
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = recipe.hidden_dim;
    let hc = recipe.hc_mult;
    let head_vec = if let Some(norm_w) = &cache.output_hc_norm {
        let (mixed, _) = run_hc_mix_batch(
            last_res_hc,
            norm_w,
            &HcTensorNames {
                down_inject: "",
                down: "output_hc_down.weight",
                up: "output_hc_up.weight",
                inject: "",
            },
            1,
            hc,
            hidden_dim,
            recipe.rms_eps,
            &mut bs.prequant,
            weights,
        )?;
        mixed
    } else {
        let norm_w = cache.fallback_output_norm.as_deref().ok_or_else(|| {
            bounds_err(
                "output_hc_norm",
                0,
                0,
                0,
                "missing output_hc_norm.weight or output_norm.weight",
            )
        })?;
        let mut out = vec![0.0_f32; hidden_dim];
        rmsnorm(&mut out, &last_res_hc[..hidden_dim], norm_w, recipe.rms_eps)?;
        out
    };
    project_lm_head_prequant(weights, &head_vec, logits_out, &mut bs.prequant)
}

fn init_res_hc_from_embeds(embeds: &[f32], m: usize, hc: usize, hidden_dim: usize) -> Vec<f32> {
    let mut res_hc = vec![0.0_f32; m * hc * hidden_dim];
    for t in 0..m {
        let src = &embeds[t * hidden_dim..(t + 1) * hidden_dim];
        for c in 0..hc {
            let off = t * hc * hidden_dim + c * hidden_dim;
            res_hc[off..off + hidden_dim].copy_from_slice(src);
        }
    }
    res_hc
}

impl ArchRecipe for Qwen4ExpRecipe {
    fn architecture_id(&self) -> &'static str {
        "qwen4exp"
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
        validate_qwen4exp_spec(self)?;
        let hidden_dim = self.hidden_dim;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        let bounds = validate_prefill_bounds(ctx, "qwen4exp", hidden_dim)?;
        let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
        let start_pos = bounds.start_pos;
        let total_new = num_soft + prompt.len();

        let cache = get_or_build_qwen4exp_cache(self, weights)?;
        let max_chunk = total_new.clamp(1, PREFILL_CHUNK_TOKENS);
        let mut bs = QwenBatchScratch::new(self.attn_spec(), max_chunk);
        let mut moe_scratch = MoeScratch::new(hidden_dim, self.expert_ffn_dim, self.num_experts);

        let compute_logits = ctx.compute_logits();
        let use_ple = self.ple_head_dim > 0
            && self.ple_n_heads > 0
            && weights.contains_tensor("per_layer_token_embd.weight");
        let (final_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
        let kv_ptr_key = if kv_cache.is_empty() {
            0
        } else {
            kv_cache.as_ptr() as usize
        };
        let full_tok_history = if use_ple {
            let mut seg = Vec::with_capacity(total_new);
            seg.resize(num_soft, self.eos_token_id);
            seg.extend_from_slice(&prompt);
            Some(update_token_history(kv_ptr_key, start_pos, &seg))
        } else {
            None
        };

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
            let mut res_hc = init_res_hc_from_embeds(
                &bs.hidden[..chunk_len * hidden_dim],
                chunk_len,
                self.hc_mult,
                hidden_dim,
            );
            let ple_emb = if let Some(ref hist) = full_tok_history {
                Some(gather_ple_embeddings(
                    self,
                    &cache,
                    Some(hist),
                    None,
                    start_pos + offset,
                    chunk_len,
                    weights,
                )?)
            } else {
                None
            };
            run_qwen4exp_chunk(
                self,
                start_pos + offset,
                chunk_len,
                &cache,
                ple_emb.as_deref(),
                &mut res_hc,
                &mut bs,
                &mut moe_scratch,
                kv_cache,
                weights,
            )?;
            if offset + chunk_len == total_new && compute_logits && !final_logits.is_empty() {
                let hc_dim = self.hc_mult * hidden_dim;
                let last_hc = &res_hc[(chunk_len - 1) * hc_dim..chunk_len * hc_dim];
                finalize_qwen4exp_head(self, &cache, last_hc, final_logits, &mut bs, weights)?;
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
        validate_qwen4exp_spec(self)?;
        let tok = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "qwen4exp".to_owned(),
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
        let hidden_dim = self.hidden_dim;
        let cache = get_or_build_qwen4exp_cache(self, weights)?;
        with_qwen_batch_scratch(self.attn_spec(), 1, |bs| {
            with_moe_scratch(
                hidden_dim,
                self.expert_ffn_dim,
                self.num_experts,
                |moe_scratch| {
                    embed_token_into(tok, &mut bs.hidden[..hidden_dim], weights)?;
                    let mut res_hc = init_res_hc_from_embeds(
                        &bs.hidden[..hidden_dim],
                        1,
                        self.hc_mult,
                        hidden_dim,
                    );
                    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
                    let kv_ptr_key = if kv_cache.is_empty() {
                        0
                    } else {
                        kv_cache.as_ptr() as usize
                    };
                    let ple_emb = if self.ple_head_dim > 0
                        && self.ple_n_heads > 0
                        && weights.contains_tensor("per_layer_token_embd.weight")
                    {
                        let hist = update_token_history(kv_ptr_key, pos, &[tok]);
                        Some(gather_ple_embeddings(
                            self,
                            &cache,
                            Some(&hist),
                            Some(tok),
                            pos,
                            1,
                            weights,
                        )?)
                    } else {
                        None
                    };
                    run_qwen4exp_chunk(
                        self,
                        pos,
                        1,
                        &cache,
                        ple_emb.as_deref(),
                        &mut res_hc,
                        bs,
                        moe_scratch,
                        kv_cache,
                        weights,
                    )?;
                    if compute_logits && !step_logits.is_empty() {
                        finalize_qwen4exp_head(self, &cache, &res_hc, step_logits, bs, weights)?;
                    }
                    Ok(())
                },
            )
        })?;
        ctx.advance_position(1)?;
        Ok(())
    }
}
