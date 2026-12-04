//! Model-scoped 1D norm, bias, and absorbed `MLA` weight cache for zero-steady-state-allocation
//! inference across all `jero-arch-qwen` recipes.

use std::sync::{Arc, RwLock};

use jero_core::{K3Error, ModelWeights};

use crate::common::{
    even_head_dim, read_required_1d_f32, read_required_matrix_f32, resolve_tensor,
};
use crate::deepseek2_mla::DeepSeek2MlaConfig;

const MAX_CACHED_MODELS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QwenCacheSpec {
    pub(crate) arch: &'static str,
    pub(crate) num_layers: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) n_heads_q: usize,
    pub(crate) n_heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) use_qkv_bias: bool,
    pub(crate) use_qk_norm: bool,
    pub(crate) qwen35_full_interval: Option<usize>,
    pub(crate) num_experts: Option<usize>,
    pub(crate) mla: Option<MlaCacheDims>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MlaCacheDims {
    pub(crate) n_heads: usize,
    pub(crate) kv_lora_rank: usize,
    pub(crate) q_lora_rank: Option<usize>,
    pub(crate) qk_nope_head_dim: usize,
    pub(crate) v_head_dim: usize,
}

impl MlaCacheDims {
    pub(crate) const fn from_config(n_heads: usize, cfg: &DeepSeek2MlaConfig) -> Self {
        Self {
            n_heads,
            kv_lora_rank: cfg.kv_lora_rank,
            q_lora_rank: cfg.q_lora_rank,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            v_head_dim: cfg.v_head_dim,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct QwenCacheKey {
    weights_ptr: usize,
    tensor_count: usize,
    total_weight_bytes: usize,
    out_norm_ptr: usize,
    blk0_attn_norm_ptr: usize,
    norm_fingerprint: u64,
    num_layers: usize,
    hidden_dim: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    use_qkv_bias: bool,
    use_qk_norm: bool,
    qwen35_full_interval: Option<usize>,
    num_experts: Option<usize>,
    mla: Option<MlaCacheDims>,
}

#[derive(Debug)]
pub(crate) struct CachedMlaLayer {
    pub(crate) q_a_norm: Option<Arc<[f32]>>,
    pub(crate) kv_a_norm: Arc<[f32]>,
    pub(crate) k_up_proj: Arc<[f32]>,
    pub(crate) v_up_proj: Arc<[f32]>,
}

#[derive(Debug)]
pub(crate) struct QwenLayerCache {
    pub(crate) attn_norm: Arc<[f32]>,
    pub(crate) ffn_norm: Arc<[f32]>,
    pub(crate) q_norm: Option<Arc<[f32]>>,
    pub(crate) k_norm: Option<Arc<[f32]>>,
    pub(crate) q_bias: Option<Arc<[f32]>>,
    pub(crate) k_bias: Option<Arc<[f32]>>,
    pub(crate) v_bias: Option<Arc<[f32]>>,
    pub(crate) exp_probs_bias: Option<Arc<[f32]>>,
    pub(crate) mla: Option<CachedMlaLayer>,
}

#[derive(Debug)]
pub(crate) struct QwenModelCache {
    pub(crate) output_norm: Arc<[f32]>,
    pub(crate) layers: Vec<QwenLayerCache>,
}

static QWEN_MODEL_CACHE: RwLock<Vec<(QwenCacheKey, Arc<QwenModelCache>)>> = RwLock::new(Vec::new());

fn fnv1a_step(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn build_cache_key(
    spec: QwenCacheSpec,
    weights: &dyn ModelWeights,
) -> Result<QwenCacheKey, K3Error> {
    let out_view = resolve_tensor(weights, "output_norm.weight", &["model.norm.weight"])?;
    let blk0_view = resolve_tensor(
        weights,
        "blk.0.attn_norm.weight",
        &["model.layers.0.input_layernorm.weight"],
    )?;
    let mut fp = fnv1a_step(0xcbf2_9ce4_8422_2325, out_view.as_bytes());
    fp = fnv1a_step(fp, blk0_view.as_bytes());
    Ok(QwenCacheKey {
        weights_ptr: std::ptr::from_ref::<dyn ModelWeights>(weights).cast::<()>() as usize,
        tensor_count: weights.tensor_count(),
        total_weight_bytes: weights.total_weight_bytes(),
        out_norm_ptr: out_view.as_bytes().as_ptr() as usize,
        blk0_attn_norm_ptr: blk0_view.as_bytes().as_ptr() as usize,
        norm_fingerprint: fp,
        num_layers: spec.num_layers,
        hidden_dim: spec.hidden_dim,
        n_heads_q: spec.n_heads_q,
        n_heads_kv: spec.n_heads_kv,
        head_dim: spec.head_dim,
        use_qkv_bias: spec.use_qkv_bias,
        use_qk_norm: spec.use_qk_norm,
        qwen35_full_interval: spec.qwen35_full_interval,
        num_experts: spec.num_experts,
        mla: spec.mla,
    })
}

fn load_layer_mla(
    arch: &str,
    layer: usize,
    dims: MlaCacheDims,
    weights: &dyn ModelWeights,
) -> Result<CachedMlaLayer, K3Error> {
    let q_a_norm = if let Some(q_rank) = dims.q_lora_rank {
        let name = format!("blk.{layer}.attn_q_a_norm.weight");
        if weights.contains_tensor(&name) {
            Some(Arc::from(read_required_1d_f32(
                weights,
                &name,
                &[],
                q_rank,
                arch,
            )?))
        } else {
            None
        }
    } else {
        None
    };
    let kv_a_norm = Arc::from(read_required_1d_f32(
        weights,
        &format!("blk.{layer}.attn_kv_a_norm.weight"),
        &[],
        dims.kv_lora_rank,
        arch,
    )?);
    let k_up_proj = Arc::from(read_required_matrix_f32(
        weights,
        &format!("blk.{layer}.attn_w_uk.weight"),
        &[],
        dims.n_heads * dims.qk_nope_head_dim * dims.kv_lora_rank,
        arch,
    )?);
    let v_up_proj = Arc::from(read_required_matrix_f32(
        weights,
        &format!("blk.{layer}.attn_w_uv.weight"),
        &[],
        dims.n_heads * dims.v_head_dim * dims.kv_lora_rank,
        arch,
    )?);
    Ok(CachedMlaLayer {
        q_a_norm,
        kv_a_norm,
        k_up_proj,
        v_up_proj,
    })
}

type CachedQkvBiases = (Option<Arc<[f32]>>, Option<Arc<[f32]>>, Option<Arc<[f32]>>);
type CachedQkNorms = (Option<Arc<[f32]>>, Option<Arc<[f32]>>);

fn load_layer_qkv_biases(
    spec: QwenCacheSpec,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<CachedQkvBiases, K3Error> {
    if !spec.use_qkv_bias {
        return Ok((None, None, None));
    }
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    Ok((
        Some(Arc::from(read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_q.bias"),
            &[&format!("model.layers.{layer}.self_attn.q_proj.bias")],
            q_dim,
            spec.arch,
        )?)),
        Some(Arc::from(read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_k.bias"),
            &[&format!("model.layers.{layer}.self_attn.k_proj.bias")],
            kv_dim,
            spec.arch,
        )?)),
        Some(Arc::from(read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_v.bias"),
            &[&format!("model.layers.{layer}.self_attn.v_proj.bias")],
            kv_dim,
            spec.arch,
        )?)),
    ))
}

fn load_layer_qk_norms(
    spec: QwenCacheSpec,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<CachedQkNorms, K3Error> {
    let is_full_attn_layer = match spec.qwen35_full_interval {
        Some(interval) => {
            let force_deltanet = weights.contains_tensor(&format!("blk.{layer}.ssm_a.weight"))
                || weights.contains_tensor(&format!("blk.{layer}.ssm_a"));
            !force_deltanet && interval > 0 && (layer + 1) % interval == 0
        }
        None => spec.mla.is_none(),
    };
    if !spec.use_qk_norm || !is_full_attn_layer {
        return Ok((None, None));
    }
    let head_d_even = even_head_dim(spec.head_dim);
    Ok((
        Some(Arc::from(read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_q_norm.weight"),
            &[&format!("model.layers.{layer}.self_attn.q_norm.weight")],
            head_d_even,
            spec.arch,
        )?)),
        Some(Arc::from(read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_k_norm.weight"),
            &[&format!("model.layers.{layer}.self_attn.k_norm.weight")],
            head_d_even,
            spec.arch,
        )?)),
    ))
}

fn build_layer_cache(
    spec: QwenCacheSpec,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<QwenLayerCache, K3Error> {
    let arch = spec.arch;
    let hidden_dim = spec.hidden_dim;

    let attn_norm = Arc::from(read_required_1d_f32(
        weights,
        &format!("blk.{layer}.attn_norm.weight"),
        &[&format!("model.layers.{layer}.input_layernorm.weight")],
        hidden_dim,
        arch,
    )?);
    let ffn_norm = Arc::from(read_required_1d_f32(
        weights,
        &format!("blk.{layer}.ffn_norm.weight"),
        &[&format!(
            "model.layers.{layer}.post_attention_layernorm.weight"
        )],
        hidden_dim,
        arch,
    )?);

    let (q_bias, k_bias, v_bias) = load_layer_qkv_biases(spec, layer, weights)?;
    let (q_norm, k_norm) = load_layer_qk_norms(spec, layer, weights)?;

    let exp_probs_bias = if let Some(n_exp) = spec.num_experts {
        let bias_name = format!("blk.{layer}.exp_probs_b.bias");
        if weights.contains_tensor(&bias_name) {
            Some(Arc::from(read_required_1d_f32(
                weights,
                &bias_name,
                &[],
                n_exp,
                arch,
            )?))
        } else {
            None
        }
    } else {
        None
    };

    let mla = if let Some(dims) = spec.mla {
        Some(load_layer_mla(arch, layer, dims, weights)?)
    } else {
        None
    };

    Ok(QwenLayerCache {
        attn_norm,
        ffn_norm,
        q_norm,
        k_norm,
        q_bias,
        k_bias,
        v_bias,
        exp_probs_bias,
        mla,
    })
}

fn build_model_cache(
    spec: QwenCacheSpec,
    weights: &dyn ModelWeights,
) -> Result<QwenModelCache, K3Error> {
    let output_norm = Arc::from(read_required_1d_f32(
        weights,
        "output_norm.weight",
        &["model.norm.weight"],
        spec.hidden_dim,
        spec.arch,
    )?);
    let mut layers = Vec::with_capacity(spec.num_layers);
    for layer in 0..spec.num_layers {
        layers.push(build_layer_cache(spec, layer, weights)?);
    }
    Ok(QwenModelCache {
        output_norm,
        layers,
    })
}

pub(crate) fn get_or_build_model_cache(
    spec: QwenCacheSpec,
    weights: &dyn ModelWeights,
) -> Result<Arc<QwenModelCache>, K3Error> {
    let key = build_cache_key(spec, weights)?;
    if let Ok(guard) = QWEN_MODEL_CACHE.read()
        && let Some((_, cached)) = guard.iter().find(|(k, _)| *k == key)
    {
        return Ok(Arc::clone(cached));
    }

    let built = Arc::new(build_model_cache(spec, weights)?);
    if let Ok(mut guard) = QWEN_MODEL_CACHE.write() {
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
