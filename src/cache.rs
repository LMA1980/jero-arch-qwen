//! Model-scoped 1D norm, bias, and absorbed `MLA` weight cache for zero-steady-state-allocation
//! inference across all `jero-arch-qwen` recipes.

use std::sync::{Arc, RwLock};

use jero_core::{K3Error, ModelWeights, QuantType, TensorView};

use crate::common::{
    even_head_dim, read_required_1d_f32, read_required_matrix_f32, resolve_tensor,
    validate_model_weights_adr023,
};
use crate::deepseek2_mla::DeepSeek2MlaConfig;

#[cfg(not(test))]
const MAX_CACHED_MODELS: usize = 8;
#[cfg(test)]
const MAX_CACHED_MODELS: usize = 64;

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
    arch: &'static str,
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
pub(crate) struct CachedDeltaNetLayer {
    pub(crate) ssm_a: Arc<[f32]>,
    pub(crate) ssm_dt_bias: Option<Arc<[f32]>>,
    pub(crate) ssm_norm: Option<Arc<[f32]>>,
    pub(crate) ssm_conv1d: Option<Arc<[f32]>>,
    pub(crate) ssm_conv1d_shape: [usize; 2],
    pub(crate) ssm_out_name: String,
    pub(crate) ssm_in_name: Option<String>,
    pub(crate) attn_qkvz_name: Option<String>,
    pub(crate) attn_qkv_name: String,
    pub(crate) attn_gate_name: String,
    pub(crate) ssm_ba_name: Option<String>,
    pub(crate) ssm_beta_name: String,
    pub(crate) ssm_alpha_name: String,
}

impl CachedDeltaNetLayer {
    pub(crate) fn from_parts(
        layer: usize,
        weights: &dyn ModelWeights,
        ssm_a: Arc<[f32]>,
        ssm_dt_bias: Option<Arc<[f32]>>,
        ssm_norm: Option<Arc<[f32]>>,
        ssm_conv1d: Option<Arc<[f32]>>,
        ssm_conv1d_shape: [usize; 2],
    ) -> Self {
        let ssm_in = format!("blk.{layer}.ssm_in.weight");
        let qkv_gate = format!("blk.{layer}.attn_qkv_gate.weight");
        let qkvz = format!("blk.{layer}.attn_qkvz.weight");
        let ba = format!("blk.{layer}.ssm_ba.weight");
        let ba_alt = format!("blk.{layer}.ssm_beta_alpha.weight");
        Self {
            ssm_a,
            ssm_dt_bias,
            ssm_norm,
            ssm_conv1d,
            ssm_conv1d_shape,
            ssm_out_name: format!("blk.{layer}.ssm_out.weight"),
            ssm_in_name: weights.contains_tensor(&ssm_in).then_some(ssm_in),
            attn_qkvz_name: if weights.contains_tensor(&qkv_gate) {
                Some(qkv_gate)
            } else if weights.contains_tensor(&qkvz) {
                Some(qkvz)
            } else {
                None
            },
            attn_qkv_name: format!("blk.{layer}.attn_qkv.weight"),
            attn_gate_name: format!("blk.{layer}.attn_gate.weight"),
            ssm_ba_name: if weights.contains_tensor(&ba) {
                Some(ba)
            } else if weights.contains_tensor(&ba_alt) {
                Some(ba_alt)
            } else {
                None
            },
            ssm_beta_name: format!("blk.{layer}.ssm_beta.weight"),
            ssm_alpha_name: format!("blk.{layer}.ssm_alpha.weight"),
        }
    }
}

#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent router, dense fallback, fused gate-up, and stacked-vs-indexed flags"
)]
pub(crate) struct CachedMoeLayer {
    pub(crate) has_router: bool,
    pub(crate) has_dense_ffn: bool,
    pub(crate) router_name: String,
    pub(crate) use_fused_gu: bool,
    pub(crate) down_is_stacked: bool,
    pub(crate) gu_is_stacked: bool,
    pub(crate) fused_gu_stack: String,
    pub(crate) gate_stack: String,
    pub(crate) up_stack: String,
    pub(crate) down_stack: String,
    pub(crate) expert_down_names: Vec<String>,
    pub(crate) expert_gate_up_names: Vec<String>,
    pub(crate) expert_gate_names: Vec<String>,
    pub(crate) expert_up_names: Vec<String>,
    pub(crate) shexp_gate_name: String,
    pub(crate) shexp_up_name: String,
    pub(crate) shexp_down_name: String,
}

#[derive(Debug)]
pub(crate) struct QwenLayerCache {
    pub(crate) is_mtp: bool,
    pub(crate) q_proj_name: String,
    pub(crate) k_proj_name: String,
    pub(crate) v_proj_name: String,
    pub(crate) o_proj_name: String,
    pub(crate) ffn_gate_name: String,
    pub(crate) ffn_up_name: String,
    pub(crate) ffn_down_name: String,
    pub(crate) fused_ffn_gate_up: Option<(QuantType, Vec<u8>)>,
    pub(crate) attn_norm: Arc<[f32]>,
    pub(crate) ffn_norm: Arc<[f32]>,
    pub(crate) attn_post_norm: Option<Arc<[f32]>>,
    pub(crate) ffn_post_norm: Option<Arc<[f32]>>,
    pub(crate) attn_sinks: Option<Arc<[f32]>>,
    pub(crate) q_norm: Option<Arc<[f32]>>,
    pub(crate) k_norm: Option<Arc<[f32]>>,
    pub(crate) q_bias: Option<Arc<[f32]>>,
    pub(crate) k_bias: Option<Arc<[f32]>>,
    pub(crate) v_bias: Option<Arc<[f32]>>,
    pub(crate) exp_probs_bias: Option<Arc<[f32]>>,
    pub(crate) shexp_gate: Option<Arc<[f32]>>,
    pub(crate) mla: Option<CachedMlaLayer>,
    pub(crate) deltanet: Option<CachedDeltaNetLayer>,
    pub(crate) moe: Option<CachedMoeLayer>,
}

#[derive(Debug)]
pub(crate) struct QwenModelCache {
    pub(crate) token_embd_name: String,
    pub(crate) lm_head_name: String,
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
    let out_view = resolve_tensor(
        weights,
        "output_norm.weight",
        &["model.norm.weight", "output_hc_norm.weight"],
    )?;
    let blk0_view = resolve_tensor(
        weights,
        "blk.0.attn_norm.weight",
        &[
            "model.layers.0.input_layernorm.weight",
            "blk.0.hc_attn_norm.weight",
        ],
    )?;
    let mut fp = fnv1a_step(0xcbf2_9ce4_8422_2325, out_view.as_bytes());
    fp = fnv1a_step(fp, blk0_view.as_bytes());
    Ok(QwenCacheKey {
        arch: spec.arch,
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

fn tensor_shape_2d(view: &TensorView<'_>) -> [usize; 2] {
    let shape = view.shape();
    match shape.len() {
        0 => [0, 0],
        1 => [shape[0], 1],
        _ => [shape[0], shape[1..].iter().product()],
    }
}

fn read_tensor_all_f32(
    weights: &dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    arch: &str,
) -> Result<(Vec<f32>, [usize; 2]), K3Error> {
    let view = resolve_tensor(weights, primary, aliases)?;
    let total: usize = view.shape().iter().product();
    let dims = tensor_shape_2d(&view);
    let data = read_required_matrix_f32(weights, primary, aliases, total, arch)?;
    Ok((data, dims))
}

type CachedMlaUpProjs = (Arc<[f32]>, Arc<[f32]>);
type CachedLayerNorms = (
    Arc<[f32]>,
    Arc<[f32]>,
    Option<Arc<[f32]>>,
    Option<Arc<[f32]>>,
);

fn load_layer_mla_kv_up_projs(
    arch: &str,
    layer: usize,
    dims: MlaCacheDims,
    weights: &dyn ModelWeights,
) -> Result<CachedMlaUpProjs, K3Error> {
    let k_b_name = format!("blk.{layer}.attn_k_b.weight");
    let v_b_name = format!("blk.{layer}.attn_v_b.weight");
    if weights.contains_tensor(&k_b_name) && weights.contains_tensor(&v_b_name) {
        // GGUF attn_k_b has shape [d_nope, kv_lora_rank, n_heads]; transpose each head to
        // [d_nope, kv_lora_rank] row-major for run_mla_absorbed_attention.
        let k_raw = read_required_matrix_f32(
            weights,
            &k_b_name,
            &[],
            dims.n_heads * dims.kv_lora_rank * dims.qk_nope_head_dim,
            arch,
        )?;
        let mut k_up = vec![0.0_f32; k_raw.len()];
        let head_stride = dims.kv_lora_rank * dims.qk_nope_head_dim;
        for h in 0..dims.n_heads {
            let src = &k_raw[h * head_stride..(h + 1) * head_stride];
            let dst = &mut k_up[h * head_stride..(h + 1) * head_stride];
            for r in 0..dims.kv_lora_rank {
                for d in 0..dims.qk_nope_head_dim {
                    dst[d * dims.kv_lora_rank + r] = src[r * dims.qk_nope_head_dim + d];
                }
            }
        }
        let v_up = read_required_matrix_f32(
            weights,
            &v_b_name,
            &[],
            dims.n_heads * dims.v_head_dim * dims.kv_lora_rank,
            arch,
        )?;
        return Ok((Arc::from(k_up), Arc::from(v_up)));
    }

    let merged_kv_b_name = format!("blk.{layer}.attn_kv_b.weight");
    let hf_merged_kv_b_name = format!("model.layers.{layer}.self_attn.kv_b_proj.weight");
    if weights.contains_tensor(&merged_kv_b_name) || weights.contains_tensor(&hf_merged_kv_b_name) {
        let row_sum = dims.qk_nope_head_dim + dims.v_head_dim;
        let kv_raw = read_required_matrix_f32(
            weights,
            &merged_kv_b_name,
            &[&hf_merged_kv_b_name],
            dims.n_heads * row_sum * dims.kv_lora_rank,
            arch,
        )?;
        let mut k_up = Vec::with_capacity(dims.n_heads * dims.qk_nope_head_dim * dims.kv_lora_rank);
        let mut v_up = Vec::with_capacity(dims.n_heads * dims.v_head_dim * dims.kv_lora_rank);
        let head_stride = row_sum * dims.kv_lora_rank;
        let k_elems = dims.qk_nope_head_dim * dims.kv_lora_rank;
        for h in 0..dims.n_heads {
            let head_slice = &kv_raw[h * head_stride..(h + 1) * head_stride];
            k_up.extend_from_slice(&head_slice[..k_elems]);
            v_up.extend_from_slice(&head_slice[k_elems..]);
        }
        return Ok((Arc::from(k_up), Arc::from(v_up)));
    }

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
    Ok((k_up_proj, v_up_proj))
}

fn load_layer_mla(
    arch: &str,
    layer: usize,
    dims: MlaCacheDims,
    weights: &dyn ModelWeights,
) -> Result<CachedMlaLayer, K3Error> {
    let q_a_norm_name = format!("blk.{layer}.attn_q_a_norm.weight");
    let hf_q_a_norm_name = format!("model.layers.{layer}.self_attn.q_a_layernorm.weight");
    let q_a_norm =
        if weights.contains_tensor(&q_a_norm_name) || weights.contains_tensor(&hf_q_a_norm_name) {
            if let Some(q_rank) = dims.q_lora_rank.filter(|&rank| rank > 0) {
                Some(Arc::from(read_required_1d_f32(
                    weights,
                    &q_a_norm_name,
                    &[&hf_q_a_norm_name],
                    q_rank,
                    arch,
                )?))
            } else {
                let (vals, _) =
                    read_tensor_all_f32(weights, &q_a_norm_name, &[&hf_q_a_norm_name], arch)?;
                Some(Arc::from(vals))
            }
        } else {
            None
        };
    let kv_a_norm = Arc::from(read_required_1d_f32(
        weights,
        &format!("blk.{layer}.attn_kv_a_norm.weight"),
        &[&format!(
            "model.layers.{layer}.self_attn.kv_a_layernorm.weight"
        )],
        dims.kv_lora_rank,
        arch,
    )?);
    let (k_up_proj, v_up_proj) = load_layer_mla_kv_up_projs(arch, layer, dims, weights)?;
    Ok(CachedMlaLayer {
        q_a_norm,
        kv_a_norm,
        k_up_proj,
        v_up_proj,
    })
}

fn load_layer_deltanet(
    arch: &str,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<Option<CachedDeltaNetLayer>, K3Error> {
    let a_no_suffix = format!("blk.{layer}.ssm_a");
    let a_with_suffix = format!("blk.{layer}.ssm_a.weight");
    if !weights.contains_tensor(&a_no_suffix) && !weights.contains_tensor(&a_with_suffix) {
        return Ok(None);
    }
    let (ssm_a_vec, _) = read_tensor_all_f32(weights, &a_no_suffix, &[&a_with_suffix], arch)?;

    let dt_bias_name = format!("blk.{layer}.ssm_dt.bias");
    let ssm_dt_bias = if weights.contains_tensor(&dt_bias_name) {
        Some(Arc::from(
            read_tensor_all_f32(weights, &dt_bias_name, &[], arch)?.0,
        ))
    } else {
        None
    };

    let ssm_norm_name = format!("blk.{layer}.ssm_norm.weight");
    let ssm_norm = if weights.contains_tensor(&ssm_norm_name) {
        Some(Arc::from(
            read_tensor_all_f32(weights, &ssm_norm_name, &[], arch)?.0,
        ))
    } else {
        None
    };

    let conv_name = format!("blk.{layer}.ssm_conv1d.weight");
    let (ssm_conv1d, ssm_conv1d_shape) = if weights.contains_tensor(&conv_name) {
        let (conv_vec, conv_shape) = read_tensor_all_f32(weights, &conv_name, &[], arch)?;
        (Some(Arc::from(conv_vec)), conv_shape)
    } else {
        (None, [0, 0])
    };

    Ok(Some(CachedDeltaNetLayer::from_parts(
        layer,
        weights,
        Arc::from(ssm_a_vec),
        ssm_dt_bias,
        ssm_norm,
        ssm_conv1d,
        ssm_conv1d_shape,
    )))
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
    let q_norm_name = format!("blk.{layer}.attn_q_norm.weight");
    let hf_q_norm_name = format!("model.layers.{layer}.self_attn.q_norm.weight");
    let is_full_attn_layer = match spec.qwen35_full_interval {
        Some(interval) => {
            let force_deltanet = weights.contains_tensor(&format!("blk.{layer}.ssm_a.weight"))
                || weights.contains_tensor(&format!("blk.{layer}.ssm_a"));
            !force_deltanet
                && ((interval > 0 && (layer + 1) % interval == 0)
                    || weights.contains_tensor(&q_norm_name))
        }
        None => spec.mla.is_none(),
    };
    if !spec.use_qk_norm || spec.mla.is_some() || !is_full_attn_layer {
        return Ok((None, None));
    }
    if matches!(spec.arch, "flint" | "bailingmoe3" | "step35" | "clover_moe")
        && !weights.contains_tensor(&q_norm_name)
        && !weights.contains_tensor(&hf_q_norm_name)
    {
        return Ok((None, None));
    }
    let head_d_even = even_head_dim(spec.head_dim);
    Ok((
        Some(Arc::from(read_required_1d_f32(
            weights,
            &q_norm_name,
            &[&hf_q_norm_name],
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

fn read_optional_1d(
    weights: &dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    len: usize,
    arch: &str,
) -> Result<Option<Arc<[f32]>>, K3Error> {
    let present = weights.contains_tensor(primary)
        || aliases.iter().any(|name| weights.contains_tensor(name));
    if !present {
        return Ok(None);
    }
    Ok(Some(Arc::from(read_required_1d_f32(
        weights, primary, aliases, len, arch,
    )?)))
}

fn empty_mtp_layer_cache() -> QwenLayerCache {
    QwenLayerCache {
        is_mtp: true,
        q_proj_name: String::new(),
        k_proj_name: String::new(),
        v_proj_name: String::new(),
        o_proj_name: String::new(),
        ffn_gate_name: String::new(),
        ffn_up_name: String::new(),
        ffn_down_name: String::new(),
        fused_ffn_gate_up: None,
        attn_norm: Arc::from([]),
        ffn_norm: Arc::from([]),
        attn_post_norm: None,
        ffn_post_norm: None,
        attn_sinks: None,
        q_norm: None,
        k_norm: None,
        q_bias: None,
        k_bias: None,
        v_bias: None,
        exp_probs_bias: None,
        shexp_gate: None,
        mla: None,
        deltanet: None,
        moe: None,
    }
}

fn load_layer_norms(
    arch: &str,
    layer: usize,
    hidden_dim: usize,
    attn_norm_name: &str,
    hf_attn_norm_name: &str,
    hyper_attn_norm_name: &str,
    weights: &dyn ModelWeights,
) -> Result<CachedLayerNorms, K3Error> {
    let attn_norm = Arc::from(read_required_1d_f32(
        weights,
        attn_norm_name,
        &[hf_attn_norm_name, hyper_attn_norm_name],
        hidden_dim,
        arch,
    )?);
    let ffn_norm_name = format!("blk.{layer}.ffn_norm.weight");
    let post_attn_norm_name = format!("blk.{layer}.post_attention_norm.weight");
    let hf_post_attn_name = format!("model.layers.{layer}.post_attention_layernorm.weight");
    let hyper_ffn_norm_name = format!("blk.{layer}.hc_ffn_norm.weight");
    let ffn_norm = Arc::from(read_required_1d_f32(
        weights,
        &ffn_norm_name,
        &[
            &post_attn_norm_name,
            &hf_post_attn_name,
            &hyper_ffn_norm_name,
        ],
        hidden_dim,
        arch,
    )?);
    let attn_post_norm = if weights.contains_tensor(&ffn_norm_name) {
        read_optional_1d(weights, &post_attn_norm_name, &[], hidden_dim, arch)?
    } else {
        None
    };
    let ffn_post_norm = read_optional_1d(
        weights,
        &format!("blk.{layer}.post_mlp_norm.weight"),
        &[
            &format!("blk.{layer}.post_ffw_norm.weight"),
            &format!("blk.{layer}.ffn_post_norm.weight"),
        ],
        hidden_dim,
        arch,
    )?;
    Ok((attn_norm, ffn_norm, attn_post_norm, ffn_post_norm))
}

fn resolve_present_name(weights: &dyn ModelWeights, primary: &str, alias: &str) -> String {
    if weights.contains_tensor(primary) {
        primary.to_owned()
    } else if weights.contains_tensor(alias) {
        alias.to_owned()
    } else {
        primary.to_owned()
    }
}

struct LayerProjNames {
    q: String,
    k: String,
    v: String,
    o: String,
    gate: String,
    up: String,
    down: String,
}

fn resolve_layer_proj_names(layer: usize, weights: &dyn ModelWeights) -> LayerProjNames {
    LayerProjNames {
        q: resolve_present_name(
            weights,
            &format!("blk.{layer}.attn_q.weight"),
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
        ),
        k: resolve_present_name(
            weights,
            &format!("blk.{layer}.attn_k.weight"),
            &format!("model.layers.{layer}.self_attn.k_proj.weight"),
        ),
        v: resolve_present_name(
            weights,
            &format!("blk.{layer}.attn_v.weight"),
            &format!("model.layers.{layer}.self_attn.v_proj.weight"),
        ),
        o: resolve_present_name(
            weights,
            &format!("blk.{layer}.attn_output.weight"),
            &format!("model.layers.{layer}.self_attn.o_proj.weight"),
        ),
        gate: resolve_present_name(
            weights,
            &format!("blk.{layer}.ffn_gate.weight"),
            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
        ),
        up: resolve_present_name(
            weights,
            &format!("blk.{layer}.ffn_up.weight"),
            &format!("model.layers.{layer}.mlp.up_proj.weight"),
        ),
        down: resolve_present_name(
            weights,
            &format!("blk.{layer}.ffn_down.weight"),
            &format!("model.layers.{layer}.mlp.down_proj.weight"),
        ),
    }
}

type ExpertNameVecs = (Vec<String>, Vec<String>, Vec<String>, Vec<String>);

fn build_expert_name_vecs(
    layer: usize,
    num_experts: usize,
    use_fused_gu: bool,
    down_is_stacked: bool,
    gu_is_stacked: bool,
    weights: &dyn ModelWeights,
) -> ExpertNameVecs {
    let expert_down_names = if down_is_stacked {
        Vec::new()
    } else {
        (0..num_experts)
            .map(|e| {
                resolve_present_name(
                    weights,
                    &format!("blk.{layer}.ffn_down_exps.{e}.weight"),
                    &format!("model.layers.{layer}.mlp.experts.{e}.down_proj.weight"),
                )
            })
            .collect()
    };
    let (expert_gate_up_names, expert_gate_names, expert_up_names) = if gu_is_stacked {
        (Vec::new(), Vec::new(), Vec::new())
    } else if use_fused_gu {
        let gu = (0..num_experts)
            .map(|e| {
                resolve_present_name(
                    weights,
                    &format!("blk.{layer}.ffn_gate_up_exps.{e}.weight"),
                    &format!("model.layers.{layer}.mlp.experts.{e}.gate_up_proj.weight"),
                )
            })
            .collect();
        (gu, Vec::new(), Vec::new())
    } else {
        let g = (0..num_experts)
            .map(|e| {
                resolve_present_name(
                    weights,
                    &format!("blk.{layer}.ffn_gate_exps.{e}.weight"),
                    &format!("model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"),
                )
            })
            .collect();
        let u = (0..num_experts)
            .map(|e| {
                resolve_present_name(
                    weights,
                    &format!("blk.{layer}.ffn_up_exps.{e}.weight"),
                    &format!("model.layers.{layer}.mlp.experts.{e}.up_proj.weight"),
                )
            })
            .collect();
        (Vec::new(), g, u)
    };
    (
        expert_down_names,
        expert_gate_up_names,
        expert_gate_names,
        expert_up_names,
    )
}

pub(crate) fn build_cached_moe_layer(
    layer: usize,
    num_experts: usize,
    weights: &dyn ModelWeights,
) -> CachedMoeLayer {
    let blk_router = format!("blk.{layer}.ffn_gate_inp.weight");
    let hf_router = format!("model.layers.{layer}.mlp.gate.weight");
    let has_router = weights.contains_tensor(&blk_router) || weights.contains_tensor(&hf_router);
    let router_name = resolve_present_name(weights, &blk_router, &hf_router);
    let has_dense_ffn = weights.contains_tensor(&format!("blk.{layer}.ffn_gate.weight"))
        || weights.contains_tensor(&format!("model.layers.{layer}.mlp.gate_proj.weight"));

    let fused_gu_stack = resolve_present_name(
        weights,
        &format!("blk.{layer}.ffn_gate_up_exps.weight"),
        &format!("model.layers.{layer}.mlp.experts.gate_up_proj.weight"),
    );
    let gate_stack = resolve_present_name(
        weights,
        &format!("blk.{layer}.ffn_gate_exps.weight"),
        &format!("model.layers.{layer}.mlp.experts.gate_proj.weight"),
    );
    let up_stack = resolve_present_name(
        weights,
        &format!("blk.{layer}.ffn_up_exps.weight"),
        &format!("model.layers.{layer}.mlp.experts.up_proj.weight"),
    );
    let down_stack = resolve_present_name(
        weights,
        &format!("blk.{layer}.ffn_down_exps.weight"),
        &format!("model.layers.{layer}.mlp.experts.down_proj.weight"),
    );
    let use_fused_gu = weights.contains_tensor(&fused_gu_stack)
        || (num_experts > 0
            && (weights.contains_tensor(&format!("blk.{layer}.ffn_gate_up_exps.0.weight"))
                || weights.contains_tensor(&format!(
                    "model.layers.{layer}.mlp.experts.0.gate_up_proj.weight"
                ))));
    let down_is_stacked = weights.contains_tensor(&down_stack);
    let gu_is_stacked = if use_fused_gu {
        weights.contains_tensor(&fused_gu_stack)
    } else {
        weights.contains_tensor(&gate_stack) && weights.contains_tensor(&up_stack)
    };
    let (expert_down_names, expert_gate_up_names, expert_gate_names, expert_up_names) =
        build_expert_name_vecs(
            layer,
            num_experts,
            use_fused_gu,
            down_is_stacked,
            gu_is_stacked,
            weights,
        );

    CachedMoeLayer {
        has_router,
        has_dense_ffn,
        router_name,
        use_fused_gu,
        down_is_stacked,
        gu_is_stacked,
        fused_gu_stack,
        gate_stack,
        up_stack,
        down_stack,
        expert_down_names,
        expert_gate_up_names,
        expert_gate_names,
        expert_up_names,
        shexp_gate_name: resolve_present_name(
            weights,
            &format!("blk.{layer}.ffn_gate_shexp.weight"),
            &format!("model.layers.{layer}.mlp.shared_expert.gate_proj.weight"),
        ),
        shexp_up_name: resolve_present_name(
            weights,
            &format!("blk.{layer}.ffn_up_shexp.weight"),
            &format!("model.layers.{layer}.mlp.shared_expert.up_proj.weight"),
        ),
        shexp_down_name: resolve_present_name(
            weights,
            &format!("blk.{layer}.ffn_down_shexp.weight"),
            &format!("model.layers.{layer}.mlp.shared_expert.down_proj.weight"),
        ),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "build_layer_cache resolves both GGUF and HuggingFace tensor names for Qwen variants"
)]
fn build_layer_cache(
    spec: QwenCacheSpec,
    layer: usize,
    weights: &dyn ModelWeights,
) -> Result<QwenLayerCache, K3Error> {
    let arch = spec.arch;
    let hidden_dim = spec.hidden_dim;
    let attn_norm_name = format!("blk.{layer}.attn_norm.weight");
    let hf_attn_norm_name = format!("model.layers.{layer}.input_layernorm.weight");
    let hyper_attn_norm_name = format!("blk.{layer}.hc_attn_norm.weight");
    let is_mtp_layer = matches!(spec.arch, "qwen35" | "qwen35moe" | "qwen3next")
        && (weights.contains_tensor(&format!("blk.{layer}.nextn.eh_proj.weight"))
            || weights.contains_tensor(&format!("blk.{layer}.nextn.enorm.weight")));

    if is_mtp_layer {
        return Ok(empty_mtp_layer_cache());
    }

    let (attn_norm, ffn_norm, attn_post_norm, ffn_post_norm) = load_layer_norms(
        arch,
        layer,
        hidden_dim,
        &attn_norm_name,
        &hf_attn_norm_name,
        &hyper_attn_norm_name,
        weights,
    )?;

    let (q_bias, k_bias, v_bias) = load_layer_qkv_biases(spec, layer, weights)?;
    let (q_norm, k_norm) = load_layer_qk_norms(spec, layer, weights)?;

    let exp_probs_bias = if let Some(n_exp) = spec.num_experts {
        read_optional_1d(
            weights,
            &format!("blk.{layer}.exp_probs_b.bias"),
            &[
                &format!("blk.{layer}.exp_probs_b"),
                &format!("model.layers.{layer}.mlp.gate.e_score_correction_bias"),
            ],
            n_exp,
            arch,
        )?
    } else {
        None
    };
    let shexp_gate = read_optional_1d(
        weights,
        &format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
        &[],
        hidden_dim,
        arch,
    )?;
    let attn_sinks = read_optional_1d(
        weights,
        &format!("blk.{layer}.attn_sinks.weight"),
        &[&format!("blk.{layer}.attn_sinks")],
        spec.n_heads_q,
        arch,
    )?;

    let mla = if let Some(dims) = spec.mla {
        let load_mla = spec
            .qwen35_full_interval
            .is_none_or(|interval| interval > 0 && (layer + 1) % interval == 0);
        if load_mla {
            Some(load_layer_mla(arch, layer, dims, weights)?)
        } else {
            None
        }
    } else {
        None
    };
    let deltanet = load_layer_deltanet(arch, layer, weights)?;
    let moe = spec
        .num_experts
        .map(|n_exp| build_cached_moe_layer(layer, n_exp, weights));

    let names = resolve_layer_proj_names(layer, weights);
    let fused_ffn_gate_up = (|| {
        const MAX_FUSED_BYTES: usize = 32 * 1024 * 1024;
        if names.gate.is_empty() || names.up.is_empty() {
            return None;
        }
        let gv = weights.tensor(&names.gate).ok()?;
        let uv = weights.tensor(&names.up).ok()?;
        let q = gv.quant();
        if q == QuantType::F32 || q != uv.quant() || q.block_elements() == 0 {
            return None;
        }
        let gs = tensor_shape_2d(&gv);
        let us = tensor_shape_2d(&uv);
        let g_dim = spec.hidden_dim;
        let g_rows = if gs[0] == g_dim {
            gs[1]
        } else if gs[1] == g_dim {
            gs[0]
        } else {
            return None;
        };
        let u_rows = if us[0] == g_dim {
            us[1]
        } else if us[1] == g_dim {
            us[0]
        } else {
            return None;
        };
        if g_rows == 0 || g_rows != u_rows {
            return None;
        }
        let gb = gv.as_bytes();
        let ub = uv.as_bytes();
        let total = gb.len().checked_add(ub.len())?;
        let row_bytes = g_dim
            .checked_div(q.block_elements())?
            .checked_mul(q.block_bytes())?;
        if total == 0
            || total > MAX_FUSED_BYTES
            || gb.len() != g_rows * row_bytes
            || ub.len() != u_rows * row_bytes
        {
            return None;
        }
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(gb);
        buf.extend_from_slice(ub);
        Some((q, buf))
    })();

    Ok(QwenLayerCache {
        is_mtp: false,
        q_proj_name: names.q,
        k_proj_name: names.k,
        v_proj_name: names.v,
        o_proj_name: names.o,
        ffn_gate_name: names.gate,
        ffn_up_name: names.up,
        ffn_down_name: names.down,
        fused_ffn_gate_up,
        attn_norm,
        ffn_norm,
        attn_post_norm,
        ffn_post_norm,
        attn_sinks,
        q_norm,
        k_norm,
        q_bias,
        k_bias,
        v_bias,
        exp_probs_bias,
        shexp_gate,
        mla,
        deltanet,
        moe,
    })
}

fn build_model_cache(
    spec: QwenCacheSpec,
    weights: &dyn ModelWeights,
) -> Result<QwenModelCache, K3Error> {
    validate_model_weights_adr023(spec.arch, weights)?;
    let output_norm = Arc::from(read_required_1d_f32(
        weights,
        "output_norm.weight",
        &["model.norm.weight", "output_hc_norm.weight"],
        spec.hidden_dim,
        spec.arch,
    )?);
    let mut layers = Vec::with_capacity(spec.num_layers);
    for layer in 0..spec.num_layers {
        layers.push(build_layer_cache(spec, layer, weights)?);
    }
    let token_embd_name =
        resolve_tensor(weights, "token_embd.weight", &["model.embed_tokens.weight"])?
            .name()
            .to_owned();
    let lm_head_name = resolve_tensor(
        weights,
        "output.weight",
        &[
            "lm_head.weight",
            "token_embd.weight",
            "model.embed_tokens.weight",
        ],
    )?
    .name()
    .to_owned();
    Ok(QwenModelCache {
        token_embd_name,
        lm_head_name,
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
