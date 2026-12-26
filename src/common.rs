//! Shared fail-closed tensor hydration, `matvec_any`, Layer 0 soft-prompt conditioning,
//! and dense attention / `SwiGLU` FFN sublayers for Qwen and `DeepSeek2` recipes.

use jero_core::{ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType, TensorView};
#[cfg(not(miri))]
use rayon::prelude::*;

use crate::cache::{QwenCacheSpec, QwenLayerCache, QwenModelCache, get_or_build_model_cache};
use crate::kernels_compat::{
    PreQuantBuffers, apply_neox_rope_with_cos_sin, apply_rope, compute_rope_cos_sin_table,
    dequantize_row, dispatch_non_f32_matvec, dot_product_f32, gqa_causal_attention,
    gqa_causal_attention_prefill, is_supported_quant as compat_is_supported_quant,
    precompute_neox_inv_freq, rmsnorm, swiglu, try_matmul_prequant_parallel,
    try_matmul_quant_parallel,
};

/// Returns `true` if `quant` is supported by the Qwen / `DeepSeek2` execution backend.
#[must_use]
pub const fn is_supported_quant(quant: QuantType) -> bool {
    compat_is_supported_quant(quant)
}

/// Clamps and rounds `raw` down to a positive even head dimension (`>= 2`) for `RoPE`.
#[must_use]
pub const fn even_head_dim(raw: usize) -> usize {
    let clamped = if raw < 2 { 2 } else { raw };
    if clamped % 2 == 0 {
        clamped
    } else {
        clamped - 1
    }
}

/// Attention head geometry for grouped-query attention (`GQA`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct GqaHeadDims {
    pub(crate) n_heads_q: usize,
    pub(crate) n_heads_kv: usize,
    pub(crate) head_dim: usize,
}

/// Dense attention and `SwiGLU` feed-forward layer specification shared across recipes.
#[derive(Debug, Clone, Copy)]
pub struct DenseAttnLayerSpec {
    /// Model embedding and residual stream dimension.
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension.
    pub ffn_dim: usize,
    /// Number of query attention heads.
    pub n_heads_q: usize,
    /// Number of key/value attention heads (`GQA`/`MQA`).
    pub n_heads_kv: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Standard `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency.
    pub rope_theta: f32,
    /// Whether `attn_{q,k,v}.bias` tensors are required (`Qwen2`).
    pub use_qkv_bias: bool,
    /// Whether per-head `attn_{q,k}_norm.weight` tensors are required (`Qwen3`, `Qwen3.5`).
    pub use_qk_norm: bool,
}

pub(crate) fn bounds_err(
    tensor_name: &str,
    offset: usize,
    byte_len: usize,
    buffer_len: usize,
    reason: impl Into<String>,
) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: tensor_name.to_owned(),
        offset,
        byte_len,
        buffer_len,
        reason: reason.into(),
    }
}

pub(crate) fn resolve_tensor<'a>(
    weights: &'a dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
) -> Result<TensorView<'a>, K3Error> {
    if weights.contains_tensor(primary) {
        return weights.tensor(primary);
    }
    for &alias in aliases {
        if weights.contains_tensor(alias) {
            return weights.tensor(alias);
        }
    }
    weights.tensor(primary)
}

pub(crate) fn ensure_quant_supported(
    architecture: &str,
    view: &TensorView<'_>,
) -> Result<(), K3Error> {
    if is_supported_quant(view.quant()) {
        Ok(())
    } else {
        Err(K3Error::unsupported_tensor_quant(
            architecture,
            view.name(),
            view.quant(),
        ))
    }
}

pub(crate) fn ensure_all_finite(tensor_name: &str, data: &[f32]) -> Result<(), K3Error> {
    for (idx, &val) in data.iter().enumerate() {
        if !val.is_finite() {
            return Err(bounds_err(
                tensor_name,
                idx.saturating_mul(size_of::<f32>()),
                size_of::<f32>(),
                size_of_val(data),
                format!("non-finite f32 value ({val}) in '{tensor_name}' at index {idx}"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn decode_view_elements_f32(
    view: &TensorView<'_>,
    expected_len: usize,
    architecture: &str,
) -> Result<Vec<f32>, K3Error> {
    ensure_quant_supported(architecture, view)?;
    if expected_len == 0 || view.num_elements() != expected_len {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "tensor '{}' element count {} != expected {expected_len}",
                view.name(),
                view.num_elements()
            ),
        ));
    }

    let mut out = vec![0.0_f32; expected_len];
    if view.quant() == QuantType::F32 {
        let raw = view.as_bytes();
        let req = expected_len.saturating_mul(size_of::<f32>());
        if raw.len() < req {
            return Err(bounds_err(
                view.name(),
                view.offset(),
                req,
                raw.len(),
                format!(
                    "F32 tensor '{}' byte length {} < required {req}",
                    view.name(),
                    raw.len()
                ),
            ));
        }
        for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(size_of::<f32>())) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    } else if expected_len % view.quant().block_elements() == 0 {
        dequantize_row(view, 0, &mut out)?;
    } else {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "tensor '{}' length {expected_len} is not divisible by {} block size {}",
                view.name(),
                view.quant(),
                view.quant().block_elements()
            ),
        ));
    }

    ensure_all_finite(view.name(), &out)?;
    Ok(out)
}

pub(crate) fn read_required_1d_f32(
    weights: &dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    expected_len: usize,
    architecture: &str,
) -> Result<Vec<f32>, K3Error> {
    if expected_len == 0 {
        return Err(bounds_err(
            primary,
            0,
            0,
            0,
            format!("expected non-zero 1D length for '{primary}'"),
        ));
    }
    let view = if aliases.is_empty() {
        weights.tensor(primary)?
    } else {
        resolve_tensor(weights, primary, aliases)?
    };
    let shape = view.shape();
    let valid_1d =
        shape == [expected_len] || shape == [1, expected_len] || shape == [expected_len, 1];
    if !valid_1d {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "tensor '{}' shape {shape:?} does not match expected 1D length {expected_len}",
                view.name()
            ),
        ));
    }
    decode_view_elements_f32(&view, expected_len, architecture)
}

pub(crate) fn read_required_matrix_f32(
    weights: &dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    expected_len: usize,
    architecture: &str,
) -> Result<Vec<f32>, K3Error> {
    if expected_len == 0 {
        return Err(bounds_err(
            primary,
            0,
            0,
            0,
            format!("expected non-zero matrix length for '{primary}'"),
        ));
    }
    let view = if aliases.is_empty() {
        weights.tensor(primary)?
    } else {
        resolve_tensor(weights, primary, aliases)?
    };
    ensure_quant_supported(architecture, &view)?;
    if view.num_elements() != expected_len {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "tensor '{}' element count {} != expected {expected_len}",
                view.name(),
                view.num_elements()
            ),
        ));
    }
    if view.quant() == QuantType::F32 {
        return decode_view_elements_f32(&view, expected_len, architecture);
    }

    let block_elems = view.quant().block_elements();
    let shape = view.shape();
    let row_len = match shape {
        [d0, d1] if *d0 > 0 && expected_len % *d0 == 0 && *d0 % block_elems == 0 => *d0,
        [d0, d1] if *d1 > 0 && expected_len % *d1 == 0 && *d1 % block_elems == 0 => *d1,
        [d0, ..] if *d0 > 0 && expected_len % *d0 == 0 && *d0 % block_elems == 0 => *d0,
        _ if expected_len % block_elems == 0 => expected_len,
        _ => {
            return Err(bounds_err(
                view.name(),
                view.offset(),
                view.byte_len(),
                view.as_bytes().len(),
                format!(
                    "tensor '{}' shape {shape:?} is not divisible by {} block size {block_elems}",
                    view.name(),
                    view.quant()
                ),
            ));
        }
    };
    let row_count = expected_len / row_len;
    let mut out = vec![0.0_f32; expected_len];
    for r in 0..row_count {
        dequantize_row(&view, r, &mut out[r * row_len..(r + 1) * row_len])?;
    }
    ensure_all_finite(view.name(), &out)?;
    Ok(out)
}

fn validate_matvec_dimensions(
    weights: &TensorView<'_>,
    out_len: usize,
    in_len: usize,
) -> Result<(), K3Error> {
    if out_len == 0 || in_len == 0 {
        return Err(bounds_err(
            weights.name(),
            weights.offset(),
            weights.byte_len(),
            weights.as_bytes().len(),
            "matvec output and input slices cannot be empty",
        ));
    }
    let expected = out_len.checked_mul(in_len).ok_or_else(|| {
        bounds_err(
            weights.name(),
            weights.offset(),
            usize::MAX,
            weights.as_bytes().len(),
            "matvec dimension product overflowed usize",
        )
    })?;
    let shape = weights.shape();
    if shape.len() == 2 {
        let (d0, d1) = (shape[0], shape[1]);
        if !((d0 == in_len && d1 == out_len) || (d0 == out_len && d1 == in_len)) {
            return Err(bounds_err(
                weights.name(),
                weights.offset(),
                weights.byte_len(),
                weights.as_bytes().len(),
                format!(
                    "tensor '{}' shape [{d0}, {d1}] does not match out_len={out_len}, in_len={in_len}",
                    weights.name()
                ),
            ));
        }
    } else if weights.num_elements() != expected {
        return Err(bounds_err(
            weights.name(),
            weights.offset(),
            weights.byte_len(),
            weights.as_bytes().len(),
            format!(
                "tensor '{}' elements {} != out({out_len}) * in({in_len})",
                weights.name(),
                weights.num_elements()
            ),
        ));
    }
    Ok(())
}

fn matvec_f32(out: &mut [f32], weights: &TensorView<'_>, input: &[f32]) -> Result<(), K3Error> {
    let rows = out.len();
    let cols = input.len();
    let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
        bounds_err(
            weights.name(),
            weights.offset(),
            usize::MAX,
            weights.as_bytes().len(),
            "F32 matvec dimension overflowed usize",
        )
    })?;
    if weights.num_elements() != expected_elems {
        return Err(bounds_err(
            weights.name(),
            weights.offset(),
            weights.byte_len(),
            weights.as_bytes().len(),
            format!(
                "F32 tensor elements {} != out({rows}) * in({cols})",
                weights.num_elements()
            ),
        ));
    }
    let raw = weights.as_bytes();
    let required_bytes = expected_elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| {
            bounds_err(
                weights.name(),
                weights.offset(),
                usize::MAX,
                raw.len(),
                "F32 matvec byte length overflowed usize",
            )
        })?;
    if raw.len() < required_bytes {
        return Err(bounds_err(
            weights.name(),
            weights.offset(),
            required_bytes,
            raw.len(),
            format!(
                "F32 buffer length {} < required {required_bytes}",
                raw.len()
            ),
        ));
    }

    let mut chunk_buf = [0.0_f32; 256];
    let stride_bytes = size_of_val(input);
    for (r, out_slot) in out.iter_mut().enumerate() {
        let row_bytes = &raw[r * stride_bytes..(r + 1) * stride_bytes];
        let mut row_sum = 0.0_f32;
        let mut col = 0;
        while col < cols {
            let n = (cols - col).min(chunk_buf.len());
            for (i, dst) in chunk_buf.iter_mut().enumerate().take(n) {
                let off = (col + i) * size_of::<f32>();
                *dst = f32::from_le_bytes([
                    row_bytes[off],
                    row_bytes[off + 1],
                    row_bytes[off + 2],
                    row_bytes[off + 3],
                ]);
            }
            row_sum += dot_product_f32(&chunk_buf[..n], &input[col..col + n]);
            col += n;
        }
        *out_slot = row_sum;
    }
    Ok(())
}

fn matvec_any_slice(
    out: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    if weights.quant() == QuantType::F32 {
        matvec_f32(out, weights, input)
    } else {
        dispatch_non_f32_matvec(out, weights, input)
    }
}

/// Dispatches matrix-vector multiplication (`out = weights * input`) across all supported
/// quantization formats, fanning out independent output row slices across Rayon threads when
/// beneficial.
///
/// Supports both GGUF `[in_dim, out_dim]` and `SafeTensors` `[out_dim, in_dim]` 2D layouts.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, dimensions mismatch, or backing
/// bytes are truncated, and [`K3Error::CapabilityMismatch`] on unsupported quantization formats.
pub fn matvec_any(out: &mut [f32], weights: &TensorView<'_>, input: &[f32]) -> Result<(), K3Error> {
    validate_matvec_dimensions(weights, out.len(), input.len())?;

    if weights.quant() != QuantType::F32
        && !matches!(weights.quant(), QuantType::F16 | QuantType::BF16)
        && try_matmul_quant_parallel(out, weights, input, 1)?
    {
        return Ok(());
    }

    #[cfg(not(miri))]
    if out.len() >= 64
        && weights.shape().len() == 2
        && weights.quant().scale_trailer_bytes() == 0
        && !(cfg!(feature = "with-kernels")
            && matches!(
                weights.quant(),
                QuantType::F16 | QuantType::BF16 | QuantType::I2_S
            ))
    {
        let n_threads = rayon::current_num_threads();
        if n_threads > 1 {
            let chunk_rows = out.len().div_ceil(n_threads).clamp(16, 2048);
            let shape = weights.shape();
            if shape[1] == out.len() && shape[0] == input.len() {
                out.par_chunks_mut(chunk_rows).enumerate().try_for_each(
                    |(chunk_idx, out_chunk)| {
                        let row_start = chunk_idx * chunk_rows;
                        let chunk_view = weights.slice_rows(row_start, out_chunk.len())?;
                        matvec_any_slice(out_chunk, &chunk_view, input)
                    },
                )?;
                return Ok(());
            }
            if shape[0] == out.len()
                && shape[1] == input.len()
                && input.len() % weights.quant().block_elements() == 0
            {
                let row_bytes = (input.len() / weights.quant().block_elements())
                    * weights.quant().block_bytes();
                let raw = weights.as_bytes();
                out.par_chunks_mut(chunk_rows).enumerate().try_for_each(
                    |(chunk_idx, out_chunk)| {
                        let row_start = chunk_idx * chunk_rows;
                        let chunk_shape = [out_chunk.len(), input.len()];
                        let chunk_view = TensorView::from_bytes(
                            weights.name(),
                            weights.quant(),
                            &chunk_shape,
                            row_start * row_bytes,
                            raw,
                        )?;
                        matvec_any_slice(out_chunk, &chunk_view, input)
                    },
                )?;
                return Ok(());
            }
        }
    }

    matvec_any_slice(out, weights, input)
}

pub(crate) fn matvec_prequant_any(
    out: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
    prequant: &mut PreQuantBuffers,
) -> Result<(), K3Error> {
    validate_matvec_dimensions(weights, out.len(), input.len())?;
    if try_matmul_prequant_parallel(out, weights, input, prequant, 1)? {
        return Ok(());
    }
    matvec_any(out, weights, input)
}

pub(crate) fn matmul_prequant_any(
    out: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    prequant: &mut PreQuantBuffers,
    m: usize,
) -> Result<(), K3Error> {
    if m == 0 || out.is_empty() || inputs.is_empty() || out.len() % m != 0 || inputs.len() % m != 0
    {
        return Err(bounds_err(
            weights.name(),
            weights.offset(),
            size_of_val(out),
            size_of_val(inputs),
            format!(
                "invalid matmul dimensions: m={m}, out_len={}, in_len={}",
                out.len(),
                inputs.len()
            ),
        ));
    }
    let out_dim = out.len() / m;
    let in_dim = inputs.len() / m;
    validate_matvec_dimensions(weights, out_dim, in_dim)?;
    if try_matmul_prequant_parallel(out, weights, inputs, prequant, m)? {
        return Ok(());
    }
    if m == 1 {
        return matvec_any(out, weights, inputs);
    }
    for (out_row, in_row) in out
        .chunks_exact_mut(out_dim)
        .zip(inputs.chunks_exact(in_dim))
    {
        matvec_any(out_row, weights, in_row)?;
    }
    Ok(())
}

pub(crate) fn project_required(
    weights: &dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    input: &[f32],
    out_len: usize,
    architecture: &str,
) -> Result<Vec<f32>, K3Error> {
    let view = if aliases.is_empty() {
        weights.tensor(primary)?
    } else {
        resolve_tensor(weights, primary, aliases)?
    };
    ensure_quant_supported(architecture, &view)?;
    let mut out = vec![0.0_f32; out_len];
    matvec_any(&mut out, &view, input)?;
    Ok(out)
}

/// Selects the top-`k` experts deterministically from `router_logits` with ascending index
/// tie-breaking, returning `(expert_idx, gating_weight)` pairs.
///
/// When `normalize` is `true`, the selected top-`k` weights are renormalized to sum to `1.0`.
/// When `normalize` is `false`, raw full-router softmax probabilities are returned.
#[must_use]
pub fn select_top_k_experts(
    router_logits: &[f32],
    top_k: usize,
    normalize: bool,
) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let max_logit = router_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);

    let mut probs = Vec::with_capacity(router_logits.len());
    let mut sum_exp = 0.0_f32;
    for &logit in router_logits {
        let e = if logit.is_finite() && max_logit.is_finite() {
            (logit - max_logit).exp()
        } else {
            0.0_f32
        };
        probs.push(e);
        sum_exp += e;
    }

    if sum_exp > 0.0_f32 && sum_exp.is_finite() {
        for p in &mut probs {
            *p /= sum_exp;
        }
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "expert count fits comfortably in f32"
        )]
        let uniform = 1.0_f32 / (router_logits.len() as f32);
        probs.fill(uniform);
    }

    let mut ranked: Vec<(usize, f32, f32)> = router_logits
        .iter()
        .copied()
        .zip(probs)
        .enumerate()
        .map(|(idx, (logit, prob))| {
            let finite_logit = if logit.is_finite() {
                logit
            } else {
                f32::NEG_INFINITY
            };
            (idx, finite_logit, prob)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(ranked.len());
    let mut selected: Vec<(usize, f32)> = ranked
        .into_iter()
        .take(k)
        .map(|(idx, _, prob)| (idx, prob))
        .collect();

    if normalize {
        let selected_sum: f32 = selected.iter().map(|&(_, w)| w).sum();
        if selected_sum > 0.0_f32 && selected_sum.is_finite() {
            for (_, w) in &mut selected {
                *w /= selected_sum;
            }
        } else {
            #[expect(clippy::cast_precision_loss, reason = "top_k fits comfortably in f32")]
            let uniform = 1.0_f32 / (k as f32);
            for (_, w) in &mut selected {
                *w = uniform;
            }
        }
    }

    selected
}

/// Validates ADR-023 revision separation (`qwen2` QKV bias vs `qwen3`/`qwen3moe` QK-norm)
/// when transformer attention weight tensors are present.
///
/// Supports both GGUF (`blk.0.attn_*`) and `HuggingFace` `SafeTensors` (`model.layers.0.self_attn.*`)
/// naming conventions.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if a `qwen2` model lacks QKV biases or provides
/// QK-norm weights, or if a `qwen3`/`qwen3moe` model lacks QK-norm weights or provides QKV biases.
pub fn validate_qwen_revision_from_probe(
    architecture: &str,
    has_tensor: impl Fn(&str) -> bool,
) -> Result<(), K3Error> {
    let uses_gguf = has_tensor("blk.0.attn_q.weight");
    let uses_hf = !uses_gguf && has_tensor("model.layers.0.self_attn.q_proj.weight");
    if !uses_gguf && !uses_hf {
        return Ok(());
    }

    let (bias_flags, norm_flags) = if uses_gguf {
        (
            [
                has_tensor("blk.0.attn_q.bias"),
                has_tensor("blk.0.attn_k.bias"),
                has_tensor("blk.0.attn_v.bias"),
            ],
            [
                has_tensor("blk.0.attn_q_norm.weight"),
                has_tensor("blk.0.attn_k_norm.weight"),
            ],
        )
    } else {
        (
            [
                has_tensor("model.layers.0.self_attn.q_proj.bias"),
                has_tensor("model.layers.0.self_attn.k_proj.bias"),
                has_tensor("model.layers.0.self_attn.v_proj.bias"),
            ],
            [
                has_tensor("model.layers.0.self_attn.q_norm.weight"),
                has_tensor("model.layers.0.self_attn.k_norm.weight"),
            ],
        )
    };

    let has_all_qkv_bias = bias_flags.iter().all(|&present| present);
    let has_any_qkv_bias = bias_flags.iter().any(|&present| present);
    let has_all_qk_norm = norm_flags.iter().all(|&present| present);
    let has_any_qk_norm = norm_flags.iter().any(|&present| present);

    match architecture {
        "qwen2" if !has_all_qkv_bias || has_any_qk_norm => Err(K3Error::CapabilityMismatch {
            architecture: architecture.to_owned(),
            reason: "ADR-023 revision violation: qwen2 requires blk.0.attn_{q,k,v}.bias and forbids attn_{q,k}_norm.weight".to_owned(),
        }),
        "qwen3" | "qwen3moe" | "qwen3-embedding" if !has_all_qk_norm || has_any_qkv_bias => {
            Err(K3Error::CapabilityMismatch {
                architecture: architecture.to_owned(),
                reason: format!(
                    "ADR-023 revision violation: {architecture} requires blk.0.attn_{{q,k}}_norm.weight and forbids attn_{{q,k,v}}.bias"
                ),
            })
        }
        _ => Ok(()),
    }
}

pub(crate) fn validate_model_weights_adr023(
    architecture: &str,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    validate_qwen_revision_from_probe(architecture, |name| weights.contains_tensor(name))
}

pub(crate) fn validate_model_quant_and_adr023(
    architecture_id: &str,
    supports_quant: impl Fn(QuantType) -> bool,
    metadata: &ModelMetadata,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    for desc in metadata.tensors() {
        if !supports_quant(desc.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                metadata.architecture(),
                desc.name(),
                desc.quant(),
            ));
        }
        if weights.tensor_count() > 0
            && let Ok(view) = weights.tensor(desc.name())
            && !supports_quant(view.quant())
        {
            return Err(K3Error::unsupported_tensor_quant(
                metadata.architecture(),
                view.name(),
                view.quant(),
            ));
        }
    }
    validate_model_weights_adr023(architecture_id, weights)
}

/// Applies standard `RMSNorm` (`output = input / sqrt(mean(input^2) + eps) * weight`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slice lengths are empty or mismatched, or if `eps`
/// is invalid.
pub fn rmsnorm_standard(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    rmsnorm(output, input, weight, eps)
}

pub(crate) fn apply_per_head_rmsnorm_into(
    heads: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    eps: f32,
    tmp: &mut [f32],
) -> Result<(), K3Error> {
    if head_dim == 0
        || weight.len() != head_dim
        || heads.len() % head_dim != 0
        || tmp.len() != head_dim
    {
        return Err(bounds_err(
            "qk_norm",
            0,
            size_of_val(heads),
            size_of_val(weight),
            format!(
                "invalid per-head rmsnorm dimensions: heads_len={}, head_dim={head_dim}, weight_len={}",
                heads.len(),
                weight.len()
            ),
        ));
    }
    for head in heads.chunks_exact_mut(head_dim) {
        rmsnorm(tmp, head, weight, eps)?;
        head.copy_from_slice(tmp);
    }
    Ok(())
}

fn apply_per_head_standard_rmsnorm(
    heads: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let mut tmp = vec![0.0_f32; head_dim];
    apply_per_head_rmsnorm_into(heads, head_dim, weight, eps, &mut tmp)
}

pub(crate) fn embed_token_named_into(
    token_id: u32,
    embd_name: &str,
    hidden: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    if hidden_dim == 0 {
        return Err(bounds_err(
            embd_name,
            0,
            0,
            0,
            "hidden_dim must be greater than zero",
        ));
    }
    let embd = weights.tensor(embd_name)?;
    ensure_quant_supported("qwen", &embd)?;

    let total_elems = embd.num_elements();
    if total_elems == 0 || total_elems % hidden_dim != 0 {
        return Err(bounds_err(
            embd.name(),
            embd.offset(),
            embd.byte_len(),
            embd.as_bytes().len(),
            format!(
                "embedding elements ({total_elems}) is not a positive multiple of hidden_dim ({hidden_dim})"
            ),
        ));
    }
    let row_count = total_elems / hidden_dim;
    let token_idx = usize::try_from(token_id).map_err(|_| {
        bounds_err(
            embd.name(),
            0,
            embd.byte_len(),
            embd.as_bytes().len(),
            format!("token_id {token_id} exceeds usize range"),
        )
    })?;
    if token_idx >= row_count {
        return Err(bounds_err(
            embd.name(),
            token_idx,
            hidden_dim.saturating_mul(size_of::<f32>()),
            embd.as_bytes().len(),
            format!("token_id {token_id} out of bounds for embedding vocab rows {row_count}"),
        ));
    }
    dequantize_row(&embd, token_idx, hidden)?;
    ensure_all_finite(embd.name(), hidden)
}

pub(crate) fn embed_token_into(
    token_id: u32,
    hidden: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    if hidden_dim == 0 {
        return Err(bounds_err(
            "token_embd.weight",
            0,
            0,
            0,
            "hidden_dim must be greater than zero",
        ));
    }
    let embd = resolve_tensor(weights, "token_embd.weight", &["model.embed_tokens.weight"])?;
    ensure_quant_supported("qwen", &embd)?;

    let total_elems = embd.num_elements();
    if total_elems == 0 || total_elems % hidden_dim != 0 {
        return Err(bounds_err(
            embd.name(),
            embd.offset(),
            embd.byte_len(),
            embd.as_bytes().len(),
            format!(
                "embedding elements ({total_elems}) is not a positive multiple of hidden_dim ({hidden_dim})"
            ),
        ));
    }
    let row_count = total_elems / hidden_dim;
    let token_idx = usize::try_from(token_id).map_err(|_| {
        bounds_err(
            embd.name(),
            0,
            embd.byte_len(),
            embd.as_bytes().len(),
            format!("token_id {token_id} exceeds usize range"),
        )
    })?;
    if token_idx >= row_count {
        return Err(bounds_err(
            embd.name(),
            token_idx,
            hidden_dim.saturating_mul(size_of::<f32>()),
            embd.as_bytes().len(),
            format!("token_id {token_id} out of bounds for embedding vocab rows {row_count}"),
        ));
    }

    dequantize_row(&embd, token_idx, hidden)?;
    ensure_all_finite(embd.name(), hidden)
}

/// Looks up and dequantizes a single token row from `token_embd.weight` (or `model.embed_tokens.weight`).
///
/// Fails closed per ADR-045 if the embedding table is missing, uses an unsupported quantization
/// format, does not match `hidden_dim`, `token_id` is out of bounds, or decoded elements are
/// non-finite.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] or [`K3Error::CapabilityMismatch`] on missing,
/// out-of-bounds, non-finite, or unsupported embedding tensors.
pub fn embed_token(
    token_id: u32,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<Vec<f32>, K3Error> {
    let mut hidden = vec![0.0_f32; hidden_dim];
    embed_token_into(token_id, &mut hidden, weights)?;
    Ok(hidden)
}

fn slice_and_matvec_lm_head(
    view: &TensorView<'_>,
    logits: &mut [f32],
    normed_final: &[f32],
    weight_rows: usize,
    is_gguf_layout: bool,
    prequant: &mut PreQuantBuffers,
) -> Result<(), K3Error> {
    if logits.len() > weight_rows {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "requested logits length {} exceeds LM head row count {weight_rows}",
                logits.len()
            ),
        ));
    }
    if logits.len() == weight_rows {
        return matvec_prequant_any(logits, view, normed_final, prequant);
    }
    if is_gguf_layout {
        let sub_view = view.slice_rows(0, logits.len())?;
        return matvec_prequant_any(logits, &sub_view, normed_final, prequant);
    }
    let hidden_dim = normed_final.len();
    let block_elems = view.quant().block_elements();
    if hidden_dim % block_elems != 0 {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "LM head hidden_dim {hidden_dim} not divisible by {} block size {block_elems}",
                view.quant()
            ),
        ));
    }
    let sliced_shape = [logits.len(), hidden_dim];
    let sub_view =
        TensorView::from_bytes(view.name(), view.quant(), &sliced_shape, 0, view.as_bytes())?;
    matvec_prequant_any(logits, &sub_view, normed_final, prequant)
}

pub(crate) fn project_lm_head_named_prequant(
    weights: &dyn ModelWeights,
    lm_head_name: &str,
    normed_final: &[f32],
    logits: &mut [f32],
    prequant: &mut PreQuantBuffers,
) -> Result<(), K3Error> {
    if logits.is_empty() {
        return Ok(());
    }
    let hidden_dim = normed_final.len();
    if hidden_dim == 0 {
        return Err(bounds_err(
            lm_head_name,
            0,
            0,
            0,
            "normed_final hidden slice cannot be empty",
        ));
    }

    let view = weights.tensor(lm_head_name)?;
    ensure_quant_supported("qwen", &view)?;

    let shape = view.shape();
    if shape.len() != 2 {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "LM head tensor '{}' must be 2D, got shape {shape:?}",
                view.name()
            ),
        ));
    }

    prequant.begin_batch(1, hidden_dim);
    if shape[0] == hidden_dim && shape[1] > 0 {
        return slice_and_matvec_lm_head(&view, logits, normed_final, shape[1], true, prequant);
    }
    if shape[1] == hidden_dim && shape[0] > 0 {
        return slice_and_matvec_lm_head(&view, logits, normed_final, shape[0], false, prequant);
    }

    Err(bounds_err(
        view.name(),
        view.offset(),
        view.byte_len(),
        view.as_bytes().len(),
        format!(
            "LM head tensor '{}' shape {shape:?} incompatible with hidden_dim={hidden_dim}",
            view.name()
        ),
    ))
}

pub(crate) fn project_lm_head_prequant(
    weights: &dyn ModelWeights,
    normed_final: &[f32],
    logits: &mut [f32],
    prequant: &mut PreQuantBuffers,
) -> Result<(), K3Error> {
    if logits.is_empty() {
        return Ok(());
    }
    let hidden_dim = normed_final.len();
    if hidden_dim == 0 {
        return Err(bounds_err(
            "output.weight",
            0,
            0,
            0,
            "normed_final hidden slice cannot be empty",
        ));
    }

    let view = resolve_tensor(
        weights,
        "output.weight",
        &[
            "lm_head.weight",
            "token_embd.weight",
            "model.embed_tokens.weight",
        ],
    )?;
    ensure_quant_supported("qwen", &view)?;

    let shape = view.shape();
    if shape.len() != 2 {
        return Err(bounds_err(
            view.name(),
            view.offset(),
            view.byte_len(),
            view.as_bytes().len(),
            format!(
                "LM head tensor '{}' must be 2D, got shape {shape:?}",
                view.name()
            ),
        ));
    }

    prequant.begin_batch(1, hidden_dim);
    if shape[0] == hidden_dim && shape[1] > 0 {
        return slice_and_matvec_lm_head(&view, logits, normed_final, shape[1], true, prequant);
    }
    if shape[1] == hidden_dim && shape[0] > 0 {
        return slice_and_matvec_lm_head(&view, logits, normed_final, shape[0], false, prequant);
    }

    Err(bounds_err(
        view.name(),
        view.offset(),
        view.byte_len(),
        view.as_bytes().len(),
        format!(
            "LM head tensor '{}' shape {shape:?} incompatible with hidden_dim={hidden_dim}",
            view.name()
        ),
    ))
}

/// Projects `normed_final` through `output.weight` / `lm_head.weight` or tied `token_embd.weight` /
/// `model.embed_tokens.weight` into `logits`.
///
/// Returns `Ok(())` immediately if `logits` is empty (e.g. intermediate prefill chunks where
/// logits materialization is skipped). Otherwise enforces ADR-045 fail-closed lookup and supports
/// zero-copy row slicing when the weight table has more rows than `logits.len()`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] or [`K3Error::CapabilityMismatch`] if the LM head
/// tensor is missing, dimension-mismatched, or uses an unsupported quantization format.
pub fn project_lm_head(
    weights: &dyn ModelWeights,
    normed_final: &[f32],
    logits: &mut [f32],
) -> Result<(), K3Error> {
    let mut prequant = PreQuantBuffers::with_capacity(normed_final.len());
    project_lm_head_prequant(weights, normed_final, logits, &mut prequant)
}

/// Adds `bias_name` to `target` if the tensor is present in `weights`, failing closed if the
/// tensor exists with invalid dimensions, unsupported quantization, or non-finite values.
///
/// # Errors
///
/// Returns [`K3Error`] if `bias_name` exists in `weights` but fails bounds, quantization, or
/// finiteness validation.
pub fn add_bias_if_present(
    target: &mut [f32],
    weights: &dyn ModelWeights,
    bias_name: &str,
) -> Result<(), K3Error> {
    if !weights.contains_tensor(bias_name) {
        return Ok(());
    }
    let bias = read_required_1d_f32(weights, bias_name, &[], target.len(), "qwen")?;
    for (dst, &b) in target.iter_mut().zip(bias.iter()) {
        *dst += b;
    }
    Ok(())
}

pub(crate) fn add_required_bias(
    target: &mut [f32],
    weights: &dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    architecture: &str,
) -> Result<(), K3Error> {
    let bias = read_required_1d_f32(weights, primary, aliases, target.len(), architecture)?;
    for (dst, &b) in target.iter_mut().zip(bias.iter()) {
        *dst += b;
    }
    Ok(())
}

fn run_gqa_causal_with_cache_scaled(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    layer_kv: &mut [f32],
    pos: usize,
    dims: GqaHeadDims,
    attn_scale_override: Option<f32>,
) -> Result<Vec<f32>, K3Error> {
    let q_dim = q.len();
    let kv_dim = k.len();
    if kv_dim == 0 || dims.head_dim == 0 || dims.n_heads_q == 0 || dims.n_heads_kv == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen".to_owned(),
            reason: "GQA attention requires non-zero head geometry and kv_dim".to_owned(),
        });
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim fits comfortably in f32"
    )]
    let scale = attn_scale_override.unwrap_or_else(|| 1.0_f32 / (dims.head_dim as f32).sqrt());
    let mut attn_out = vec![0.0_f32; q_dim];

    let slot_stride = 2 * kv_dim;
    let capacity_slots = layer_kv.len() / slot_stride;
    if capacity_slots == 0 {
        return Err(bounds_err(
            "kv_cache",
            0,
            slot_stride.saturating_mul(size_of::<f32>()),
            size_of_val(layer_kv),
            format!(
                "layer KV cache length {} floats is smaller than 1 token slot ({slot_stride} floats)",
                layer_kv.len()
            ),
        ));
    }

    let slot = pos % capacity_slots;
    let active_len = (pos + 1).min(capacity_slots);
    let ring_elems = capacity_slots * kv_dim;
    let (k_ring, v_ring) = layer_kv[..2 * ring_elems].split_at_mut(ring_elems);
    k_ring[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(k);
    v_ring[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(v);
    gqa_causal_attention(
        &mut attn_out,
        q,
        &k_ring[..active_len * kv_dim],
        &v_ring[..active_len * kv_dim],
        dims.n_heads_q,
        dims.n_heads_kv,
        dims.head_dim,
        active_len,
        scale,
    )?;
    Ok(attn_out)
}

/// Runs a dense `SwiGLU` feed-forward block (`gate`, `up`, `down`) for `layer`.
///
/// # Errors
///
/// Returns [`K3Error`] if `hidden_dim == 0`, `ffn_dim == 0`, `norm_ffn_in.len() != hidden_dim`,
/// any required weight tensor is missing or mismatched, or kernel execution fails.
pub fn run_dense_swiglu_ffn(
    layer: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    norm_ffn_in: &[f32],
    weights: &dyn ModelWeights,
) -> Result<Vec<f32>, K3Error> {
    if hidden_dim == 0 || ffn_dim == 0 || norm_ffn_in.len() != hidden_dim {
        return Err(bounds_err(
            "ffn",
            0,
            size_of_val(norm_ffn_in),
            hidden_dim.saturating_mul(size_of::<f32>()),
            format!(
                "invalid dense FFN dimensions: hidden_dim={hidden_dim}, ffn_dim={ffn_dim}, input_len={}",
                norm_ffn_in.len()
            ),
        ));
    }
    let gate = project_required(
        weights,
        &format!("blk.{layer}.ffn_gate.weight"),
        &[&format!("model.layers.{layer}.mlp.gate_proj.weight")],
        norm_ffn_in,
        ffn_dim,
        "qwen",
    )?;
    let up = project_required(
        weights,
        &format!("blk.{layer}.ffn_up.weight"),
        &[&format!("model.layers.{layer}.mlp.up_proj.weight")],
        norm_ffn_in,
        ffn_dim,
        "qwen",
    )?;
    let mut act = vec![0.0_f32; ffn_dim];
    swiglu(&mut act, &gate, &up)?;
    project_required(
        weights,
        &format!("blk.{layer}.ffn_down.weight"),
        &[&format!("model.layers.{layer}.mlp.down_proj.weight")],
        &act,
        hidden_dim,
        "qwen",
    )
}

pub(crate) const PREFILL_CHUNK_TOKENS: usize = 512;

pub(crate) struct QwenDecodeScratch {
    pub(crate) hidden: Vec<f32>,
    pub(crate) norm_hidden: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) proj_attn: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) act: Vec<f32>,
    pub(crate) ffn_out: Vec<f32>,
    pub(crate) head_tmp: Vec<f32>,
    pub(crate) prequant: PreQuantBuffers,
    pub(crate) scores_scratch: Vec<f32>,
    pub(crate) rope_inv_key: (usize, u32),
    pub(crate) rope_inv_freq: Vec<f32>,
    pub(crate) rope_cos_key: (usize, usize, u32),
    pub(crate) rope_cos: Vec<f32>,
    pub(crate) rope_sin: Vec<f32>,
}

impl QwenDecodeScratch {
    pub(crate) fn new(spec: DenseAttnLayerSpec) -> Self {
        let hd_even = even_head_dim(spec.head_dim);
        let q_dim = spec.n_heads_q * hd_even;
        let kv_dim = spec.n_heads_kv * hd_even;
        let max_cols = spec.hidden_dim.max(spec.ffn_dim).max(q_dim);
        Self {
            hidden: vec![0.0_f32; spec.hidden_dim],
            norm_hidden: vec![0.0_f32; spec.hidden_dim],
            q: vec![0.0_f32; q_dim],
            k: vec![0.0_f32; kv_dim],
            v: vec![0.0_f32; kv_dim],
            attn_out: vec![0.0_f32; q_dim],
            proj_attn: vec![0.0_f32; spec.hidden_dim],
            gate: vec![0.0_f32; spec.ffn_dim],
            up: vec![0.0_f32; spec.ffn_dim],
            act: vec![0.0_f32; spec.ffn_dim],
            ffn_out: vec![0.0_f32; spec.hidden_dim],
            head_tmp: vec![0.0_f32; hd_even],
            prequant: PreQuantBuffers::with_capacity(max_cols),
            scores_scratch: Vec::new(),
            rope_inv_key: (0, 0),
            rope_inv_freq: Vec::new(),
            rope_cos_key: (usize::MAX, 0, 0),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
        }
    }

    pub(crate) fn ensure_dims(&mut self, spec: DenseAttnLayerSpec) {
        let hd_even = even_head_dim(spec.head_dim);
        let q_dim = spec.n_heads_q * hd_even;
        let kv_dim = spec.n_heads_kv * hd_even;
        self.hidden.resize(spec.hidden_dim, 0.0_f32);
        self.norm_hidden.resize(spec.hidden_dim, 0.0_f32);
        self.q.resize(q_dim, 0.0_f32);
        self.k.resize(kv_dim, 0.0_f32);
        self.v.resize(kv_dim, 0.0_f32);
        self.attn_out.resize(q_dim, 0.0_f32);
        self.proj_attn.resize(spec.hidden_dim, 0.0_f32);
        self.gate.resize(spec.ffn_dim, 0.0_f32);
        self.up.resize(spec.ffn_dim, 0.0_f32);
        self.act.resize(spec.ffn_dim, 0.0_f32);
        self.ffn_out.resize(spec.hidden_dim, 0.0_f32);
        self.head_tmp.resize(hd_even, 0.0_f32);
    }
}

std::thread_local! {
    static QWEN_DECODE_SCRATCH: std::cell::RefCell<Option<QwenDecodeScratch>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_qwen_decode_scratch<T>(
    spec: DenseAttnLayerSpec,
    f: impl FnOnce(&mut QwenDecodeScratch) -> Result<T, K3Error>,
) -> Result<T, K3Error> {
    let mut scratch = QWEN_DECODE_SCRATCH
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| QwenDecodeScratch::new(spec));
    scratch.ensure_dims(spec);
    let res = f(&mut scratch);
    QWEN_DECODE_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(scratch);
        }
    });
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "caches NeoX inverse frequencies and per-token cos/sin tables across layers"
)]
fn apply_neox_rope_qk_cached(
    q: &mut [f32],
    k: &mut [f32],
    head_dim: usize,
    pos: usize,
    theta: f32,
    inv_key: &mut (usize, u32),
    inv_freq: &mut Vec<f32>,
    cos_key: &mut (usize, usize, u32),
    cos: &mut Vec<f32>,
    sin: &mut Vec<f32>,
) -> Result<(), K3Error> {
    let half = head_dim / 2;
    let theta_bits = theta.to_bits();
    if *inv_key != (head_dim, theta_bits) || inv_freq.len() != half {
        *inv_freq = precompute_neox_inv_freq(head_dim, theta)?;
        *inv_key = (head_dim, theta_bits);
        *cos_key = (usize::MAX, 0, 0);
    }
    if *cos_key != (pos, head_dim, theta_bits) || cos.len() != half || sin.len() != half {
        cos.resize(half, 0.0_f32);
        sin.resize(half, 0.0_f32);
        compute_rope_cos_sin_table(pos, theta, inv_freq, cos, sin)?;
        *cos_key = (pos, head_dim, theta_bits);
    }
    apply_neox_rope_with_cos_sin(q, head_dim, cos, sin)?;
    apply_neox_rope_with_cos_sin(k, head_dim, cos, sin)
}

pub(crate) struct QwenBatchScratch {
    pub(crate) hidden: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) act: Vec<f32>,
    pub(crate) head_tmp: Vec<f32>,
    pub(crate) prequant: PreQuantBuffers,
    pub(crate) scores_scratch: Vec<f32>,
    pub(crate) rope_inv_key: (usize, u32),
    pub(crate) rope_inv_freq: Vec<f32>,
    pub(crate) rope_cos: Vec<f32>,
    pub(crate) rope_sin: Vec<f32>,
    pub(crate) fused_gu: Vec<f32>,
    pub(crate) dn_out_all: Vec<f32>,
    pub(crate) dn_q_all: Vec<f32>,
    pub(crate) dn_k_all: Vec<f32>,
    pub(crate) dn_v_all: Vec<f32>,
    pub(crate) dn_decay_all: Vec<f32>,
    pub(crate) dn_beta_all: Vec<f32>,
    pub(crate) dn_head_out_major: Vec<f32>,
    pub(crate) dn_combined: Vec<f32>,
    pub(crate) dn_qkv: Vec<f32>,
    pub(crate) dn_z: Vec<f32>,
    pub(crate) dn_ba: Vec<f32>,
    pub(crate) dn_beta_raw: Vec<f32>,
    pub(crate) dn_alpha_raw: Vec<f32>,
    pub(crate) full_q_combined: Vec<f32>,
    pub(crate) full_q_gate: Vec<f32>,
}

impl QwenBatchScratch {
    pub(crate) fn new(spec: DenseAttnLayerSpec, max_m: usize) -> Self {
        let hd_even = even_head_dim(spec.head_dim);
        let q_dim = spec.n_heads_q * hd_even;
        let kv_dim = spec.n_heads_kv * hd_even;
        let max_cols = spec.hidden_dim.max(spec.ffn_dim).max(q_dim);
        Self {
            hidden: vec![0.0_f32; max_m * spec.hidden_dim],
            norm: vec![0.0_f32; max_m * spec.hidden_dim],
            q: vec![0.0_f32; max_m * q_dim],
            k: vec![0.0_f32; max_m * kv_dim],
            v: vec![0.0_f32; max_m * kv_dim],
            attn_out: vec![0.0_f32; max_m * q_dim],
            proj: vec![0.0_f32; max_m * spec.hidden_dim],
            gate: vec![0.0_f32; max_m * spec.ffn_dim],
            up: vec![0.0_f32; max_m * spec.ffn_dim],
            act: vec![0.0_f32; max_m * spec.ffn_dim],
            head_tmp: vec![0.0_f32; hd_even],
            prequant: PreQuantBuffers::with_capacity(max_cols),
            scores_scratch: Vec::new(),
            rope_inv_key: (0, 0),
            rope_inv_freq: Vec::new(),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            fused_gu: Vec::new(),
            dn_out_all: Vec::new(),
            dn_q_all: Vec::new(),
            dn_k_all: Vec::new(),
            dn_v_all: Vec::new(),
            dn_decay_all: Vec::new(),
            dn_beta_all: Vec::new(),
            dn_head_out_major: Vec::new(),
            dn_combined: Vec::new(),
            dn_qkv: Vec::new(),
            dn_z: Vec::new(),
            dn_ba: Vec::new(),
            dn_beta_raw: Vec::new(),
            dn_alpha_raw: Vec::new(),
            full_q_combined: Vec::new(),
            full_q_gate: Vec::new(),
        }
    }

    pub(crate) fn ensure_dims(&mut self, spec: DenseAttnLayerSpec, max_m: usize) {
        let hd_even = even_head_dim(spec.head_dim);
        let q_dim = spec.n_heads_q * hd_even;
        let kv_dim = spec.n_heads_kv * hd_even;
        self.hidden.resize(max_m * spec.hidden_dim, 0.0_f32);
        self.norm.resize(max_m * spec.hidden_dim, 0.0_f32);
        self.q.resize(max_m * q_dim, 0.0_f32);
        self.k.resize(max_m * kv_dim, 0.0_f32);
        self.v.resize(max_m * kv_dim, 0.0_f32);
        self.attn_out.resize(max_m * q_dim, 0.0_f32);
        self.proj.resize(max_m * spec.hidden_dim, 0.0_f32);
        self.gate.resize(max_m * spec.ffn_dim, 0.0_f32);
        self.up.resize(max_m * spec.ffn_dim, 0.0_f32);
        self.act.resize(max_m * spec.ffn_dim, 0.0_f32);
        self.head_tmp.resize(hd_even, 0.0_f32);
    }
}

std::thread_local! {
    static QWEN_BATCH_SCRATCH: std::cell::RefCell<Option<QwenBatchScratch>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_qwen_batch_scratch<T>(
    spec: DenseAttnLayerSpec,
    max_m: usize,
    f: impl FnOnce(&mut QwenBatchScratch) -> Result<T, K3Error>,
) -> Result<T, K3Error> {
    let mut bs = QWEN_BATCH_SCRATCH
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| QwenBatchScratch::new(spec, max_m));
    bs.ensure_dims(spec, max_m);
    let res = f(&mut bs);
    QWEN_BATCH_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(bs);
        }
    });
    res
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if x < -20.0 {
        0.0_f32
    } else if x > 20.0 {
        1.0_f32
    } else {
        1.0_f32 / (1.0_f32 + (-x).exp())
    }
}

#[inline]
pub(crate) fn situ_activation(
    out: &mut [f32],
    gate: &[f32],
    up: &[f32],
    beta: f32,
    linear_beta: f32,
) -> Result<(), K3Error> {
    if out.is_empty() || out.len() != gate.len() || out.len() != up.len() {
        return Err(bounds_err(
            "situ",
            0,
            size_of_val(out),
            size_of_val(gate),
            "situ activation slices must be non-empty and equal length",
        ));
    }
    for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        let bounded_g = if beta > 0.0 {
            beta * (g / beta).tanh()
        } else {
            g
        };
        let bounded_u = if linear_beta > 0.0 {
            linear_beta * (u / linear_beta).tanh()
        } else {
            u
        };
        *dst = bounded_g * sigmoid_f32(g) * bounded_u;
    }
    Ok(())
}

pub(crate) fn l2_norm_heads_inplace(heads: &mut [f32], head_dim: usize, eps: f32) {
    if head_dim == 0 {
        return;
    }
    for head in heads.chunks_exact_mut(head_dim) {
        let sum_sq = dot_product_f32(head, head);
        let denom = (sum_sq + eps).sqrt();
        if denom > 0.0 && denom.is_finite() {
            let inv = 1.0_f32 / denom;
            for v in head {
                *v *= inv;
            }
        }
    }
}

fn add_cached_bias(buf: &mut [f32], bias: Option<&[f32]>, width: usize) {
    if let Some(b) = bias {
        for row in buf.chunks_exact_mut(width) {
            for (dst, &val) in row.iter_mut().zip(b.iter()) {
                *dst += val;
            }
        }
    }
}

pub(crate) fn apply_rope_batch(
    buf: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    start_pos: usize,
    seq_len: usize,
    theta: f32,
) -> Result<(), K3Error> {
    let stride = n_heads * head_dim;
    for (offset, tok) in buf.chunks_exact_mut(stride).enumerate() {
        apply_rope(tok, head_dim, start_pos + offset, seq_len, theta)?;
    }
    Ok(())
}

pub(crate) fn norm_rows(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    width: usize,
    eps: f32,
) -> Result<(), K3Error> {
    for (dst, src) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
        rmsnorm(dst, src, weight, eps)?;
    }
    Ok(())
}

pub(crate) fn resolve_checked_2d<'w>(
    weights: &'w dyn ModelWeights,
    primary: &str,
    aliases: &[&str],
    in_dim: usize,
    out_dim: usize,
    arch: &str,
) -> Result<TensorView<'w>, K3Error> {
    let view = if aliases.is_empty() {
        weights.tensor(primary)?
    } else {
        resolve_tensor(weights, primary, aliases)?
    };
    ensure_quant_supported(arch, &view)?;
    validate_matvec_dimensions(&view, out_dim, in_dim)?;
    Ok(view)
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched GQA KV attention handles both contiguous prefill and ring wraparound"
)]
pub(crate) fn run_gqa_causal_batched(
    spec: DenseAttnLayerSpec,
    start_pos: usize,
    m: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_out: &mut [f32],
    layer_kv: &mut [f32],
    attn_scale_override: Option<f32>,
    scores_scratch: &mut Vec<f32>,
) -> Result<(), K3Error> {
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    if kv_dim == 0 || spec.n_heads_q == 0 || spec.n_heads_kv == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen".to_owned(),
            reason: "GQA attention requires non-zero head geometry and kv_dim".to_owned(),
        });
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim fits comfortably in f32"
    )]
    let scale = attn_scale_override.unwrap_or_else(|| 1.0_f32 / (head_d_even as f32).sqrt());
    let slot_stride = 2 * kv_dim;
    let capacity_slots = layer_kv.len() / slot_stride;
    if capacity_slots == 0 {
        return Err(bounds_err(
            "kv_cache",
            0,
            slot_stride.saturating_mul(size_of::<f32>()),
            size_of_val(layer_kv),
            format!(
                "layer KV cache length {} floats is smaller than 1 token slot ({slot_stride} floats)",
                layer_kv.len()
            ),
        ));
    }

    let end_pos = start_pos + m;
    let ring_elems = capacity_slots * kv_dim;
    let (k_ring, v_ring) = layer_kv[..2 * ring_elems].split_at_mut(ring_elems);
    if end_pos <= capacity_slots {
        k_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(k);
        v_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(v);
        gqa_causal_attention_prefill(
            attn_out,
            q,
            &k_ring[..end_pos * kv_dim],
            &v_ring[..end_pos * kv_dim],
            m,
            spec.n_heads_q,
            spec.n_heads_kv,
            head_d_even,
            start_pos,
            end_pos,
            scale,
            scores_scratch,
        )
    } else {
        for t in 0..m {
            let pos = start_pos + t;
            let slot = pos % capacity_slots;
            let active_len = (pos + 1).min(capacity_slots);
            k_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&k[t * kv_dim..(t + 1) * kv_dim]);
            v_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&v[t * kv_dim..(t + 1) * kv_dim]);
            gqa_causal_attention_prefill(
                &mut attn_out[t * q_dim..(t + 1) * q_dim],
                &q[t * q_dim..(t + 1) * q_dim],
                &k_ring[..active_len * kv_dim],
                &v_ring[..active_len * kv_dim],
                1,
                spec.n_heads_q,
                spec.n_heads_kv,
                head_d_even,
                active_len - 1,
                active_len,
                scale,
                scores_scratch,
            )?;
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "projects cached QKV tensors with optional bias, fusion, and Q8_0 streaming"
)]
fn project_cached_qkv(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    layer_cache: &QwenLayerCache,
    scratch: &mut QwenDecodeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;

    let q_view = if layer_cache.q_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_q.weight"),
            &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
            hidden_dim,
            q_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.q_proj_name,
            &[],
            hidden_dim,
            q_dim,
            arch,
        )?
    };
    let k_view = if layer_cache.k_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_k.weight"),
            &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
            hidden_dim,
            kv_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.k_proj_name,
            &[],
            hidden_dim,
            kv_dim,
            arch,
        )?
    };
    let v_view = if layer_cache.v_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_v.weight"),
            &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
            hidden_dim,
            kv_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.v_proj_name,
            &[],
            hidden_dim,
            kv_dim,
            arch,
        )?
    };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    {
        let q = q_view.quant();
        let is_q8_0_grp = matches!(q, QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0)
            && k_view.quant() == q
            && v_view.quant() == q;
        let is_q8k_grp = matches!(q, QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K)
            && matches!(
                k_view.quant(),
                QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K
            )
            && matches!(
                v_view.quant(),
                QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K
            );
        if is_q8_0_grp
            && q_view.shape() == [hidden_dim, q_dim]
            && k_view.shape() == [hidden_dim, kv_dim]
            && v_view.shape() == [hidden_dim, kv_dim]
            && hidden_dim % 32 == 0
        {
            let n_blk = hidden_dim / 32;
            let mut q8_stack = [jero_kernels_rvv::BlockQ8_0::ZERO; 128];
            let mut q8_heap: Vec<jero_kernels_rvv::BlockQ8_0>;
            let q8_slice: &mut [jero_kernels_rvv::BlockQ8_0] = if n_blk <= 128 {
                &mut q8_stack[..n_blk]
            } else {
                q8_heap = vec![jero_kernels_rvv::BlockQ8_0::ZERO; n_blk];
                &mut q8_heap
            };
            jero_kernels_rvv::quantize_row_q8_0_f32(&scratch.norm_hidden, q8_slice)?;
            let mut specs = [
                (&mut scratch.q[..q_dim], q_view.as_bytes(), q_dim),
                (&mut scratch.k[..kv_dim], k_view.as_bytes(), kv_dim),
                (&mut scratch.v[..kv_dim], v_view.as_bytes(), kv_dim),
            ];
            return jero_kernels_rvv::gemv_prequant_group_q8_0(&mut specs, q, q8_slice);
        }
        if is_q8k_grp
            && q_view.shape() == [hidden_dim, q_dim]
            && k_view.shape() == [hidden_dim, kv_dim]
            && v_view.shape() == [hidden_dim, kv_dim]
            && hidden_dim % 256 == 0
        {
            let n_blk = hidden_dim / 256;
            let mut q8k_stack = [jero_kernels_rvv::BlockQ8K::ZERO; 32];
            let mut q8k_heap: Vec<jero_kernels_rvv::BlockQ8K>;
            let q8k_slice: &mut [jero_kernels_rvv::BlockQ8K] = if n_blk <= 32 {
                &mut q8k_stack[..n_blk]
            } else {
                q8k_heap = vec![jero_kernels_rvv::BlockQ8K::ZERO; n_blk];
                &mut q8k_heap
            };
            jero_kernels_rvv::quantize_row_q8_k(&scratch.norm_hidden, q8k_slice)?;
            let mut specs = [
                (&mut scratch.q[..q_dim], q_view.as_bytes(), q_dim, q),
                (
                    &mut scratch.k[..kv_dim],
                    k_view.as_bytes(),
                    kv_dim,
                    k_view.quant(),
                ),
                (
                    &mut scratch.v[..kv_dim],
                    v_view.as_bytes(),
                    kv_dim,
                    v_view.quant(),
                ),
            ];
            return jero_kernels_rvv::gemv_prequant_group_q8k(&mut specs, q8k_slice);
        }
    }
    scratch.prequant.begin_batch(1, hidden_dim);
    matvec_prequant_any(
        &mut scratch.q,
        &q_view,
        &scratch.norm_hidden,
        &mut scratch.prequant,
    )?;
    matvec_prequant_any(
        &mut scratch.k,
        &k_view,
        &scratch.norm_hidden,
        &mut scratch.prequant,
    )?;
    matvec_prequant_any(
        &mut scratch.v,
        &v_view,
        &scratch.norm_hidden,
        &mut scratch.prequant,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "cached single-token GQA attention shares PreQuantBuffers across QKV and scratch"
)]
pub(crate) fn run_dense_attention_sublayer_cached(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    seq_len: usize,
    layer_cache: &QwenLayerCache,
    scratch: &mut QwenDecodeScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    residual_scale: f32,
) -> Result<(), K3Error> {
    let _ = seq_len;
    let hidden_dim = spec.hidden_dim;
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;

    rmsnorm(
        &mut scratch.norm_hidden,
        &scratch.hidden,
        &layer_cache.attn_norm,
        spec.rms_eps,
    )?;
    project_cached_qkv(arch, spec, layer, layer_cache, scratch, weights)?;

    if spec.use_qkv_bias {
        add_cached_bias(&mut scratch.q, layer_cache.q_bias.as_deref(), q_dim);
        add_cached_bias(&mut scratch.k, layer_cache.k_bias.as_deref(), kv_dim);
        add_cached_bias(&mut scratch.v, layer_cache.v_bias.as_deref(), kv_dim);
    }
    if let (Some(qn), Some(kn)) = (&layer_cache.q_norm, &layer_cache.k_norm) {
        apply_per_head_rmsnorm_into(
            &mut scratch.q,
            head_d_even,
            qn,
            spec.rms_eps,
            &mut scratch.head_tmp,
        )?;
        apply_per_head_rmsnorm_into(
            &mut scratch.k,
            head_d_even,
            kn,
            spec.rms_eps,
            &mut scratch.head_tmp,
        )?;
    }

    apply_neox_rope_qk_cached(
        &mut scratch.q,
        &mut scratch.k,
        head_d_even,
        pos,
        spec.rope_theta,
        &mut scratch.rope_inv_key,
        &mut scratch.rope_inv_freq,
        &mut scratch.rope_cos_key,
        &mut scratch.rope_cos,
        &mut scratch.rope_sin,
    )?;

    run_gqa_causal_batched(
        spec,
        pos,
        1,
        &scratch.q,
        &scratch.k,
        &scratch.v,
        &mut scratch.attn_out,
        layer_kv,
        attn_scale_override,
        &mut scratch.scores_scratch,
    )?;

    let o_view = if layer_cache.o_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_output.weight"),
            &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
            q_dim,
            hidden_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.o_proj_name,
            &[],
            q_dim,
            hidden_dim,
            arch,
        )?
    };
    scratch.prequant.begin_batch(1, q_dim);
    matvec_prequant_any(
        &mut scratch.proj_attn,
        &o_view,
        &scratch.attn_out,
        &mut scratch.prequant,
    )?;
    for (h, &r) in scratch.hidden.iter_mut().zip(scratch.proj_attn.iter()) {
        *h += r * residual_scale;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "executes cached dense SwiGLU FFN with MPS and Q8_0/Q4_K dispatch paths"
)]
pub(crate) fn run_dense_swiglu_ffn_cached(
    layer: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    layer_cache: &QwenLayerCache,
    scratch: &mut QwenDecodeScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let gate_view = if layer_cache.ffn_gate_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_gate.weight"),
            &[&format!("model.layers.{layer}.mlp.gate_proj.weight")],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.ffn_gate_name,
            &[],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    };
    let up_view = if layer_cache.ffn_up_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_up.weight"),
            &[&format!("model.layers.{layer}.mlp.up_proj.weight")],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.ffn_up_name,
            &[],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    };
    let down_view = if layer_cache.ffn_down_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_down.weight"),
            &[&format!("model.layers.{layer}.mlp.down_proj.weight")],
            ffn_dim,
            hidden_dim,
            "qwen",
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.ffn_down_name,
            &[],
            ffn_dim,
            hidden_dim,
            "qwen",
        )?
    };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    let gu_done = {
        let gq = gate_view.quant();
        let uq = up_view.quant();
        if matches!(gq, QuantType::Q4_0 | QuantType::Q5_0 | QuantType::Q8_0)
            && uq == gq
            && gate_view.shape() == [hidden_dim, ffn_dim]
            && up_view.shape() == [hidden_dim, ffn_dim]
            && hidden_dim % 32 == 0
        {
            let n_blk = hidden_dim / 32;
            let mut q8_stack = [jero_kernels_rvv::BlockQ8_0::ZERO; 128];
            let mut q8_heap: Vec<jero_kernels_rvv::BlockQ8_0>;
            let q8_slice: &mut [jero_kernels_rvv::BlockQ8_0] = if n_blk <= 128 {
                &mut q8_stack[..n_blk]
            } else {
                q8_heap = vec![jero_kernels_rvv::BlockQ8_0::ZERO; n_blk];
                &mut q8_heap
            };
            jero_kernels_rvv::quantize_row_q8_0_f32(&scratch.norm_hidden, q8_slice)?;
            let mut specs = [
                (&mut scratch.gate[..ffn_dim], gate_view.as_bytes(), ffn_dim),
                (&mut scratch.up[..ffn_dim], up_view.as_bytes(), ffn_dim),
            ];
            jero_kernels_rvv::gemv_prequant_group_q8_0(&mut specs, gq, q8_slice)?;
            swiglu(&mut scratch.act, &scratch.gate, &scratch.up)?;
            true
        } else if matches!(gq, QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K)
            && uq == gq
            && gate_view.shape() == [hidden_dim, ffn_dim]
            && up_view.shape() == [hidden_dim, ffn_dim]
            && hidden_dim % 256 == 0
        {
            let n_blk = hidden_dim / 256;
            let mut q8k_stack = [jero_kernels_rvv::BlockQ8K::ZERO; 32];
            let mut q8k_heap: Vec<jero_kernels_rvv::BlockQ8K>;
            let q8k_slice: &mut [jero_kernels_rvv::BlockQ8K] = if n_blk <= 32 {
                &mut q8k_stack[..n_blk]
            } else {
                q8k_heap = vec![jero_kernels_rvv::BlockQ8K::ZERO; n_blk];
                &mut q8k_heap
            };
            jero_kernels_rvv::quantize_row_q8_k(&scratch.norm_hidden, q8k_slice)?;
            jero_kernels_rvv::gemv_swiglu_pair_q8k(
                &mut scratch.act[..ffn_dim],
                gate_view.as_bytes(),
                up_view.as_bytes(),
                ffn_dim,
                gq,
                q8k_slice,
            )?;
            true
        } else {
            false
        }
    };
    #[cfg(not(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    )))]
    let gu_done = false;
    if !gu_done {
        scratch.prequant.begin_batch(1, hidden_dim);
        matvec_prequant_any(
            &mut scratch.gate,
            &gate_view,
            &scratch.norm_hidden,
            &mut scratch.prequant,
        )?;
        matvec_prequant_any(
            &mut scratch.up,
            &up_view,
            &scratch.norm_hidden,
            &mut scratch.prequant,
        )?;
        swiglu(&mut scratch.act, &scratch.gate, &scratch.up)?;
    }
    scratch.prequant.begin_batch(1, ffn_dim);
    matvec_prequant_any(
        &mut scratch.ffn_out,
        &down_view,
        &scratch.act,
        &mut scratch.prequant,
    )
}

fn project_batched_qkv_and_norm(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;
    let norm = &bs.norm[..m * hidden_dim];
    let q = &mut bs.q[..m * q_dim];
    let k = &mut bs.k[..m * kv_dim];
    let v = &mut bs.v[..m * kv_dim];

    let q_view = if layer_cache.q_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_q.weight"),
            &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
            hidden_dim,
            q_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.q_proj_name,
            &[],
            hidden_dim,
            q_dim,
            arch,
        )?
    };
    let k_view = if layer_cache.k_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_k.weight"),
            &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
            hidden_dim,
            kv_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.k_proj_name,
            &[],
            hidden_dim,
            kv_dim,
            arch,
        )?
    };
    let v_view = if layer_cache.v_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_v.weight"),
            &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
            hidden_dim,
            kv_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.v_proj_name,
            &[],
            hidden_dim,
            kv_dim,
            arch,
        )?
    };
    bs.prequant.begin_batch(m, hidden_dim);
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    let qkv_mps_ok = {
        let mut specs = [(&q_view, &mut *q), (&k_view, &mut *k), (&v_view, &mut *v)];
        jero_kernels_rvv::try_mps_gemm_quant_group_nt(m, hidden_dim, norm, &mut specs)
    };
    #[cfg(not(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    )))]
    let qkv_mps_ok = false;
    if !qkv_mps_ok {
        matmul_prequant_any(q, &q_view, norm, &mut bs.prequant, m)?;
        matmul_prequant_any(k, &k_view, norm, &mut bs.prequant, m)?;
        matmul_prequant_any(v, &v_view, norm, &mut bs.prequant, m)?;
    }

    if spec.use_qkv_bias {
        add_cached_bias(q, layer_cache.q_bias.as_deref(), q_dim);
        add_cached_bias(k, layer_cache.k_bias.as_deref(), kv_dim);
        add_cached_bias(v, layer_cache.v_bias.as_deref(), kv_dim);
    }
    if let (Some(qn), Some(kn)) = (&layer_cache.q_norm, &layer_cache.k_norm) {
        apply_per_head_rmsnorm_into(q, head_d_even, qn, spec.rms_eps, &mut bs.head_tmp)?;
        apply_per_head_rmsnorm_into(k, head_d_even, kn, spec.rms_eps, &mut bs.head_tmp)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched GQA attention sublayer takes layer geometry, chunk range, cache, scratch, and KV"
)]
pub(crate) fn run_batched_dense_attention_layer(
    arch: &str,
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    chunk_start_pos: usize,
    total_seq_len: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let _ = total_seq_len;
    let hidden_dim = spec.hidden_dim;
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;

    norm_rows(
        &mut bs.norm[..m * hidden_dim],
        &bs.hidden[..m * hidden_dim],
        &layer_cache.attn_norm,
        hidden_dim,
        spec.rms_eps,
    )?;
    project_batched_qkv_and_norm(arch, spec, layer, m, layer_cache, bs, weights)?;

    let q = &mut bs.q[..m * q_dim];
    let k = &mut bs.k[..m * kv_dim];
    let v = &mut bs.v[..m * kv_dim];
    let attn_out = &mut bs.attn_out[..m * q_dim];
    let proj = &mut bs.proj[..m * hidden_dim];

    let half = head_d_even / 2;
    let theta_bits = spec.rope_theta.to_bits();
    if bs.rope_inv_key != (head_d_even, theta_bits) || bs.rope_inv_freq.len() != half {
        bs.rope_inv_freq = precompute_neox_inv_freq(head_d_even, spec.rope_theta)?;
        bs.rope_inv_key = (head_d_even, theta_bits);
    }
    bs.rope_cos.resize(half, 0.0_f32);
    bs.rope_sin.resize(half, 0.0_f32);
    for ((q_tok, k_tok), offset) in q
        .chunks_exact_mut(q_dim)
        .zip(k.chunks_exact_mut(kv_dim))
        .zip(0..m)
    {
        compute_rope_cos_sin_table(
            chunk_start_pos + offset,
            spec.rope_theta,
            &bs.rope_inv_freq,
            &mut bs.rope_cos,
            &mut bs.rope_sin,
        )?;
        apply_neox_rope_with_cos_sin(q_tok, head_d_even, &bs.rope_cos, &bs.rope_sin)?;
        apply_neox_rope_with_cos_sin(k_tok, head_d_even, &bs.rope_cos, &bs.rope_sin)?;
    }

    run_gqa_causal_batched(
        spec,
        chunk_start_pos,
        m,
        q,
        k,
        v,
        attn_out,
        layer_kv,
        None,
        &mut bs.scores_scratch,
    )?;

    let o_view = if layer_cache.o_proj_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.attn_output.weight"),
            &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
            q_dim,
            hidden_dim,
            arch,
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.o_proj_name,
            &[],
            q_dim,
            hidden_dim,
            arch,
        )?
    };
    bs.prequant.begin_batch(m, q_dim);
    matmul_prequant_any(proj, &o_view, attn_out, &mut bs.prequant, m)?;
    for (h, &r) in bs.hidden[..m * hidden_dim].iter_mut().zip(proj.iter()) {
        *h += r;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "executes batched dense SwiGLU layer with MPS and CPU fallback paths"
)]
pub(crate) fn run_batched_dense_swiglu_layer(
    spec: DenseAttnLayerSpec,
    layer: usize,
    m: usize,
    layer_cache: &QwenLayerCache,
    bs: &mut QwenBatchScratch,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let hidden_dim = spec.hidden_dim;
    let ffn_dim = spec.ffn_dim;
    let hidden = &mut bs.hidden[..m * hidden_dim];
    let norm = &mut bs.norm[..m * hidden_dim];
    let gate = &mut bs.gate[..m * ffn_dim];
    let up = &mut bs.up[..m * ffn_dim];
    let act = &mut bs.act[..m * ffn_dim];
    let proj = &mut bs.proj[..m * hidden_dim];

    norm_rows(
        norm,
        hidden,
        &layer_cache.ffn_norm,
        hidden_dim,
        spec.rms_eps,
    )?;

    let gate_view = if layer_cache.ffn_gate_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_gate.weight"),
            &[&format!("model.layers.{layer}.mlp.gate_proj.weight")],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.ffn_gate_name,
            &[],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    };
    let up_view = if layer_cache.ffn_up_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_up.weight"),
            &[&format!("model.layers.{layer}.mlp.up_proj.weight")],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.ffn_up_name,
            &[],
            hidden_dim,
            ffn_dim,
            "qwen",
        )?
    };
    let down_view = if layer_cache.ffn_down_name.is_empty() {
        resolve_checked_2d(
            weights,
            &format!("blk.{layer}.ffn_down.weight"),
            &[&format!("model.layers.{layer}.mlp.down_proj.weight")],
            ffn_dim,
            hidden_dim,
            "qwen",
        )?
    } else {
        resolve_checked_2d(
            weights,
            &layer_cache.ffn_down_name,
            &[],
            ffn_dim,
            hidden_dim,
            "qwen",
        )?
    };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if jero_kernels_rvv::try_mps_swiglu_ffn_nt(
        m, hidden_dim, ffn_dim, norm, &gate_view, &up_view, &down_view, proj,
    ) {
        for (h, &r) in hidden.iter_mut().zip(proj.iter()) {
            *h += r;
        }
        return Ok(());
    }
    bs.prequant.begin_batch(m, hidden_dim);
    let mut fused_ran = false;
    if m >= 8
        && let Some((fq, ref fbytes)) = layer_cache.fused_ffn_gate_up
    {
        let gu_rows = 2 * ffn_dim;
        let total = m * gu_rows;
        if bs.fused_gu.len() < total {
            bs.fused_gu.resize(total, 0.0_f32);
        }
        let shape = [hidden_dim, gu_rows];
        if let Ok(fv) = TensorView::from_bytes("ffn_gate_up.fused", fq, &shape, 0, fbytes) {
            matmul_prequant_any(&mut bs.fused_gu[..total], &fv, norm, &mut bs.prequant, m)?;
            for t in 0..m {
                let row = &bs.fused_gu[t * gu_rows..(t + 1) * gu_rows];
                gate[t * ffn_dim..(t + 1) * ffn_dim].copy_from_slice(&row[..ffn_dim]);
                up[t * ffn_dim..(t + 1) * ffn_dim].copy_from_slice(&row[ffn_dim..gu_rows]);
            }
            fused_ran = true;
        }
    }
    if !fused_ran {
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let gu_mps_ok = {
            let mut specs = [(&gate_view, &mut *gate), (&up_view, &mut *up)];
            jero_kernels_rvv::try_mps_gemm_quant_group_nt(m, hidden_dim, norm, &mut specs)
        };
        #[cfg(not(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        )))]
        let gu_mps_ok = false;
        if !gu_mps_ok {
            matmul_prequant_any(gate, &gate_view, norm, &mut bs.prequant, m)?;
            matmul_prequant_any(up, &up_view, norm, &mut bs.prequant, m)?;
        }
    }
    swiglu(act, gate, up)?;
    bs.prequant.begin_batch(m, ffn_dim);
    matmul_prequant_any(proj, &down_view, act, &mut bs.prequant, m)?;
    for (h, &r) in hidden.iter_mut().zip(proj.iter()) {
        *h += r;
    }
    Ok(())
}

fn validate_dense_spec(
    arch: &str,
    num_layers: usize,
    spec: DenseAttnLayerSpec,
) -> Result<(), K3Error> {
    if num_layers == 0
        || spec.hidden_dim == 0
        || spec.n_heads_q == 0
        || spec.n_heads_kv == 0
        || spec.head_dim < 2
    {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!(
                "invalid model dimensions: num_layers={num_layers}, hidden_dim={}, n_heads_q={}, n_heads_kv={}, head_dim={}",
                spec.hidden_dim, spec.n_heads_q, spec.n_heads_kv, spec.head_dim
            ),
        });
    }
    if !spec.rms_eps.is_finite() || spec.rms_eps <= 0.0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("rms_eps must be finite and positive, got {}", spec.rms_eps),
        });
    }
    Ok(())
}

pub(crate) struct PrefillBounds<'a> {
    pub(crate) soft_embeds: Option<&'a [f32]>,
    pub(crate) num_soft: usize,
    pub(crate) start_pos: usize,
    pub(crate) seq_end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct PrefillInput<'a> {
    pub(crate) soft_embeds: Option<&'a [f32]>,
    pub(crate) num_soft: usize,
    pub(crate) prompt: &'a [u32],
}

pub(crate) fn validate_prefill_bounds<'a>(
    ctx: &'a ExecutionContext<'a>,
    arch: &str,
    hidden_dim: usize,
) -> Result<PrefillBounds<'a>, K3Error> {
    let prompt = ctx
        .jump_forward_tokens()
        .unwrap_or_else(|| ctx.prompt_tokens());
    let start_pos = ctx.position();

    let (soft_embeds, num_soft) = if let Some(embeds) = ctx.soft_prompt_embeds() {
        let (n_soft, sp_dim) =
            ctx.soft_prompt_dims()
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: "soft_prompt_embeds set without soft_prompt_dims".to_owned(),
                })?;
        if sp_dim != hidden_dim {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "soft prompt embed_dim {sp_dim} does not match model hidden_dim {hidden_dim}"
                ),
            });
        }
        let expected_soft_len = n_soft.checked_mul(hidden_dim).ok_or_else(|| {
            bounds_err(
                "soft_prompt_embeds",
                0,
                usize::MAX,
                size_of_val(embeds),
                "soft prompt length overflow",
            )
        })?;
        if embeds.len() != expected_soft_len {
            return Err(bounds_err(
                "soft_prompt_embeds",
                0,
                expected_soft_len.saturating_mul(size_of::<f32>()),
                size_of_val(embeds),
                format!(
                    "soft_prompt_embeds length {} != {n_soft} * {hidden_dim}",
                    embeds.len()
                ),
            ));
        }
        ensure_all_finite("soft_prompt_embeds", embeds)?;
        (Some(embeds), n_soft)
    } else {
        (None, 0)
    };

    let total_new = num_soft
        .checked_add(prompt.len())
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: ctx.n_ctx(),
        })?;
    if total_new == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "prefill prompt_tokens cannot be empty".to_owned(),
        });
    }
    let context_limit = ctx
        .kv_geometry()
        .map_or(ctx.n_ctx(), |g| g.seq_capacity.min(ctx.n_ctx()));
    let seq_end = start_pos
        .checked_add(total_new)
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: context_limit,
        })?;
    if seq_end > context_limit {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: seq_end,
            max_context_tokens: context_limit,
        });
    }
    Ok(PrefillBounds {
        soft_embeds,
        num_soft,
        start_pos,
        seq_end,
    })
}

pub(crate) fn embed_prefill_chunk(
    dst_hidden: &mut [f32],
    input: PrefillInput<'_>,
    chunk_offset: usize,
    chunk_len: usize,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    for t in 0..chunk_len {
        let idx = chunk_offset + t;
        let dst = &mut dst_hidden[t * hidden_dim..(t + 1) * hidden_dim];
        if let Some(embeds) = input.soft_embeds
            && idx < input.num_soft
        {
            dst.copy_from_slice(&embeds[idx * hidden_dim..(idx + 1) * hidden_dim]);
        } else {
            embed_token_into(input.prompt[idx - input.num_soft], dst, weights)?;
        }
    }
    Ok(())
}

struct DenseTokenRun<'a, 'b> {
    arch: &'static str,
    num_layers: usize,
    attn: DenseAttnLayerSpec,
    pos: usize,
    seq_len: usize,
    cache: &'a QwenModelCache,
    scratch: &'a mut QwenDecodeScratch,
    kv_cache: &'a mut [f32],
    logits_out: Option<&'a mut [f32]>,
    weights: &'b dyn ModelWeights,
}

fn run_dense_single_token_cached(run: DenseTokenRun<'_, '_>) -> Result<(), K3Error> {
    let DenseTokenRun {
        arch,
        num_layers,
        attn,
        pos,
        seq_len,
        cache,
        scratch,
        kv_cache,
        logits_out,
        weights,
    } = run;
    let hidden_dim = attn.hidden_dim;
    let layer_stride = kv_cache.len() / num_layers;
    for layer in 0..num_layers {
        let layer_kv = if layer_stride > 0 {
            &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride]
        } else {
            &mut []
        };
        let layer_cache = &cache.layers[layer];
        run_dense_attention_sublayer_cached(
            arch,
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
        run_dense_swiglu_ffn_cached(
            layer,
            hidden_dim,
            attn.ffn_dim,
            layer_cache,
            scratch,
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
        project_lm_head_named_prequant(
            weights,
            &cache.lm_head_name,
            &scratch.norm_hidden,
            logits,
            &mut scratch.prequant,
        )?;
    }
    Ok(())
}

struct DenseBatchedCtx<'a, 'b> {
    arch: &'static str,
    num_layers: usize,
    attn: DenseAttnLayerSpec,
    start_pos: usize,
    seq_end: usize,
    total_new: usize,
    cache: &'a QwenModelCache,
    kv_cache: &'a mut [f32],
    weights: &'b dyn ModelWeights,
}

fn run_dense_batched_prefill(
    bc: &mut DenseBatchedCtx<'_, '_>,
    input: PrefillInput<'_>,
    mut final_logits: Option<&mut [f32]>,
) -> Result<(), K3Error> {
    let hidden_dim = bc.attn.hidden_dim;
    let total_new = bc.total_new;
    let mut bs = QwenBatchScratch::new(bc.attn, total_new.min(PREFILL_CHUNK_TOKENS));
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
            bc.weights,
        )?;
        let layer_stride = bc.kv_cache.len() / bc.num_layers;
        for layer in 0..bc.num_layers {
            let layer_kv = if layer_stride > 0 {
                &mut bc.kv_cache[layer * layer_stride..(layer + 1) * layer_stride]
            } else {
                &mut []
            };
            let layer_cache = &bc.cache.layers[layer];
            run_batched_dense_attention_layer(
                bc.arch,
                bc.attn,
                layer,
                chunk_len,
                bc.start_pos + offset,
                bc.seq_end,
                layer_cache,
                &mut bs,
                layer_kv,
                bc.weights,
            )?;
            run_batched_dense_swiglu_layer(
                bc.attn,
                layer,
                chunk_len,
                layer_cache,
                &mut bs,
                bc.weights,
            )?;
        }
        if offset + chunk_len == total_new
            && let Some(logits) = final_logits.as_deref_mut()
            && !logits.is_empty()
        {
            let last_hidden = &bs.hidden[(chunk_len - 1) * hidden_dim..chunk_len * hidden_dim];
            let normed_last = &mut bs.norm[..hidden_dim];
            rmsnorm(
                normed_last,
                last_hidden,
                &bc.cache.output_norm,
                bc.attn.rms_eps,
            )?;
            project_lm_head_prequant(bc.weights, normed_last, logits, &mut bs.prequant)?;
        }
        offset += chunk_len;
    }
    Ok(())
}

pub(crate) fn execute_standard_dense_prefill(
    arch: &'static str,
    num_layers: usize,
    attn: DenseAttnLayerSpec,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    validate_dense_spec(arch, num_layers, attn)?;

    let hidden_dim = attn.hidden_dim;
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
        QwenCacheSpec {
            arch,
            num_layers,
            hidden_dim,
            n_heads_q: attn.n_heads_q,
            n_heads_kv: attn.n_heads_kv,
            head_dim: attn.head_dim,
            use_qkv_bias: attn.use_qkv_bias,
            use_qk_norm: attn.use_qk_norm,
            qwen35_full_interval: None,
            num_experts: None,
            mla: None,
        },
        weights,
    )?;

    let compute_logits = ctx.compute_logits();
    let input = PrefillInput {
        soft_embeds: soft_owned.as_deref(),
        num_soft,
        prompt: &prompt,
    };
    let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
    let final_logits = (compute_logits && !logits_buf.is_empty()).then_some(logits_buf);
    if total_new == 1 {
        with_qwen_decode_scratch(attn, |scratch| {
            embed_prefill_chunk(&mut scratch.hidden, input, 0, 1, hidden_dim, weights)?;
            run_dense_single_token_cached(DenseTokenRun {
                arch,
                num_layers,
                attn,
                pos: start_pos,
                seq_len: seq_end,
                cache: &cache,
                scratch,
                kv_cache,
                logits_out: final_logits,
                weights,
            })
        })?;
    } else {
        run_dense_batched_prefill(
            &mut DenseBatchedCtx {
                arch,
                num_layers,
                attn,
                start_pos,
                seq_end,
                total_new,
                cache: &cache,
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

pub(crate) fn execute_standard_dense_decode(
    arch: &'static str,
    num_layers: usize,
    attn: DenseAttnLayerSpec,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    validate_dense_spec(arch, num_layers, attn)?;

    let tok = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "decode_step called without a staged decode token".to_owned(),
        })?;
    let pos = ctx.position();
    let seq_len = pos + 1;
    let hidden_dim = attn.hidden_dim;

    let cache = get_or_build_model_cache(
        QwenCacheSpec {
            arch,
            num_layers,
            hidden_dim,
            n_heads_q: attn.n_heads_q,
            n_heads_kv: attn.n_heads_kv,
            head_dim: attn.head_dim,
            use_qkv_bias: attn.use_qkv_bias,
            use_qk_norm: attn.use_qk_norm,
            qwen35_full_interval: None,
            num_experts: None,
            mla: None,
        },
        weights,
    )?;

    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
    with_qwen_decode_scratch(attn, |scratch| {
        embed_token_named_into(tok, &cache.token_embd_name, &mut scratch.hidden, weights)?;
        run_dense_single_token_cached(DenseTokenRun {
            arch,
            num_layers,
            attn,
            pos,
            seq_len,
            cache: &cache,
            scratch,
            kv_cache,
            logits_out: (!step_logits.is_empty()).then_some(step_logits),
            weights,
        })
    })?;
    ctx.advance_position(1)?;
    Ok(())
}

struct QkvTensors {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn prepare_attention_qkv(
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    seq_len: usize,
    norm_hidden: &[f32],
    weights: &dyn ModelWeights,
) -> Result<QkvTensors, K3Error> {
    let head_d_even = even_head_dim(spec.head_dim);
    let q_dim = spec.n_heads_q * head_d_even;
    let kv_dim = spec.n_heads_kv * head_d_even;

    let mut q = project_required(
        weights,
        &format!("blk.{layer}.attn_q.weight"),
        &[&format!("model.layers.{layer}.self_attn.q_proj.weight")],
        norm_hidden,
        q_dim,
        "qwen",
    )?;
    let mut k = project_required(
        weights,
        &format!("blk.{layer}.attn_k.weight"),
        &[&format!("model.layers.{layer}.self_attn.k_proj.weight")],
        norm_hidden,
        kv_dim,
        "qwen",
    )?;
    let mut v = project_required(
        weights,
        &format!("blk.{layer}.attn_v.weight"),
        &[&format!("model.layers.{layer}.self_attn.v_proj.weight")],
        norm_hidden,
        kv_dim,
        "qwen",
    )?;

    if spec.use_qkv_bias {
        add_required_bias(
            &mut q,
            weights,
            &format!("blk.{layer}.attn_q.bias"),
            &[&format!("model.layers.{layer}.self_attn.q_proj.bias")],
            "qwen2",
        )?;
        add_required_bias(
            &mut k,
            weights,
            &format!("blk.{layer}.attn_k.bias"),
            &[&format!("model.layers.{layer}.self_attn.k_proj.bias")],
            "qwen2",
        )?;
        add_required_bias(
            &mut v,
            weights,
            &format!("blk.{layer}.attn_v.bias"),
            &[&format!("model.layers.{layer}.self_attn.v_proj.bias")],
            "qwen2",
        )?;
    }

    if spec.use_qk_norm {
        let q_norm_w = read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_q_norm.weight"),
            &[&format!("model.layers.{layer}.self_attn.q_norm.weight")],
            head_d_even,
            "qwen3",
        )?;
        let k_norm_w = read_required_1d_f32(
            weights,
            &format!("blk.{layer}.attn_k_norm.weight"),
            &[&format!("model.layers.{layer}.self_attn.k_norm.weight")],
            head_d_even,
            "qwen3",
        )?;
        apply_per_head_standard_rmsnorm(&mut q, head_d_even, &q_norm_w, spec.rms_eps)?;
        apply_per_head_standard_rmsnorm(&mut k, head_d_even, &k_norm_w, spec.rms_eps)?;
    }

    apply_rope(
        &mut q,
        head_d_even,
        pos,
        seq_len.max(pos + 1),
        spec.rope_theta,
    )?;
    apply_rope(
        &mut k,
        head_d_even,
        pos,
        seq_len.max(pos + 1),
        spec.rope_theta,
    )?;
    Ok(QkvTensors { q, k, v })
}

/// Runs a dense causal `GQA` attention sublayer with optional `attn_scale_override` and
/// `residual_scale` multipliers.
///
/// # Errors
///
/// Returns [`K3Error`] if any required `RMSNorm`, Q/K/V/O projection, QKV bias, per-head QK-norm,
/// `RoPE`, attention kernel, or KV cache buffer check fails.
#[expect(
    clippy::too_many_arguments,
    reason = "shared GQA attention helper supports explicit attention_scale and residual_scale multipliers"
)]
pub fn run_dense_attention_sublayer_scaled(
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    seq_len: usize,
    hidden: &mut [f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    residual_scale: f32,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    if hidden_dim == 0 || spec.n_heads_q == 0 || spec.n_heads_kv == 0 || spec.head_dim < 2 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "qwen".to_owned(),
            reason: format!(
                "invalid DenseAttnLayerSpec geometry: hidden_dim={hidden_dim}, n_heads_q={}, n_heads_kv={}, head_dim={}",
                spec.n_heads_q, spec.n_heads_kv, spec.head_dim
            ),
        });
    }
    let attn_norm_w = read_required_1d_f32(
        weights,
        &format!("blk.{layer}.attn_norm.weight"),
        &[&format!("model.layers.{layer}.input_layernorm.weight")],
        hidden_dim,
        "qwen",
    )?;
    let mut norm_hidden = vec![0.0_f32; hidden_dim];
    rmsnorm_standard(&mut norm_hidden, hidden, &attn_norm_w, spec.rms_eps)?;

    let head_d_even = even_head_dim(spec.head_dim);
    let qkv = prepare_attention_qkv(spec, layer, pos, seq_len, &norm_hidden, weights)?;

    let attn_out = run_gqa_causal_with_cache_scaled(
        &qkv.q,
        &qkv.k,
        &qkv.v,
        layer_kv,
        pos,
        GqaHeadDims {
            n_heads_q: spec.n_heads_q,
            n_heads_kv: spec.n_heads_kv,
            head_dim: head_d_even,
        },
        attn_scale_override,
    )?;
    let proj_attn = project_required(
        weights,
        &format!("blk.{layer}.attn_output.weight"),
        &[&format!("model.layers.{layer}.self_attn.o_proj.weight")],
        &attn_out,
        hidden_dim,
        "qwen",
    )?;
    for (h, &r) in hidden.iter_mut().zip(proj_attn.iter()) {
        *h += r * residual_scale;
    }
    Ok(())
}

/// Validates and constructs Layer 0 hidden state vectors from optional `ExecutionContext::soft_prompt_embeds()`
/// followed by text tokens in `jump_forward_tokens()` or `prompt_tokens()`.
///
/// Returns `(layer0_hiddens, start_pos, seq_end)`.
pub(crate) fn collect_layer0_sequence_hidden(
    ctx: &ExecutionContext<'_>,
    architecture: &str,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
) -> Result<(Vec<Vec<f32>>, usize, usize), K3Error> {
    let prompt = ctx
        .jump_forward_tokens()
        .unwrap_or_else(|| ctx.prompt_tokens());
    let start_pos = ctx.position();

    let (soft_embeds, num_soft) = if let Some(embeds) = ctx.soft_prompt_embeds() {
        let (n_soft, sp_dim) =
            ctx.soft_prompt_dims()
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: architecture.to_owned(),
                    reason: "soft_prompt_embeds set without soft_prompt_dims".to_owned(),
                })?;
        if sp_dim != hidden_dim {
            return Err(K3Error::CapabilityMismatch {
                architecture: architecture.to_owned(),
                reason: format!(
                    "soft prompt embed_dim {sp_dim} does not match model hidden_dim {hidden_dim}"
                ),
            });
        }
        let expected_soft_len = n_soft.checked_mul(hidden_dim).ok_or_else(|| {
            bounds_err(
                "soft_prompt_embeds",
                0,
                usize::MAX,
                size_of_val(embeds),
                "soft prompt length overflow",
            )
        })?;
        if embeds.len() != expected_soft_len {
            return Err(bounds_err(
                "soft_prompt_embeds",
                0,
                expected_soft_len.saturating_mul(size_of::<f32>()),
                size_of_val(embeds),
                format!(
                    "soft_prompt_embeds length {} != {n_soft} * {hidden_dim}",
                    embeds.len()
                ),
            ));
        }
        ensure_all_finite("soft_prompt_embeds", embeds)?;
        (Some(embeds), n_soft)
    } else {
        (None, 0)
    };

    let total_new = num_soft
        .checked_add(prompt.len())
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: ctx.n_ctx(),
        })?;
    if total_new == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: architecture.to_owned(),
            reason: "prefill prompt_tokens cannot be empty".to_owned(),
        });
    }
    let context_limit = ctx
        .kv_geometry()
        .map_or(ctx.n_ctx(), |g| g.seq_capacity.min(ctx.n_ctx()));
    let seq_end = start_pos
        .checked_add(total_new)
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: context_limit,
        })?;
    if seq_end > context_limit {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: seq_end,
            max_context_tokens: context_limit,
        });
    }

    let mut hiddens = Vec::with_capacity(total_new);
    if let Some(embeds) = soft_embeds {
        for s in 0..num_soft {
            hiddens.push(embeds[s * hidden_dim..(s + 1) * hidden_dim].to_vec());
        }
    }
    for &tok in prompt {
        hiddens.push(embed_token(tok, hidden_dim, weights)?);
    }

    Ok((hiddens, start_pos, seq_end))
}

/// Shared Layer 0 soft-prompt + token prefill runner for autoregressive Qwen and `DeepSeek2`
/// recipes.
///
/// # Errors
///
/// Returns [`K3Error`] if soft-prompt dimensions mismatch `hidden_dim`, prompt is empty, context
/// bounds are exceeded, embedding lookup fails, or `step_fn` fails.
pub fn run_prefill_with_hidden<F>(
    ctx: &mut ExecutionContext<'_>,
    architecture: &str,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
    mut step_fn: F,
) -> Result<(), K3Error>
where
    F: FnMut(Vec<f32>, usize, usize, &mut [f32], &mut [f32]) -> Result<(), K3Error>,
{
    let (hiddens, start_pos, seq_end) =
        collect_layer0_sequence_hidden(ctx, architecture, hidden_dim, weights)?;
    let total_new = hiddens.len();
    let compute_logits = ctx.compute_logits();
    let logits_len = if compute_logits {
        ctx.logits().len()
    } else {
        0
    };

    for (step_idx, hidden) in hiddens.into_iter().enumerate() {
        let is_last = step_idx + 1 == total_new;
        let mut step_logits = if is_last && compute_logits {
            vec![0.0_f32; logits_len]
        } else {
            Vec::new()
        };
        step_fn(
            hidden,
            start_pos + step_idx,
            seq_end,
            ctx.kv_cache_mut(),
            &mut step_logits,
        )?;
        if is_last && compute_logits {
            ctx.logits_mut().copy_from_slice(&step_logits);
        }
    }

    ctx.advance_position(total_new)?;
    Ok(())
}

/// Shared token-ID prefill runner across prompt or jump-forward tokens.
///
/// # Errors
///
/// Returns [`K3Error`] if prompt is empty, context bounds are exceeded, or `step_fn` fails.
pub fn run_prefill_with<F>(
    ctx: &mut ExecutionContext<'_>,
    architecture: &str,
    mut step_fn: F,
) -> Result<(), K3Error>
where
    F: FnMut(u32, usize, usize, &mut [f32], &mut [f32]) -> Result<(), K3Error>,
{
    let prompt = ctx
        .jump_forward_tokens()
        .unwrap_or_else(|| ctx.prompt_tokens())
        .to_vec();
    if prompt.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: architecture.to_owned(),
            reason: "prefill prompt_tokens cannot be empty".to_owned(),
        });
    }
    let seq_len = prompt.len();
    let start_pos = ctx.position();
    let context_limit = ctx
        .kv_geometry()
        .map_or(ctx.n_ctx(), |g| g.seq_capacity.min(ctx.n_ctx()));
    let seq_end = start_pos
        .checked_add(seq_len)
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: context_limit,
        })?;
    if seq_end > context_limit {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: seq_end,
            max_context_tokens: context_limit,
        });
    }

    let compute_logits = ctx.compute_logits();
    let logits_len = if compute_logits {
        ctx.logits().len()
    } else {
        0
    };
    for (offset, &tok) in prompt.iter().enumerate() {
        let is_last = offset + 1 == seq_len;
        let mut step_logits = if is_last && compute_logits {
            vec![0.0_f32; logits_len]
        } else {
            Vec::new()
        };
        step_fn(
            tok,
            start_pos + offset,
            seq_end,
            ctx.kv_cache_mut(),
            &mut step_logits,
        )?;
        if is_last && compute_logits {
            ctx.logits_mut().copy_from_slice(&step_logits);
        }
    }
    ctx.advance_position(seq_len)?;
    Ok(())
}

/// Shared single-token decode runner consuming [`ExecutionContext::decode_token`].
///
/// # Errors
///
/// Returns [`K3Error`] if no decode token is staged, context bounds are exceeded, or `step_fn`
/// fails.
pub fn run_decode_with<F>(
    ctx: &mut ExecutionContext<'_>,
    architecture: &str,
    mut step_fn: F,
) -> Result<(), K3Error>
where
    F: FnMut(u32, usize, &mut [f32], &mut [f32]) -> Result<(), K3Error>,
{
    let tok = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: architecture.to_owned(),
            reason: "decode_step called without a staged decode token".to_owned(),
        })?;
    let pos = ctx.position();
    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
    step_fn(tok, pos, kv_cache, step_logits)?;
    ctx.advance_position(1)?;
    Ok(())
}
