//! Dense causal text & multimodal embedding recipe for `Qwen3-Embedding` (`"qwen3-embedding"`).
//!
//! Executes causal `QK-norm` `GQA` transformer layers `0..num_layers`, applies final `output_norm`,
//! extracts the final hidden sequence states, and pools + L2-normalizes directly into
//! [`ExecutionContext::embedding_output_mut`] (defaulting to [`EmbeddingPooling::LastToken`] with
//! optional Matryoshka truncation) without allocating or projecting LM-head logits.

use jero_core::{
    ArchRecipe, EmbeddingPooling, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType,
};

use crate::cache::{QwenCacheSpec, QwenModelCache, get_or_build_model_cache};
use crate::common::{
    PrefillInput, QwenBatchScratch, bounds_err, embed_prefill_chunk, ensure_all_finite,
    even_head_dim, is_supported_quant, run_batched_dense_attention_layer,
    run_batched_dense_swiglu_layer, validate_model_quant_and_adr023, validate_model_weights_adr023,
    validate_prefill_bounds,
};
use crate::kernels_compat::{pool_and_l2_normalize, rmsnorm};
use crate::qwen2::Qwen3Recipe;

/// Configuration for `QwenEmbeddingRecipe` (`"qwen3-embedding"`).
#[derive(Debug, Clone)]
pub struct QwenEmbeddingRecipe {
    /// Base `Qwen3` dense causal attention configuration (`QK-norm`, no QKV bias).
    pub base: Qwen3Recipe,
    /// Pooling mode applied when [`ExecutionContext::embedding_pooling`] is
    /// [`EmbeddingPooling::None`] (defaults to [`EmbeddingPooling::LastToken`]).
    pub default_pooling: EmbeddingPooling,
}

impl Default for QwenEmbeddingRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl QwenEmbeddingRecipe {
    /// Creates a baseline `qwen3-embedding` recipe matching `Qwen3-Embedding-0.6B` defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: Qwen3Recipe {
                num_layers: 28,
                hidden_dim: 1024,
                ffn_dim: 3072,
                n_heads_q: 16,
                n_heads_kv: 8,
                head_dim: 128,
                vocab_size: 151_669,
                rms_eps: 1e-6,
                rope_theta: 1_000_000.0,
            },
            default_pooling: EmbeddingPooling::LastToken,
        }
    }

    /// Wraps an explicit [`Qwen3Recipe`] backbone as a `qwen3-embedding` recipe using
    /// [`EmbeddingPooling::LastToken`].
    #[must_use]
    pub const fn with_base(base: Qwen3Recipe) -> Self {
        Self {
            base,
            default_pooling: EmbeddingPooling::LastToken,
        }
    }

    fn validate_recipe_config(&self) -> Result<(), K3Error> {
        let b = &self.base;
        if b.num_layers == 0
            || b.hidden_dim == 0
            || b.ffn_dim == 0
            || b.n_heads_q == 0
            || b.n_heads_kv == 0
            || b.head_dim < 2
            || b.n_heads_q % b.n_heads_kv != 0
            || !b.rms_eps.is_finite()
            || b.rms_eps <= 0.0
            || !b.rope_theta.is_finite()
            || b.rope_theta <= 0.0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "qwen3-embedding".to_owned(),
                reason: "QwenEmbeddingRecipe contains invalid zero, non-divisible, or non-finite geometry".to_owned(),
            });
        }
        Ok(())
    }

    fn resolve_pooling_and_dim(
        &self,
        ctx: &ExecutionContext<'_>,
    ) -> Result<(u8, Option<usize>, usize), K3Error> {
        let hidden_dim = self.base.hidden_dim;
        let out_slice = ctx.embedding_output().ok_or_else(|| {
            bounds_err(
                "embedding_output",
                0,
                hidden_dim.saturating_mul(size_of::<f32>()),
                0,
                "QwenEmbeddingRecipe requires ExecutionContext::with_embedding_output",
            )
        })?;

        let pooling = match ctx.embedding_pooling() {
            EmbeddingPooling::None => self.default_pooling,
            explicit => explicit,
        };
        let mode_code = pooling
            .mode_code()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "qwen3-embedding".to_owned(),
                reason: "QwenEmbeddingRecipe requires Mean, Cls, or LastToken pooling".to_owned(),
            })?;

        let matryoshka_dim = ctx.matryoshka_dim();
        let effective_dim = match matryoshka_dim {
            None => hidden_dim,
            Some(d) if d == 0 || d > hidden_dim => {
                return Err(bounds_err(
                    "embed_matryoshka_dim",
                    0,
                    d.saturating_mul(size_of::<f32>()),
                    hidden_dim.saturating_mul(size_of::<f32>()),
                    format!("matryoshka_dim ({d}) must lie within 1..={hidden_dim}"),
                ));
            }
            Some(d) => d,
        };

        if out_slice.len() < effective_dim {
            return Err(bounds_err(
                "embedding_output",
                0,
                effective_dim.saturating_mul(size_of::<f32>()),
                size_of_val(out_slice),
                format!(
                    "embedding_output len {} is smaller than required effective_dim {effective_dim}",
                    out_slice.len()
                ),
            ));
        }

        Ok((mode_code, matryoshka_dim, effective_dim))
    }

    fn run_embedding_layers_batched(
        &self,
        ctx: &mut ExecutionContext<'_>,
        cache: &QwenModelCache,
        bs: &mut QwenBatchScratch,
        span: (usize, usize, usize),
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (total_new, start_pos, seq_end) = span;
        let num_layers = self.base.num_layers;
        let attn = self.base.attn_spec();
        let kv_dim = self.base.n_heads_kv * even_head_dim(self.base.head_dim);

        let use_caller_kv = !ctx.kv_cache().is_empty();
        let caller_layer_stride = if use_caller_kv {
            let stride = ctx.kv_cache().len() / num_layers;
            let capacity_slots = stride / (2 * kv_dim).max(1);
            if capacity_slots < seq_end {
                return Err(bounds_err(
                    "kv_cache",
                    0,
                    num_layers.saturating_mul(2 * seq_end * kv_dim * size_of::<f32>()),
                    size_of_val(ctx.kv_cache()),
                    format!(
                        "caller KV cache capacity ({capacity_slots} slots/layer) < seq_end ({seq_end})"
                    ),
                ));
            }
            stride
        } else {
            if start_pos > 0 {
                return Err(bounds_err(
                    "kv_cache",
                    0,
                    num_layers.saturating_mul(2 * seq_end * kv_dim * size_of::<f32>()),
                    0,
                    format!(
                        "cannot resume causal embedding at start_position={start_pos} with an empty kv_cache"
                    ),
                ));
            }
            0
        };

        let mut transient_layer_kv = if use_caller_kv {
            Vec::new()
        } else {
            vec![0.0_f32; 2 * total_new * kv_dim]
        };

        for layer in 0..num_layers {
            let layer_kv = if use_caller_kv {
                let kv = ctx.kv_cache_mut();
                &mut kv[layer * caller_layer_stride..(layer + 1) * caller_layer_stride]
            } else {
                transient_layer_kv.fill(0.0);
                &mut transient_layer_kv[..]
            };
            let layer_cache = &cache.layers[layer];
            run_batched_dense_attention_layer(
                "qwen3-embedding",
                attn,
                layer,
                total_new,
                start_pos,
                seq_end,
                layer_cache,
                bs,
                layer_kv,
                weights,
            )?;
            run_batched_dense_swiglu_layer(attn, layer, total_new, layer_cache, bs, weights)?;
        }
        Ok(())
    }
}

impl ArchRecipe for QwenEmbeddingRecipe {
    fn architecture_id(&self) -> &'static str {
        "qwen3-embedding"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        validate_model_quant_and_adr023("qwen3", |q| self.supports_quant(q), metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_recipe_config()?;
        validate_model_weights_adr023("qwen3", weights)?;

        let hidden_dim = self.base.hidden_dim;
        let eps = self.base.rms_eps;
        let (mode_code, matryoshka_dim, effective_dim) = self.resolve_pooling_and_dim(ctx)?;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        let bounds = validate_prefill_bounds(ctx, "qwen3-embedding", hidden_dim)?;
        let (soft_owned, num_soft) = (bounds.soft_embeds.map(<[f32]>::to_vec), bounds.num_soft);
        let start_pos = bounds.start_pos;
        let seq_end = bounds.seq_end;
        let total_new = num_soft + prompt.len();

        let attn = self.base.attn_spec();
        let cache = get_or_build_model_cache(
            QwenCacheSpec {
                arch: "qwen3-embedding",
                num_layers: self.base.num_layers,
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

        let mut bs = QwenBatchScratch::new(attn, total_new);
        embed_prefill_chunk(
            &mut bs.hidden[..total_new * hidden_dim],
            PrefillInput {
                soft_embeds: soft_owned.as_deref(),
                num_soft,
                prompt: &prompt,
            },
            0,
            total_new,
            hidden_dim,
            weights,
        )?;

        self.run_embedding_layers_batched(
            ctx,
            &cache,
            &mut bs,
            (total_new, start_pos, seq_end),
            weights,
        )?;

        for step_idx in 0..total_new {
            let src = &bs.hidden[step_idx * hidden_dim..(step_idx + 1) * hidden_dim];
            let dst = &mut bs.norm[step_idx * hidden_dim..(step_idx + 1) * hidden_dim];
            rmsnorm(dst, src, &cache.output_norm, eps)?;
        }
        let hidden_seq = &bs.norm[..total_new * hidden_dim];
        ensure_all_finite("qwen3_embedding_hidden_seq", hidden_seq)?;

        let emb_out = ctx.embedding_output_mut().ok_or_else(|| {
            bounds_err(
                "embedding_output",
                0,
                effective_dim.saturating_mul(size_of::<f32>()),
                0,
                "embedding_output missing on ExecutionContext",
            )
        })?;
        if emb_out.len() > effective_dim {
            emb_out[effective_dim..].fill(0.0);
        }
        pool_and_l2_normalize(
            &mut emb_out[..effective_dim],
            hidden_seq,
            total_new,
            hidden_dim,
            mode_code,
            matryoshka_dim,
        )?;

        ctx.advance_position(total_new)?;
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "qwen3-embedding".to_owned(),
            reason:
                "qwen3-embedding is a single-pass embedding recipe and does not support decode_step"
                    .to_owned(),
        })
    }
}
