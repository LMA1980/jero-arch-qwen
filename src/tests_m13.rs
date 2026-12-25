use std::collections::BTreeMap;

use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, ModelWeights, QuantType,
    SafeTensorsFile, TensorView,
};

use super::*;

#[derive(Debug)]
struct OwnedTensor {
    quant: QuantType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

struct OwnedWeights {
    tensors: BTreeMap<String, OwnedTensor>,
    total_bytes: usize,
    allow_tied_output: bool,
}

impl OwnedWeights {
    fn new(allow_tied_output: bool) -> Self {
        Self {
            tensors: BTreeMap::new(),
            total_bytes: 0,
            allow_tied_output,
        }
    }

    fn insert_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.total_bytes += bytes.len();
        self.tensors.insert(
            name.to_owned(),
            OwnedTensor {
                quant: QuantType::F32,
                shape: shape.to_vec(),
                bytes,
            },
        );
    }

    fn insert_filled(&mut self, name: &str, shape: &[usize], val: f32) {
        let elems: usize = shape.iter().product();
        self.insert_f32(name, shape, &vec![val; elems]);
    }

    fn insert_pattern(&mut self, name: &str, shape: &[usize], scale: f32, seed: usize) {
        let elems: usize = shape.iter().product();
        let vals: Vec<f32> = (0..elems)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small synthetic test tensor")]
                let centered = ((i * 7 + seed * 3) % 19) as f32 - 9.0;
                centered * scale
            })
            .collect();
        self.insert_f32(name, shape, &vals);
    }

    fn remove(&mut self, name: &str) {
        if let Some(removed) = self.tensors.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
        }
    }
}

impl ModelWeights for OwnedWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        let resolved = if self.tensors.contains_key(name) {
            name
        } else if name == "output.weight"
            && self.allow_tied_output
            && self.tensors.contains_key("token_embd.weight")
        {
            "token_embd.weight"
        } else {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: self.total_bytes,
                reason: format!("missing tensor '{name}'"),
            });
        };
        let (resolved_name, entry) =
            self.tensors
                .get_key_value(resolved)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: self.total_bytes,
                    reason: format!("missing tensor '{name}'"),
                })?;
        let view_name = if name == "output.weight" && resolved == "token_embd.weight" {
            "output.weight"
        } else {
            resolved_name.as_str()
        };
        TensorView::from_bytes(view_name, entry.quant, &entry.shape, 0, &entry.bytes)
    }

    fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_bytes
    }
}

fn f32s_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn insert_packed_3d_moe(
    w: &mut OwnedWeights,
    layer: usize,
    hidden: usize,
    expert_ffn: usize,
    num_experts: usize,
    use_shared: bool,
    bias: Option<&[f32]>,
) {
    w.insert_pattern(
        &format!("blk.{layer}.ffn_gate_inp.weight"),
        &[hidden, num_experts],
        0.04,
        layer + 1,
    );
    w.insert_pattern(
        &format!("blk.{layer}.ffn_gate_exps.weight"),
        &[hidden, expert_ffn, num_experts],
        0.03,
        layer + 2,
    );
    w.insert_pattern(
        &format!("blk.{layer}.ffn_up_exps.weight"),
        &[hidden, expert_ffn, num_experts],
        0.025,
        layer + 3,
    );
    w.insert_pattern(
        &format!("blk.{layer}.ffn_down_exps.weight"),
        &[expert_ffn, hidden, num_experts],
        0.03,
        layer + 4,
    );
    if use_shared {
        w.insert_pattern(
            &format!("blk.{layer}.ffn_gate_shexp.weight"),
            &[hidden, expert_ffn],
            0.03,
            layer + 5,
        );
        w.insert_pattern(
            &format!("blk.{layer}.ffn_up_shexp.weight"),
            &[hidden, expert_ffn],
            0.025,
            layer + 6,
        );
        w.insert_pattern(
            &format!("blk.{layer}.ffn_down_shexp.weight"),
            &[expert_ffn, hidden],
            0.03,
            layer + 7,
        );
    }
    if let Some(b) = bias {
        w.insert_f32(&format!("blk.{layer}.exp_probs_b.bias"), &[num_experts], b);
    }
}

fn insert_hybrid_deltanet_layer(
    w: &mut OwnedWeights,
    layer: usize,
    hidden: usize,
    n_v_heads: usize,
    head_dim: usize,
) {
    let key_dim = n_v_heads * head_dim;
    let val_dim = n_v_heads * head_dim;
    let conv_dim = 2 * key_dim + val_dim;
    let d_conv = 4usize;
    w.insert_filled(&format!("blk.{layer}.attn_norm.weight"), &[hidden], 1.0);
    w.insert_pattern(
        &format!("blk.{layer}.attn_qkv.weight"),
        &[hidden, conv_dim],
        0.03,
        layer + 10,
    );
    w.insert_pattern(
        &format!("blk.{layer}.attn_gate.weight"),
        &[hidden, val_dim],
        0.03,
        layer + 11,
    );
    w.insert_pattern(
        &format!("blk.{layer}.ssm_beta.weight"),
        &[hidden, n_v_heads],
        0.04,
        layer + 12,
    );
    w.insert_pattern(
        &format!("blk.{layer}.ssm_alpha.weight"),
        &[hidden, n_v_heads],
        0.04,
        layer + 13,
    );
    w.insert_filled(&format!("blk.{layer}.ssm_a"), &[n_v_heads], -0.25);
    w.insert_filled(&format!("blk.{layer}.ssm_dt.bias"), &[n_v_heads], 0.1);
    w.insert_filled(&format!("blk.{layer}.ssm_norm.weight"), &[head_dim], 1.0);
    w.insert_pattern(
        &format!("blk.{layer}.ssm_conv1d.weight"),
        &[d_conv, conv_dim],
        0.08,
        layer + 14,
    );
    w.insert_pattern(
        &format!("blk.{layer}.ssm_out.weight"),
        &[val_dim, hidden],
        0.03,
        layer + 15,
    );
    w.insert_filled(&format!("blk.{layer}.ffn_norm.weight"), &[hidden], 1.0);
}

fn insert_full_gqa_layer(
    w: &mut OwnedWeights,
    layer: usize,
    hidden: usize,
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    with_qk_norm: bool,
) {
    let q_dim = n_heads_q * head_dim;
    let kv_dim = n_heads_kv * head_dim;
    w.insert_filled(&format!("blk.{layer}.attn_norm.weight"), &[hidden], 1.0);
    w.insert_pattern(
        &format!("blk.{layer}.attn_q.weight"),
        &[hidden, q_dim],
        0.04,
        layer + 20,
    );
    w.insert_pattern(
        &format!("blk.{layer}.attn_k.weight"),
        &[hidden, kv_dim],
        0.035,
        layer + 21,
    );
    w.insert_pattern(
        &format!("blk.{layer}.attn_v.weight"),
        &[hidden, kv_dim],
        0.03,
        layer + 22,
    );
    w.insert_pattern(
        &format!("blk.{layer}.attn_output.weight"),
        &[q_dim, hidden],
        0.04,
        layer + 23,
    );
    if with_qk_norm {
        w.insert_filled(&format!("blk.{layer}.attn_q_norm.weight"), &[head_dim], 1.0);
        w.insert_filled(&format!("blk.{layer}.attn_k_norm.weight"), &[head_dim], 1.0);
    }
    w.insert_filled(&format!("blk.{layer}.ffn_norm.weight"), &[hidden], 1.0);
}

fn build_qwen3next_synthetic(recipe: &Qwen3NextRecipe) -> OwnedWeights {
    let hidden = recipe.base.hidden_dim;
    let n_heads_q = recipe.base.n_heads_q;
    let n_heads_kv = recipe.base.n_heads_kv;
    let head_dim = recipe.base.head_dim;
    let vocab = recipe.base.vocab_size;
    let mut w = OwnedWeights::new(true);
    w.insert_pattern("token_embd.weight", &[hidden, vocab], 0.04, 1);
    w.insert_filled("output_norm.weight", &[hidden], 1.0);
    for layer in 0..recipe.base.num_layers {
        if recipe.is_full_attention_layer(layer) {
            insert_full_gqa_layer(&mut w, layer, hidden, n_heads_q, n_heads_kv, head_dim, true);
        } else {
            insert_hybrid_deltanet_layer(&mut w, layer, hidden, n_heads_q, head_dim);
        }
        insert_packed_3d_moe(
            &mut w,
            layer,
            hidden,
            recipe.expert_ffn_dim,
            recipe.num_experts,
            recipe.num_shared_experts > 0,
            None,
        );
    }
    w
}

fn small_qwen3next_recipe() -> Qwen3NextRecipe {
    Qwen3NextRecipe {
        base: Qwen35Recipe {
            num_layers: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            n_heads_q: 2,
            n_heads_kv: 2,
            head_dim: 4,
            vocab_size: 16,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            full_attention_interval: 4,
        },
        num_experts: 6,
        num_experts_per_tok: 2,
        num_shared_experts: 1,
        expert_ffn_dim: 8,
    }
}

#[test]
fn test_qwen3next_defaults_and_prefill_decode_parity() {
    let canonical = Qwen3NextRecipe::new();
    assert_eq!(canonical.architecture_id(), "qwen3next");
    assert_eq!(canonical.num_experts, 512);
    assert_eq!(canonical.num_experts_per_tok, 10);
    assert!(!canonical.is_full_attention_layer(0));
    assert!(!canonical.is_full_attention_layer(1));
    assert!(!canonical.is_full_attention_layer(2));
    assert!(canonical.is_full_attention_layer(3));

    let recipe = small_qwen3next_recipe();
    let w = build_qwen3next_synthetic(&recipe);

    let mut kv_prefill = vec![0.0_f32; 4 * 256];
    let mut logits_prefill = vec![0.0_f32; 16];
    let mut ctx_p =
        ExecutionContext::new(&[1, 3, 5], 16, &mut logits_prefill, &mut kv_prefill).unwrap();
    recipe
        .prefill_step(&mut ctx_p, &w)
        .expect("qwen3next prefill");

    let mut kv_step = vec![0.0_f32; 4 * 256];
    let mut logits_step = vec![0.0_f32; 16];
    let mut ctx_s = ExecutionContext::new(&[1], 16, &mut logits_step, &mut kv_step).unwrap();
    recipe
        .prefill_step(&mut ctx_s, &w)
        .expect("qwen3next step 0");
    ctx_s.prepare_decode(3).unwrap();
    recipe
        .decode_step(&mut ctx_s, &w)
        .expect("qwen3next step 1");
    ctx_s.prepare_decode(5).unwrap();
    recipe
        .decode_step(&mut ctx_s, &w)
        .expect("qwen3next step 2");

    assert_eq!(ctx_p.position(), 3);
    assert_eq!(ctx_s.position(), 3);
    for (i, (&a, &b)) in logits_prefill.iter().zip(logits_step.iter()).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert!(
            (a - b).abs() < 1e-4,
            "qwen3next prefill/decode mismatch at logit {i}: {a} vs {b}"
        );
    }
}

#[test]
fn test_qwen3next_active_expert_byte_spans_exact() {
    let gate_data = f32s_to_le_bytes(&vec![0.1_f32; 4 * 8 * 8]);
    let up_data = f32s_to_le_bytes(&vec![0.2_f32; 4 * 8 * 8]);
    let down_data = f32s_to_le_bytes(&vec![0.3_f32; 4 * 8 * 8]);
    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "qwen3next")],
        &[
            (
                "model.layers.1.mlp.experts.gate_proj.weight",
                QuantType::F32,
                &[4, 8, 8],
                &gate_data,
            ),
            (
                "model.layers.1.mlp.experts.up_proj.weight",
                QuantType::F32,
                &[4, 8, 8],
                &up_data,
            ),
            (
                "model.layers.1.mlp.experts.down_proj.weight",
                QuantType::F32,
                &[4, 8, 8],
                &down_data,
            ),
        ],
    );
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse safetensors");
    let st_recipe = Qwen3NextRecipe {
        num_experts: 4,
        ..small_qwen3next_recipe()
    };
    let spans = st_recipe
        .active_expert_byte_spans(&st, 1, &[2, 0])
        .expect("active_expert_byte_spans");
    assert_eq!(spans.len(), 6);
    let expert_bytes = 8 * 8 * size_of::<f32>();
    let g_base = st
        .tensor("model.layers.1.mlp.experts.gate_proj.weight")
        .unwrap()
        .offset();
    let u_base = st
        .tensor("model.layers.1.mlp.experts.up_proj.weight")
        .unwrap()
        .offset();
    let d_base = st
        .tensor("model.layers.1.mlp.experts.down_proj.weight")
        .unwrap()
        .offset();
    assert_eq!(
        spans[0],
        ActiveExpertByteSpan {
            layer: 1,
            expert_id: 2,
            byte_offset: g_base + 2 * expert_bytes,
            byte_len: expert_bytes,
        }
    );
    assert_eq!(
        spans[1],
        ActiveExpertByteSpan {
            layer: 1,
            expert_id: 2,
            byte_offset: u_base + 2 * expert_bytes,
            byte_len: expert_bytes,
        }
    );
    assert_eq!(
        spans[2],
        ActiveExpertByteSpan {
            layer: 1,
            expert_id: 2,
            byte_offset: d_base + 2 * expert_bytes,
            byte_len: expert_bytes,
        }
    );
    assert_eq!(spans[3].expert_id, 0);
    assert_eq!(spans[3].byte_offset, g_base);

    assert!(st_recipe.active_expert_byte_spans(&st, 1, &[4]).is_err());
}

#[test]
fn test_kda_step_channel_wise_decay_shortconv_and_state_layout() {
    let cfg = KimiDeltaAttentionConfig {
        num_heads: 2,
        head_k_dim: 2,
        head_v_dim: 3,
        short_conv_kernel: 2,
        norm_eps: 1e-6,
    };
    assert_eq!(cfg.key_dim(), 4);
    assert_eq!(cfg.value_dim(), 6);
    assert_eq!(cfg.conv_dim(), 14);
    assert_eq!(cfg.state_elems(), 12);
    assert_eq!(cfg.conv_hist_elems(), 14);

    // Distinct channel-wise decay on head 0 channels k=0 (0.2) vs k=1 (0.9).
    let mut state = vec![0.0_f32; cfg.state_elems()];
    state[0] = 10.0; // h=0, k=0, v=0
    state[3] = 10.0; // h=0, k=1, v=0
    let mut empty_hist = Vec::new();
    let mut out = vec![0.0_f32; cfg.value_dim()];
    let q = [1.0, 1.0, 0.0, 0.0];
    let k = [0.0, 0.0, 0.0, 0.0];
    let v = [0.0; 6];
    let decay_k = [0.2, 0.9, 1.0, 1.0];
    let beta_logits = [0.0, 0.0];
    apply_kda_step(
        &cfg,
        &mut state,
        &mut empty_hist,
        &mut out,
        &q,
        &k,
        &v,
        &decay_k,
        &beta_logits,
        None,
    )
    .expect("kda step without shortconv");
    assert!(
        (state[0] - 2.0).abs() < 1e-5,
        "expected 10*0.2=2, got {}",
        state[0]
    );
    assert!(
        (state[3] - 9.0).abs() < 1e-5,
        "expected 10*0.9=9, got {}",
        state[3]
    );
    assert!(out[0] > 0.0);

    // With causal shortconv weights + rolling history update.
    let mut state_c = vec![0.0_f32; cfg.state_elems()];
    let mut hist_c = vec![0.0_f32; cfg.conv_hist_elems()];
    let conv_w = vec![0.5_f32; cfg.conv_dim() * cfg.short_conv_kernel];
    let q_c = [0.4, -0.3, 0.2, 0.1];
    let k_c = [0.1, 0.5, -0.2, 0.3];
    let v_c = [0.2, 0.3, 0.4, -0.1, 0.5, -0.2];
    apply_kda_step(
        &cfg,
        &mut state_c,
        &mut hist_c,
        &mut out,
        &q_c,
        &k_c,
        &v_c,
        &[0.8, 0.7, 0.9, 0.6],
        &[0.5, -0.5],
        Some(&conv_w),
    )
    .expect("kda step with shortconv");
    assert!((hist_c[0] - 0.4).abs() < 1e-6);
    assert!(out.iter().all(|x| x.is_finite()) && out.iter().any(|x| x.abs() > 1e-6));

    // Fail-closed on out-of-range decay or short history.
    assert!(
        apply_kda_step(
            &cfg,
            &mut state_c,
            &mut hist_c,
            &mut out,
            &q_c,
            &k_c,
            &v_c,
            &[1.2, 0.7, 0.9, 0.6],
            &[0.0, 0.0],
            None,
        )
        .is_err()
    );
    assert!(
        apply_kda_step(
            &cfg,
            &mut state_c,
            &mut [],
            &mut out,
            &q_c,
            &k_c,
            &v_c,
            &[0.8; 4],
            &[0.0; 2],
            Some(&conv_w),
        )
        .is_err()
    );
}

fn build_kimi_synthetic(recipe: &KimiLinearRecipe) -> OwnedWeights {
    let mut w = OwnedWeights::new(true);
    w.insert_pattern("token_embd.weight", &[8, 16], 0.04, 1);
    w.insert_filled("output_norm.weight", &[8], 1.0);
    for layer in 0..4 {
        w.insert_filled(&format!("blk.{layer}.attn_norm.weight"), &[8], 1.0);
        w.insert_filled(&format!("blk.{layer}.ffn_norm.weight"), &[8], 1.0);
        if recipe.is_full_attention_layer(layer) {
            w.insert_pattern(
                &format!("blk.{layer}.attn_q.weight"),
                &[8, 12],
                0.03,
                layer + 1,
            );
            w.insert_pattern(
                &format!("blk.{layer}.attn_kv_a_mqa.weight"),
                &[8, 6],
                0.03,
                layer + 2,
            );
            w.insert_filled(&format!("blk.{layer}.attn_kv_a_norm.weight"), &[4], 1.0);
            w.insert_pattern(
                &format!("blk.{layer}.attn_w_uk.weight"),
                &[2 * 4 * 4],
                0.03,
                layer + 3,
            );
            w.insert_pattern(
                &format!("blk.{layer}.attn_w_uv.weight"),
                &[2 * 4 * 4],
                0.03,
                layer + 4,
            );
            w.insert_pattern(
                &format!("blk.{layer}.attn_output.weight"),
                &[8, 8],
                0.03,
                layer + 5,
            );
        } else {
            w.insert_pattern(
                &format!("blk.{layer}.attn_q.weight"),
                &[8, 8],
                0.03,
                layer + 1,
            );
            w.insert_pattern(
                &format!("blk.{layer}.attn_k.weight"),
                &[8, 8],
                0.03,
                layer + 2,
            );
            w.insert_pattern(
                &format!("blk.{layer}.attn_v.weight"),
                &[8, 8],
                0.03,
                layer + 3,
            );
            w.insert_pattern(
                &format!("blk.{layer}.ssm_alpha.weight"),
                &[8, 8],
                0.04,
                layer + 4,
            );
            w.insert_pattern(
                &format!("blk.{layer}.in_proj_b.weight"),
                &[8, 2],
                0.05,
                layer + 5,
            );
            w.insert_filled(&format!("blk.{layer}.ssm_a"), &[8], -0.2);
            w.insert_pattern(
                &format!("blk.{layer}.ssm_conv1d.weight"),
                &[24, 2],
                0.1,
                layer + 6,
            );
            w.insert_filled(&format!("blk.{layer}.ssm_norm.weight"), &[4], 1.0);
            w.insert_pattern(
                &format!("blk.{layer}.attn_gate.weight"),
                &[8, 8],
                0.03,
                layer + 7,
            );
            w.insert_pattern(
                &format!("blk.{layer}.ssm_out.weight"),
                &[8, 8],
                0.03,
                layer + 8,
            );
        }
        insert_packed_3d_moe(&mut w, layer, 8, 6, 4, true, None);
    }
    w
}

#[test]
fn test_kimi_linear_and_kimi_k3_kda_mla_and_shared_routed_moe() {
    let base_kimi = KimiLinearRecipe::new();
    assert_eq!(base_kimi.architecture_id(), "kimi_linear");
    assert!(!base_kimi.is_full_attention_layer(0));
    assert!(base_kimi.is_full_attention_layer(3));
    let base_k3 = KimiLinearRecipe::new_kimi_k3();
    assert_eq!(base_k3.architecture_id(), "kimi_k3");

    for is_k3 in [false, true] {
        let recipe = KimiLinearRecipe {
            is_kimi_k3: is_k3,
            num_layers: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            n_heads: 2,
            vocab_size: 16,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            full_attention_interval: 4,
            kda: KimiDeltaAttentionConfig {
                num_heads: 2,
                head_k_dim: 4,
                head_v_dim: 4,
                short_conv_kernel: 2,
                norm_eps: 1e-5,
            },
            mla: DeepSeek2MlaConfig {
                kv_lora_rank: 4,
                q_lora_rank: None,
                qk_nope_head_dim: 4,
                qk_rope_head_dim: 2,
                v_head_dim: 4,
            },
            num_experts: 4,
            num_experts_per_tok: 2,
            num_shared_experts: 1,
            expert_ffn_dim: 6,
            expert_gating_sigmoid: true,
            expert_weights_norm: true,
            expert_weights_scale: 1.0,
        };
        let w = build_kimi_synthetic(&recipe);

        let mut kv = vec![0.0_f32; 4 * 128];
        let mut logits = vec![0.0_f32; 16];
        let mut ctx = ExecutionContext::new(&[1, 2], 16, &mut logits, &mut kv).unwrap();
        recipe.prefill_step(&mut ctx, &w).expect("kimi prefill");
        ctx.prepare_decode(4).unwrap();
        recipe.decode_step(&mut ctx, &w).expect("kimi decode");
        assert_eq!(ctx.position(), 3);
        assert!(logits.iter().all(|v| v.is_finite()) && logits.iter().any(|v| v.abs() > 1e-6));

        let mut tiny_kv = vec![0.0_f32; 4 * 8];
        let mut logits_bad = vec![0.0_f32; 16];
        let mut ctx_bad = ExecutionContext::new(&[1], 16, &mut logits_bad, &mut tiny_kv).unwrap();
        assert!(recipe.prefill_step(&mut ctx_bad, &w).is_err());
    }
}

#[test]
fn test_bailingmoe3_expert_bias_routing_and_hybrid_forward() {
    let recipe = BailingMoe3Recipe {
        base: Qwen35Recipe {
            num_layers: 4,
            hidden_dim: 8,
            ffn_dim: 16,
            n_heads_q: 2,
            n_heads_kv: 2,
            head_dim: 4,
            vocab_size: 16,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            full_attention_interval: 4,
        },
        num_experts: 4,
        num_experts_per_tok: 1,
        num_shared_experts: 1,
        expert_ffn_dim: 6,
        expert_gating_sigmoid: true,
        expert_weights_norm: true,
        expert_weights_scale: 1.0,
    };
    assert_eq!(recipe.architecture_id(), "bailingmoe3");

    let logits = [0.2_f32, 0.1, 0.0, -0.5];
    let unbiased = recipe.select_biased_experts(&logits, None);
    assert_eq!(unbiased[0].0, 0);
    let biased = recipe.select_biased_experts(&logits, Some(&[0.0, 0.0, 0.0, 5.0]));
    assert_eq!(biased[0].0, 3);
    assert!((biased[0].1 - 1.0).abs() < 1e-6);

    // Check unnormalized weight uses unbiased sigmoid score for selected expert.
    let unnorm = BailingMoe3Recipe {
        expert_weights_norm: false,
        ..recipe.clone()
    };
    let biased_unnorm = unnorm.select_biased_experts(&logits, Some(&[0.0, 0.0, 0.0, 5.0]));
    let expected_sig = 1.0_f32 / (1.0_f32 + (0.5_f32).exp());
    assert_eq!(biased_unnorm[0].0, 3);
    assert!((biased_unnorm[0].1 - expected_sig).abs() < 1e-5);

    let mut w = OwnedWeights::new(true);
    w.insert_pattern("token_embd.weight", &[8, 16], 0.04, 1);
    w.insert_filled("output_norm.weight", &[8], 1.0);
    for layer in 0..4 {
        if recipe.is_full_attention_layer(layer) {
            insert_full_gqa_layer(&mut w, layer, 8, 2, 2, 4, true);
        } else {
            insert_hybrid_deltanet_layer(&mut w, layer, 8, 2, 4);
        }
        insert_packed_3d_moe(&mut w, layer, 8, 6, 4, true, Some(&[0.0, 0.0, 0.0, 2.0]));
    }

    let mut kv = vec![0.0_f32; 4 * 256];
    let mut out_logits = vec![0.0_f32; 16];
    let mut ctx = ExecutionContext::new(&[1, 3], 16, &mut out_logits, &mut kv).unwrap();
    recipe
        .prefill_step(&mut ctx, &w)
        .expect("bailingmoe3 prefill");
    ctx.prepare_decode(5).unwrap();
    recipe
        .decode_step(&mut ctx, &w)
        .expect("bailingmoe3 decode");
    assert_eq!(ctx.position(), 3);
    assert!(out_logits.iter().all(|v| v.is_finite()) && out_logits.iter().any(|v| v.abs() > 1e-6));
}

#[test]
fn test_m13_gguf_metadata_hydration_and_validation() {
    let qn_gguf_bytes = create_synthetic_gguf_v3_with_kvs(
        "qwen3next",
        64,
        &[
            ("qwen3next.block_count", GgufValue::Uint32(4)),
            ("qwen3next.embedding_length", GgufValue::Uint32(8)),
            ("qwen3next.attention.head_count", GgufValue::Uint32(2)),
            ("qwen3next.attention.head_count_kv", GgufValue::Uint32(2)),
            ("qwen3next.attention.key_length", GgufValue::Uint32(4)),
            ("qwen3next.expert_count", GgufValue::Uint32(16)),
            ("qwen3next.expert_used_count", GgufValue::Uint32(4)),
            ("qwen3next.expert_feed_forward_length", GgufValue::Uint32(6)),
            ("qwen3next.full_attention_interval", GgufValue::Uint32(4)),
        ],
        &[],
    );
    let qn_gguf = GgufFile::parse(&qn_gguf_bytes).unwrap();
    let qn_hydrated = Qwen3NextRecipe::from_gguf(&qn_gguf).unwrap();
    assert_eq!(qn_hydrated.num_experts, 16);
    assert_eq!(qn_hydrated.num_experts_per_tok, 4);
    assert!(
        qn_hydrated
            .validate_model(qn_gguf.metadata(), &qn_gguf)
            .is_ok()
    );

    let step_gguf_bytes = create_synthetic_gguf_v3_with_kvs(
        "step35",
        64,
        &[
            ("step35.block_count", GgufValue::Uint32(2)),
            ("step35.embedding_length", GgufValue::Uint32(8)),
            ("step35.attention.head_count", GgufValue::Uint32(2)),
            ("step35.attention.head_count_kv", GgufValue::Uint32(2)),
            ("step35.attention.key_length", GgufValue::Uint32(4)),
            ("step35.expert_count", GgufValue::Uint32(8)),
            ("step35.expert_used_count", GgufValue::Uint32(2)),
            ("step35.expert_shared_count", GgufValue::Uint32(0)),
            ("step35.expert_feed_forward_length", GgufValue::Uint32(6)),
        ],
        &[],
    );
    let step_gguf = GgufFile::parse(&step_gguf_bytes).unwrap();
    let step_recipe = Step35Recipe::from_gguf(&step_gguf).unwrap();
    assert_eq!(step_recipe.architecture_id(), "step35");
    assert_eq!(step_recipe.num_experts, 8);
    assert_eq!(step_recipe.num_shared_experts, 0);
    assert!(Step35Recipe::new().num_experts >= 256);

    assert!(
        CloverMoeRecipe::new()
            .validate_model(step_gguf.metadata(), &step_gguf)
            .is_err()
    );
    let bad_step = Step35Recipe {
        num_experts_per_tok: 9,
        ..step_recipe
    };
    assert!(
        bad_step
            .validate_model(step_gguf.metadata(), &step_gguf)
            .is_err()
    );
}

fn build_clover_safetensors() -> Vec<u8> {
    let emb = f32s_to_le_bytes(&vec![0.05_f32; 16 * 8]);
    let norm = f32s_to_le_bytes(&[1.0_f32; 8]);
    let mat88 = f32s_to_le_bytes(&vec![0.04_f32; 8 * 8]);
    let router = f32s_to_le_bytes(&[0.05_f32; 4 * 8]);
    let exps_gu = f32s_to_le_bytes(&vec![0.03_f32; 4 * 6 * 8]);
    let exps_d = f32s_to_le_bytes(&vec![0.03_f32; 4 * 8 * 6]);
    let qkn = f32s_to_le_bytes(&[1.0_f32; 4]);
    create_synthetic_safetensors(
        &[("general.architecture", "clover_moe")],
        &[
            ("model.embed_tokens.weight", QuantType::F32, &[16, 8], &emb),
            ("model.norm.weight", QuantType::F32, &[8], &norm),
            (
                "model.layers.0.input_layernorm.weight",
                QuantType::F32,
                &[8],
                &norm,
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                QuantType::F32,
                &[8],
                &norm,
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                QuantType::F32,
                &[8, 8],
                &mat88,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                QuantType::F32,
                &[8, 8],
                &mat88,
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                QuantType::F32,
                &[8, 8],
                &mat88,
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                QuantType::F32,
                &[8, 8],
                &mat88,
            ),
            (
                "model.layers.0.self_attn.q_norm.weight",
                QuantType::F32,
                &[4],
                &qkn,
            ),
            (
                "model.layers.0.self_attn.k_norm.weight",
                QuantType::F32,
                &[4],
                &qkn,
            ),
            (
                "model.layers.0.mlp.gate.weight",
                QuantType::F32,
                &[4, 8],
                &router,
            ),
            (
                "model.layers.0.mlp.experts.gate_proj.weight",
                QuantType::F32,
                &[4, 6, 8],
                &exps_gu,
            ),
            (
                "model.layers.0.mlp.experts.up_proj.weight",
                QuantType::F32,
                &[4, 6, 8],
                &exps_gu,
            ),
            (
                "model.layers.0.mlp.experts.down_proj.weight",
                QuantType::F32,
                &[4, 8, 6],
                &exps_d,
            ),
        ],
    )
}

#[test]
fn test_clover_moe_safetensors_hydration_and_forward() {
    let clover_gguf_bytes = create_synthetic_gguf_v3_with_kvs(
        "clover_moe",
        64,
        &[
            ("clover_moe.block_count", GgufValue::Uint32(2)),
            ("clover_moe.embedding_length", GgufValue::Uint32(8)),
            ("clover_moe.attention.head_count", GgufValue::Uint32(2)),
            ("clover_moe.attention.head_count_kv", GgufValue::Uint32(2)),
            ("clover_moe.attention.key_length", GgufValue::Uint32(4)),
            ("clover_moe.expert_count", GgufValue::Uint32(4)),
            ("clover_moe.expert_used_count", GgufValue::Uint32(2)),
            (
                "clover_moe.expert_feed_forward_length",
                GgufValue::Uint32(6),
            ),
        ],
        &[],
    );
    let clover_gguf = GgufFile::parse(&clover_gguf_bytes).unwrap();
    let clover_recipe = CloverMoeRecipe::from_gguf(&clover_gguf).unwrap();
    assert_eq!(clover_recipe.architecture_id(), "clover_moe");
    assert_eq!(clover_recipe.num_experts, 4);

    let st_bytes = build_clover_safetensors();
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse clover safetensors");
    let clover_1l = CloverMoeRecipe {
        num_layers: 1,
        ..clover_recipe
    };
    let spans = clover_1l
        .active_expert_byte_spans(&st, 0, &[1, 3])
        .expect("clover byte spans");
    assert_eq!(spans.len(), 6);
    assert_eq!(spans[0].byte_len, 6 * 8 * size_of::<f32>());

    let mut kv_c = vec![0.0_f32; 256];
    let mut logits_c = vec![0.0_f32; 16];
    let mut ctx_c = ExecutionContext::new(&[1, 2], 16, &mut logits_c, &mut kv_c).unwrap();
    clover_1l
        .prefill_step(&mut ctx_c, &st)
        .expect("clover safetensors prefill");
    ctx_c.prepare_decode(3).unwrap();
    clover_1l
        .decode_step(&mut ctx_c, &st)
        .expect("clover safetensors decode");
    assert!(logits_c.iter().all(|v| v.is_finite()) && logits_c.iter().any(|v| v.abs() > 1e-6));
}

#[test]
fn test_step35_forward_and_fail_closed() {
    let step_recipe = Step35Recipe {
        num_layers: 2,
        hidden_dim: 8,
        ffn_dim: 16,
        n_heads_q: 2,
        n_heads_kv: 2,
        head_dim: 4,
        vocab_size: 16,
        rms_eps: 1e-6,
        rope_theta: 1_000_000.0,
        num_experts: 8,
        num_experts_per_tok: 2,
        num_shared_experts: 0,
        expert_ffn_dim: 6,
        expert_gating_sigmoid: true,
        expert_weights_norm: true,
        expert_weights_scale: 1.0,
        use_qk_norm: false,
    };
    let mut w_step = OwnedWeights::new(true);
    w_step.insert_pattern("token_embd.weight", &[8, 16], 0.04, 1);
    w_step.insert_filled("output_norm.weight", &[8], 1.0);
    for layer in 0..2 {
        insert_full_gqa_layer(&mut w_step, layer, 8, 2, 2, 4, false);
        insert_packed_3d_moe(&mut w_step, layer, 8, 6, 8, false, None);
    }
    let mut kv_st = vec![0.0_f32; 2 * 256];
    let mut logits_st = vec![0.0_f32; 16];
    let mut ctx_st = ExecutionContext::new(&[2, 4], 16, &mut logits_st, &mut kv_st).unwrap();
    step_recipe
        .prefill_step(&mut ctx_st, &w_step)
        .expect("step35 prefill");
    ctx_st.prepare_decode(6).unwrap();
    step_recipe
        .decode_step(&mut ctx_st, &w_step)
        .expect("step35 decode");
    assert!(logits_st.iter().all(|v| v.is_finite()) && logits_st.iter().any(|v| v.abs() > 1e-6));

    // Fail-closed when a packed 3D expert tensor is missing.
    w_step.remove("blk.0.ffn_down_exps.weight");
    let mut kv_fail = vec![0.0_f32; 2 * 256];
    let mut logits_fail = vec![0.0_f32; 16];
    let mut ctx_fail = ExecutionContext::new(&[1], 16, &mut logits_fail, &mut kv_fail).unwrap();
    assert!(step_recipe.prefill_step(&mut ctx_fail, &w_step).is_err());
}
