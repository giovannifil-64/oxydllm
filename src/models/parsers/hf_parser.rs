//! Hugging Face config.json to [`StandardTransformerConfig`] translation.
//!
//! This is the ONLY place in the codebase that knows HF config.json field
//! names; everything downstream works from the parsed blueprint. Supporting a
//! new checkpoint that reuses existing mechanisms therefore means touching
//! only this parser and [`crate::models::arch_defaults`], which supplies the
//! per-family defaults for everything a config leaves implicit. The inline
//! comments beside individual fields record per-architecture semantics
//! (Granite multiplier meanings, Gemma tie defaults, MoE key aliases) that
//! exist nowhere else.
//!
//! [`parse`] is the sole entry point; the private helpers below it each
//! decode one config sub-object (EOS ids, RoPE scaling, quantization).

use crate::common::config::{LayerType, LinearAttnConfig, StandardTransformerConfig};
use anyhow::{Context, Result};
use serde_json::Value;

use crate::common::rope::RopeScaling;

/// Parses a checkpoint's config.json into a [`StandardTransformerConfig`].
///
/// Multimodal configs (Mistral3, Qwen3.5) nest the LLM params under
/// `text_config`; those keys are merged into the root first, text_config
/// winning on collision. The architecture name then selects the
/// [`crate::models::arch_defaults::ArchDefaults`] baseline, and explicit
/// config fields override it. Beyond plain fields, this derives: the EOS id
/// set (config, architecture extras, and generation_config.json merged),
/// hybrid per-layer vectors from `layer_types` (head dims, KV heads, sliding
/// windows, rope thetas, shared-KV map), MoE parameters, partial-RoPE
/// `rotary_dim`, the Gemma4-style per-layer input scales, and the validated
/// quantization scheme.
///
/// ## Errors
///
/// Fails when the file is unreadable or not JSON, the architecture is
/// unknown or known-unsupported, a required field (`hidden_size`,
/// `num_hidden_layers`, `num_attention_heads`, `vocab_size`, the
/// `linear_*` geometry of hybrid models) is missing, a hybrid
/// `layer_types` entry is unrecognised, the checkpoint is quantized by MLX
/// ([`mlx_quantized_reason`]), or the quantization config is unsupported
/// ([`validate_quantization_config`]).
pub fn parse(config_path: &str) -> Result<StandardTransformerConfig> {
    let raw = std::fs::read_to_string(config_path)
        .with_context(|| format!("Cannot read {config_path}"))?;
    let v: Value = serde_json::from_str(&raw)
        .with_context(|| format!("Cannot parse JSON from {config_path}"))?;

    let v = if let Some(text_cfg) = v.get("text_config").and_then(|tc| tc.as_object()) {
        let mut merged = v.clone();
        let root = merged.as_object_mut().unwrap();
        for (k, val) in text_cfg {
            root.insert(k.clone(), val.clone());
        }
        merged
    } else {
        v
    };

    let arch = v["architectures"][0].as_str().unwrap_or("Unknown");
    maybe_log_torch_dtype(&v);
    if let Some(reason) = mlx_quantized_reason(&v) {
        anyhow::bail!("{reason}");
    }
    let quant_scheme = validate_quantization_config(&v["quantization_config"])?;

    if let Some(reason) = crate::models::arch_defaults::known_unsupported_reason(arch) {
        anyhow::bail!("Architecture '{arch}' is not supported: {reason}");
    }

    let arch_def = crate::models::arch_defaults::arch_defaults(arch)
        .with_context(|| format!("Architecture '{arch}' not supported"))?;

    let hidden_size = req_usize(&v, "hidden_size")?;
    let num_hidden_layers = req_usize(&v, "num_hidden_layers")?;
    let num_attention_heads = req_usize(&v, "num_attention_heads")?;
    let num_key_value_heads = v["num_key_value_heads"]
        .as_u64()
        .map(|x| x as usize)
        .unwrap_or(num_attention_heads);
    let head_dim = v["head_dim"]
        .as_u64()
        .map(|x| x as usize)
        .unwrap_or(hidden_size / num_attention_heads);

    let mut eos_token_ids = parse_eos(&v["eos_token_id"]);

    for &e in arch_def.extra_eos_ids {
        if !eos_token_ids.contains(&e) {
            eos_token_ids.push(e);
        }
    }

    for e in parse_generation_eos(config_path) {
        if !eos_token_ids.contains(&e) {
            eos_token_ids.push(e);
        }
    }

    if eos_token_ids.is_empty() {
        eos_token_ids = vec![2];
    }

    let mut embed_scale = if arch_def.embed_scale_from_hidden {
        Some((hidden_size as f64).sqrt())
    } else {
        None
    };
    // Granite: `embedding_multiplier` is an explicit embedding scale.
    if let Some(m) = v["embedding_multiplier"].as_f64().filter(|&m| m != 1.0) {
        embed_scale = Some(m);
    }

    let mut attn_softcap = arch_def.attn_softcap;
    let mut logit_softcap = arch_def.logit_softcap;
    let mut attention_scale = None;

    if let Some(s) = v["attn_logit_softcapping"].as_f64().filter(|&x| x > 0.0) {
        attn_softcap = Some(s);
    }
    if let Some(s) = v["final_logit_softcapping"].as_f64().filter(|&x| x > 0.0) {
        logit_softcap = Some(s);
    }
    if let Some(scalar) = v["query_pre_attn_scalar"].as_f64() {
        attention_scale = Some(1.0 / scalar.sqrt());
    }
    // Granite: `attention_multiplier` is the softmax scale itself, not a
    // divisor to be inverted.
    if let Some(m) = v["attention_multiplier"].as_f64() {
        attention_scale = Some(m);
    }
    let residual_multiplier = v["residual_multiplier"].as_f64().filter(|&m| m != 1.0);
    let logits_scaling = v["logits_scaling"]
        .as_f64()
        .filter(|&s| s > 0.0 && s != 1.0);
    if attention_scale.is_none()
        && (arch == "gemma4"
            || arch == "gemma-4"
            || arch == "gemma4_text"
            || arch == "Gemma4ForCausalLM"
            || arch == "Gemma4ForConditionalGeneration")
    {
        attention_scale = Some(1.0);
    }

    // Several Gemma checkpoints omit `tie_word_embeddings`; default to true
    // for the Gemma family (canonical setting) and false otherwise. Loader
    // warns if a file ships both tie=true and an explicit lm_head.weight.
    let tie_word_embeddings = v["tie_word_embeddings"].as_bool().unwrap_or(
        arch == "GemmaForCausalLM"
            || arch == "Gemma2ForCausalLM"
            || arch == "Gemma3ForCausalLM"
            || arch == "Gemma4ForCausalLM"
            || arch == "Gemma4ForConditionalGeneration",
    );

    let mut rope_scaling = parse_rope_scaling(&v["rope_scaling"]);
    if matches!(rope_scaling, RopeScaling::None)
        && let Some(rp) = v.get("rope_parameters")
        && (rp.get("rope_type").is_some() || rp.get("type").is_some())
    {
        rope_scaling = parse_rope_scaling(rp);
    }
    let sliding_window = v["sliding_window"].as_u64().map(|x| x as usize);

    // Qwen3-MoE/OLMoE use `num_experts`, Mixtral uses `num_local_experts`.
    let moe_num_experts = v["num_experts"]
        .as_u64()
        .or_else(|| v["num_local_experts"].as_u64())
        .map(|x| x as usize)
        .filter(|&n| n > 1);
    let moe_num_experts_per_tok = v["num_experts_per_tok"].as_u64().map(|x| x as usize);
    let moe_norm_topk_prob = v["norm_topk_prob"].as_bool();
    let moe_swiglu_limit = v["swiglu_limit"].as_f64();

    // A checkpoint states its per-layer attention either as a list of layer
    // types or, in the Gemma 3 generation, as the period of the full-attention
    // layers among the windowed ones: every `sliding_window_pattern`-th layer
    // attends to everything, the rest to their window. Reading only the list
    // gave the 1B checkpoint, which ships only the period, a window on all
    // twenty-six layers and so no path longer than five hundred tokens.
    let layer_types = parse_string_array(&v["layer_types"])
        .filter(|x| x.len() == num_hidden_layers)
        .or_else(|| {
            let period = v["sliding_window_pattern"].as_u64()? as usize;
            (period > 1 && sliding_window.is_some()).then(|| {
                (0..num_hidden_layers)
                    .map(|i| {
                        if (i + 1).is_multiple_of(period) {
                            "full_attention".to_string()
                        } else {
                            "sliding_attention".to_string()
                        }
                    })
                    .collect()
            })
        });
    let global_head_dim = v["global_head_dim"]
        .as_u64()
        .map(|x| x as usize)
        .filter(|&x| x > 0);
    let num_global_key_value_heads = v["num_global_key_value_heads"]
        .as_u64()
        .map(|x| x as usize)
        .filter(|&x| x > 0);

    let rope_parameters = v.get("rope_parameters").unwrap_or(&Value::Null);
    let full_rope_theta = rope_parameters
        .get("full_attention")
        .and_then(|x| x.get("rope_theta"))
        .and_then(Value::as_f64);
    let sliding_rope_theta = rope_parameters
        .get("sliding_attention")
        .and_then(|x| x.get("rope_theta"))
        .and_then(Value::as_f64)
        .or_else(|| rope_parameters.get("rope_theta").and_then(Value::as_f64));

    let rope_theta = v["rope_theta"]
        .as_f64()
        .or(sliding_rope_theta)
        .or(full_rope_theta)
        .unwrap_or(arch_def.default_rope_theta);

    // Hybrid linear+full attention (Qwen3.5 / Qwen3-Next family): typed layer
    // list + shared Gated DeltaNet geometry.
    let hybrid_layer_types: Option<Vec<LayerType>> = match layer_types.as_ref() {
        Some(types) if types.iter().any(|t| t == "linear_attention") => Some(
            types
                .iter()
                .map(|t| match t.as_str() {
                    "full_attention" => Ok(LayerType::FullAttention),
                    "linear_attention" => Ok(LayerType::LinearAttention),
                    other => Err(anyhow::anyhow!(
                        "unsupported layer_types entry '{other}' in hybrid model"
                    )),
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        _ => None,
    };
    let linear_attn = if hybrid_layer_types.is_some() {
        Some(LinearAttnConfig {
            num_k_heads: req_usize(&v, "linear_num_key_heads")?,
            num_v_heads: req_usize(&v, "linear_num_value_heads")?,
            head_k_dim: req_usize(&v, "linear_key_head_dim")?,
            head_v_dim: req_usize(&v, "linear_value_head_dim")?,
            conv_kernel: req_usize(&v, "linear_conv_kernel_dim")?,
        })
    } else {
        None
    };
    let attn_output_gate = v["attn_output_gate"].as_bool().unwrap_or(false);
    let partial_rotary_factor = v["partial_rotary_factor"].as_f64().or_else(|| {
        rope_parameters
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
    });
    let rotary_dim = partial_rotary_factor
        .filter(|&f| f > 0.0 && f < 1.0)
        .map(|f| (head_dim as f64 * f) as usize);

    let fattore_per_tipo = |tipo: &str| -> Option<f64> {
        rope_parameters
            .get(tipo)
            .and_then(|x| x.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .filter(|&f| f > 0.0 && f < 1.0)
    };
    let per_layer_rotary_dims = layer_types.as_ref().and_then(|types| {
        let pieno = fattore_per_tipo("full_attention");
        let scorrevole = fattore_per_tipo("sliding_attention");
        if pieno.is_none() && scorrevole.is_none() {
            return None;
        }
        Some(
            types
                .iter()
                .map(|layer_type| {
                    let (dim, fattore) = if layer_type == "full_attention" {
                        (global_head_dim.unwrap_or(head_dim), pieno)
                    } else {
                        (head_dim, scorrevole)
                    };
                    match fattore {
                        Some(f) => (dim as f64 * f) as usize,
                        None => dim,
                    }
                })
                .collect::<Vec<_>>(),
        )
    });

    let per_layer_head_dims = layer_types.as_ref().map(|types| {
        types
            .iter()
            .map(|layer_type| {
                if layer_type == "full_attention" {
                    global_head_dim.unwrap_or(head_dim)
                } else {
                    head_dim
                }
            })
            .collect::<Vec<_>>()
    });

    let per_layer_num_key_value_heads = layer_types.as_ref().map(|types| {
        types
            .iter()
            .map(|layer_type| {
                if layer_type == "full_attention" {
                    num_global_key_value_heads.unwrap_or(num_key_value_heads)
                } else {
                    num_key_value_heads
                }
            })
            .collect::<Vec<_>>()
    });

    let per_layer_sliding_windows = layer_types
        .as_ref()
        .and_then(|types| {
            sliding_window.map(|w| {
                types
                    .iter()
                    .map(|layer_type| {
                        if layer_type == "full_attention" {
                            None
                        } else {
                            Some(w)
                        }
                    })
                    .collect::<Vec<_>>()
            })
        })
        .or_else(|| arch_def.per_layer_sliding_windows(sliding_window, num_hidden_layers));

    // Gemma 3 names the windowed layers' base `rope_local_base_freq` and keeps
    // `rope_theta` for the full ones; later generations put both under
    // `rope_parameters`. A windowed layer given the full layers' base rotates
    // its short window far too slowly to separate the positions in it.
    let local_rope_theta = sliding_rope_theta.or_else(|| v["rope_local_base_freq"].as_f64());
    let per_layer_rope_thetas = layer_types.as_ref().map(|types| {
        types
            .iter()
            .map(|layer_type| {
                if layer_type == "full_attention" {
                    full_rope_theta.unwrap_or(rope_theta)
                } else {
                    local_rope_theta.unwrap_or(rope_theta)
                }
            })
            .collect::<Vec<_>>()
    });

    let num_kv_shared_layers = v["num_kv_shared_layers"].as_u64().unwrap_or(0) as usize;
    let kv_shared_layer_map = layer_types.as_ref().and_then(|types| {
        if num_kv_shared_layers == 0 {
            return None;
        }
        let first_shared = num_hidden_layers.saturating_sub(num_kv_shared_layers);
        let mut map = vec![None; num_hidden_layers];
        for layer_idx in first_shared..num_hidden_layers {
            if let Some(ref_layer) = (0..first_shared)
                .rev()
                .find(|&j| types[j] == types[layer_idx])
            {
                map[layer_idx] = Some(ref_layer);
            }
        }
        Some(map)
    });

    let per_layer_input_hidden_size = v["hidden_size_per_layer_input"]
        .as_u64()
        .map(|x| x as usize)
        .filter(|&x| x > 0);
    let per_layer_input_vocab_size = v["vocab_size_per_layer_input"]
        .as_u64()
        .map(|x| x as usize)
        .filter(|&x| x > 0);
    let (per_layer_input_embed_scale, per_layer_model_projection_scale, per_layer_input_scale) =
        if let Some(h) = per_layer_input_hidden_size {
            (
                Some((h as f64).sqrt()),
                Some(1.0 / (hidden_size as f64).sqrt()),
                Some(1.0 / (2.0f64).sqrt()),
            )
        } else {
            (None, None, None)
        };

    Ok(StandardTransformerConfig {
        vocab_size: req_usize(&v, "vocab_size")?,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rms_norm_eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        rope_theta,
        rope_scaling,
        max_position_embeddings: v["max_position_embeddings"].as_u64().unwrap_or(131_072) as usize,
        qk_norm: arch_def.qk_norm,
        tie_word_embeddings,
        attention_scale,
        eos_token_ids,
        activation: arch_def.activation,
        norm_type: arch_def.norm_type,
        embed_scale,
        attn_softcap,
        logit_softcap,
        residual_multiplier,
        logits_scaling,
        v_norm: arch_def.v_norm,
        has_ffn_norms: arch_def.has_ffn_norms,
        sliding_window,
        per_layer_num_key_value_heads,
        per_layer_head_dims,
        per_layer_rotary_dims,
        per_layer_sliding_windows,
        per_layer_rope_thetas,
        kv_shared_layer_map,
        per_layer_input_hidden_size,
        per_layer_input_vocab_size,
        per_layer_input_embed_scale,
        per_layer_model_projection_scale,
        per_layer_input_scale,
        quant_scheme,
        moe_num_experts,
        moe_num_experts_per_tok,
        moe_norm_topk_prob,
        moe_gpt_oss: arch_def.gpt_oss_moe,
        moe_swiglu_limit,
        layer_types: hybrid_layer_types,
        linear_attn,
        attn_output_gate,
        rotary_dim,
    })
}

/// Reads a required unsigned-integer config field.
///
/// ## Errors
///
/// Fails when `key` is absent or not an unsigned integer.
fn req_usize(v: &Value, key: &str) -> Result<usize> {
    v[key]
        .as_u64()
        .map(|x| x as usize)
        .with_context(|| format!("Missing or invalid field '{key}' in config.json"))
}

/// Decodes an `eos_token_id` value, which HF configs store as either a
/// single integer or an array; anything else yields an empty list.
fn parse_eos(v: &Value) -> Vec<u32> {
    match v {
        Value::Number(n) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|x| x.as_u64())
            .map(|x| x as u32)
            .collect(),
        _ => vec![],
    }
}

/// Reads a JSON array of strings (non-string elements dropped), or `None`
/// when the value is not an array.
fn parse_string_array(v: &Value) -> Option<Vec<String>> {
    v.as_array().map(|arr| {
        arr.iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect::<Vec<_>>()
    })
}

/// EOS ids from the sibling generation_config.json, which often lists stop
/// tokens (e.g. `<|eot_id|>`) that config.json omits; empty when the file is
/// absent or malformed.
fn parse_generation_eos(config_path: &str) -> Vec<u32> {
    let config_path = std::path::Path::new(config_path);
    let Some(parent) = config_path.parent() else {
        return Vec::new();
    };
    let generation_config_path = parent.join("generation_config.json");
    let raw = match std::fs::read_to_string(generation_config_path) {
        Ok(raw) => raw,
        Err(_) => return Vec::new(),
    };
    let v: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    parse_eos(&v["eos_token_id"])
}

/// Why a checkpoint quantized by MLX cannot be loaded, or `None` for every
/// other config.
///
/// MLX states its packing in a top-level `quantization` object (`bits`,
/// `group_size`, `mode`, and an entry for each tensor packed differently),
/// which no other exporter writes; recent conversions repeat it as
/// `quantization_config` with no `quant_method`. Such a checkpoint holds
/// each `weight` as packed `U32` words beside `scales` and `biases`, which
/// no loader here reads, so left alone it fails on a tensor shape after the
/// whole download. A float MLX checkpoint has no such object and loads as
/// any safetensors one.
pub fn mlx_quantized_reason(v: &Value) -> Option<String> {
    let quantization = v.get("quantization")?.as_object()?;
    let mode = quantization
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("affine");
    let field = |name: &str| {
        quantization
            .get(name)
            .and_then(Value::as_u64)
            .map_or_else(|| "?".to_string(), |n| n.to_string())
    };
    Some(format!(
        "the checkpoint is quantized by MLX ({mode}, {} bits, groups of {}), a packing that is \
         not read yet. A float MLX checkpoint or a GGUF of the same model loads.",
        field("bits"),
        field("group_size")
    ))
}

/// Maps `quantization_config` to the runtime [`QuantScheme`], rejecting
/// unsupported variants at parse time rather than mid-load.
///
/// `None` (with `Ok`) covers the schemes that need no global marker: absent
/// config, FP8 (dequantized at load via `*_scale_inv`), and MXFP4, which
/// only quantizes the GPT-OSS MoE expert tensors that the MoE loader
/// consumes directly as packed U8.
///
/// ## Errors
///
/// Fails on any recognised-but-unsupported combination: AWQ other than
/// 4/8-bit GEMM, GPTQ with `desc_act=true` or a non-canonical checkpoint
/// format, compressed-tensors other than single-group symmetric int4
/// pack-quantized, or an unknown `quant_method`.
///
/// [`QuantScheme`]: crate::common::weights::QuantScheme
fn validate_quantization_config(v: &Value) -> Result<Option<crate::common::weights::QuantScheme>> {
    if v.is_null() {
        return Ok(None);
    }
    let method = v["quant_method"].as_str().unwrap_or("");
    let bits = v["bits"].as_u64();
    let group_size = v["group_size"].as_u64();
    let version = v["version"].as_str().unwrap_or("gemm");

    match method.to_ascii_lowercase().as_str() {
        "awq" => {
            let bits = bits.ok_or_else(|| {
                anyhow::anyhow!(
                    "AWQ checkpoint missing required 'bits' field in quantization_config"
                )
            })? as u32;
            if !matches!(bits, 4 | 8) {
                anyhow::bail!(
                    "AWQ checkpoint bits={bits} not supported. Only 4 and 8 bits are recognised."
                );
            }
            if !version.eq_ignore_ascii_case("gemm") {
                anyhow::bail!(
                    "AWQ version '{version}' is not supported (only 'gemm' has a runtime path). \
                     Re-export the checkpoint with autoawq's GEMM kernel or use a different model."
                );
            }
            tracing::info!(
                quant = "awq",
                version = "gemm",
                bits,
                group_size = group_size.unwrap_or(128),
                "AWQ checkpoint detected (W{bits}A16 fused matmul on Metal)"
            );
            Ok(Some(crate::common::weights::QuantScheme::Awq { bits }))
        }
        "fp8" => {
            tracing::info!(
                quant = "fp8",
                "FP8 checkpoint detected; weights will be dequantized at load time (CPU path on Metal)"
            );
            Ok(None)
        }
        "mxfp4" => {
            tracing::info!(
                quant = "mxfp4",
                "MXFP4 checkpoint detected (GPT-OSS experts stay packed; fused Metal matmul)"
            );
            Ok(None)
        }
        "gptq" => {
            let bits = bits.ok_or_else(|| {
                anyhow::anyhow!(
                    "GPTQ checkpoint missing required 'bits' field in quantization_config"
                )
            })?;
            if bits != 4 && bits != 8 {
                anyhow::bail!(
                    "GPTQ checkpoint bits={bits} not supported. Only 4 and 8 bits are recognised."
                );
            }
            let sym = v["sym"].as_bool().unwrap_or(true);
            let desc_act = v["desc_act"].as_bool().unwrap_or(false);
            if desc_act {
                anyhow::bail!(
                    "GPTQ checkpoint has desc_act=true (act-order). The runtime loader \
                     currently only supports desc_act=false (sequential g_idx)."
                );
            }
            let checkpoint_format = v["checkpoint_format"].as_str().unwrap_or("gptq");
            if !checkpoint_format.eq_ignore_ascii_case("gptq") {
                anyhow::bail!(
                    "GPTQ checkpoint_format='{checkpoint_format}' not supported \
                     (only the canonical 'gptq' format is wired)."
                );
            }
            tracing::info!(
                quant = "gptq",
                bits = bits,
                group_size = group_size.unwrap_or(128),
                sym = sym,
                desc_act = desc_act,
                "GPTQ checkpoint detected (dequant-at-load CPU path)"
            );
            Ok(Some(crate::common::weights::QuantScheme::Gptq {
                bits: bits as u32,
                sym,
            }))
        }
        "compressed-tensors" => {
            let format = v["format"].as_str().unwrap_or("");
            if format != "pack-quantized" {
                anyhow::bail!(
                    "compressed-tensors format '{format}' not supported (only 'pack-quantized')"
                );
            }
            let groups = v["config_groups"].as_object().map(|g| g.len()).unwrap_or(0);
            let w = &v["config_groups"]["group_0"]["weights"];
            let num_bits = w["num_bits"].as_u64().unwrap_or(0);
            let symmetric = w["symmetric"].as_bool().unwrap_or(false);
            let wtype = w["type"].as_str().unwrap_or("");
            let strategy = w["strategy"].as_str().unwrap_or("");
            let actorder = w["actorder"].as_str();
            if groups != 1
                || num_bits != 4
                || !symmetric
                || wtype != "int"
                || strategy != "group"
                || actorder.is_some()
            {
                anyhow::bail!(
                    "compressed-tensors config not supported: requires a single group with \
                     int4 symmetric group-strategy weights, no actorder \
                     (got groups={groups}, bits={num_bits}, sym={symmetric}, type='{wtype}', \
                     strategy='{strategy}', actorder={actorder:?})"
                );
            }
            tracing::info!(
                quant = "compressed-tensors",
                bits = 4,
                "pack-quantized int4 checkpoint detected (converted to AWQ layout at load; \
                 W4A16 fused matmul on Metal)"
            );
            Ok(Some(
                crate::common::weights::QuantScheme::CompressedTensors4,
            ))
        }
        "" => Ok(None),
        other => anyhow::bail!(
            "Unknown quantization method '{other}' in quantization_config. \
             Supported: awq (gemm, 4-bit), gptq (4/8-bit, desc_act=false), \
             compressed-tensors (pack-quantized int4), fp8."
        ),
    }
}

/// Logs an informational note for FP8 checkpoints (`torch_dtype:
/// float8_e4m3fn`); purely diagnostic, no effect on parsing.
fn maybe_log_torch_dtype(v: &Value) {
    let Some(torch_dtype) = v["torch_dtype"].as_str() else {
        return;
    };

    if torch_dtype.eq_ignore_ascii_case("float8_e4m3fn") {
        tracing::info!(
            torch_dtype,
            "FP8 checkpoint detected; weights will be dequantized at runtime using *_scale_inv tensors"
        );
    }
}

/// Decodes a `rope_scaling` (or `rope_parameters`) object into a
/// [`RopeScaling`] variant, accepting both the `rope_type` and legacy `type`
/// keys. Unknown types warn and fall back to no scaling rather than failing
/// the load.
fn parse_rope_scaling(v: &Value) -> RopeScaling {
    if v.is_null() {
        return RopeScaling::None;
    }

    let rope_type = v["rope_type"]
        .as_str()
        .or_else(|| v["type"].as_str())
        .unwrap_or("");
    let factor = v["factor"].as_f64().unwrap_or(1.0);

    match rope_type {
        // Explicit "no scaling" marker used by rope_parameters-style configs.
        "default" => RopeScaling::None,
        "linear" => RopeScaling::Linear { factor },
        "llama3" => {
            let low_freq_factor = v["low_freq_factor"].as_f64().unwrap_or(1.0);
            let high_freq_factor = v["high_freq_factor"].as_f64().unwrap_or(1.0);
            let original_max_pos = v["original_max_position_embeddings"]
                .as_u64()
                .unwrap_or(8192) as usize;
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_pos,
            }
        }
        "yarn" => {
            let original_max_pos = v["original_max_position_embeddings"]
                .as_u64()
                .unwrap_or(8192) as usize;
            let beta_fast = v["beta_fast"].as_f64().unwrap_or(32.0);
            let beta_slow = v["beta_slow"].as_f64().unwrap_or(1.0);
            RopeScaling::Yarn {
                factor,
                original_max_pos,
                beta_fast,
                beta_slow,
            }
        }
        "longrope" => {
            let original_max_pos = v["original_max_position_embeddings"]
                .as_u64()
                .unwrap_or(4096) as usize;
            let short_factor = parse_rope_factor(&v["short_factor"], 1.0);
            let long_factor = parse_rope_factor(&v["long_factor"], factor.max(1.0));
            RopeScaling::LongRope {
                short_factor,
                long_factor,
                original_max_pos,
            }
        }
        _ => {
            if !rope_type.is_empty() {
                tracing::warn!(
                    rope_type = %rope_type,
                    "unknown rope_scaling type, falling back to no scaling"
                );
            }
            RopeScaling::None
        }
    }
}

/// Reads a LongRoPE per-dimension factor list, accepting a scalar as a
/// one-element list and substituting `default` when absent or empty.
fn parse_rope_factor(v: &Value, default: f64) -> Vec<f64> {
    match v {
        Value::Number(n) => n.as_f64().map(|x| vec![x]).unwrap_or_else(|| vec![default]),
        Value::Array(arr) => {
            let vals: Vec<f64> = arr.iter().filter_map(Value::as_f64).collect();
            if vals.is_empty() { vec![default] } else { vals }
        }
        _ => vec![default],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    /// Contract: a partial rotary factor stated per attention type reaches the
    /// layers it belongs to, and only those.
    ///
    /// Gemma 4 rotates a quarter of its full-attention heads and all of its
    /// sliding ones. Reading the factor as if it applied to every layer, or not
    /// reading it at all, leaves the slow frequencies of the long-range layers
    /// turning: harmless over a few hundred tokens, and the difference between
    /// an answer and "Theededededed" over a few thousand.
    #[test]
    fn a_partial_rotary_factor_per_attention_type_reaches_only_its_layers() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let cfg = json!({
            "architectures": ["Gemma4ForCausalLM"],
            "hidden_size": 3840,
            "num_hidden_layers": 6,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "intermediate_size": 15360,
            "vocab_size": 262144,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "sliding_window": 1024,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ],
            "rope_parameters": {
                "full_attention": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                    "rope_type": "proportional"
                },
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            }
        });
        fs::write(&config_path, serde_json::to_string(&cfg).unwrap()).unwrap();

        let parsed = parse(config_path.to_str().unwrap()).expect("parse");
        let dims = parsed
            .per_layer_rotary_dims
            .expect("the factor must produce per-layer rotary dims");
        assert_eq!(
            dims,
            vec![256, 256, 256, 256, 256, 128],
            "the sliding layers rotate their whole head, the full-attention one a quarter of its 512"
        );
    }

    /// Contract: multimodal configs nesting LLM params under `text_config`
    /// win over root-level fields on collision.
    #[test]
    fn text_config_overrides_root_fields() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["Mistral3ForConditionalGeneration"],
            "hidden_size": 4096,
            "num_hidden_layers": 6,
            "num_attention_heads": 16,
            "vocab_size": 32000,
            "text_config": {
                "hidden_size": 3072,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "vocab_size": 128256
            }
        });

        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();

        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.vocab_size, 128256);
        assert_eq!(cfg.head_dim, 128);
    }

    /// Contract: the Qwen3.6 MoE hybrid config parses into a blueprint with
    /// the qwen3_5 mechanisms (hybrid layer types, gated attention, partial
    /// RoPE, Gemma norms) plus the MoE fields, with top-k renormalisation
    /// defaulted on as in the reference modeling code.
    #[test]
    fn parses_qwen3_5_moe_hybrid_config() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let config = json!({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 8,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "full_attention_interval": 4,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention",
                    "full_attention", "linear_attention", "linear_attention",
                    "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": false,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}
            }
        });
        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();
        assert_eq!(cfg.moe_num_experts, Some(256));
        assert_eq!(cfg.moe_num_experts_per_tok, Some(8));
        assert!(!cfg.moe_gpt_oss);
        assert!(cfg.quant_scheme.is_none(), "fp8 runs on the dense loader");
        let block = cfg.block_config();
        let moe = block.moe.expect("MoE config present");
        assert!(moe.norm_topk_prob, "qwen3_5_moe always renormalises top-k");
        assert!(
            cfg.linear_attn.is_some(),
            "hybrid GDN parameters parsed (loader applies them per layer)"
        );
        let types = cfg.layer_types.as_ref().expect("layer types");
        assert_eq!(types.len(), 8);
    }

    #[test]
    fn parse_longrope_scaling_from_config() {
        let v = json!({
            "type": "longrope",
            "short_factor": [1.0, 1.5],
            "long_factor": [2.0, 2.5],
            "original_max_position_embeddings": 8192
        });

        match parse_rope_scaling(&v) {
            RopeScaling::LongRope {
                short_factor,
                long_factor,
                original_max_pos,
            } => {
                assert_eq!(short_factor, vec![1.0, 1.5]);
                assert_eq!(long_factor, vec![2.0, 2.5]);
                assert_eq!(original_max_pos, 8192);
            }
            _ => panic!("expected longrope variant"),
        }
    }

    #[test]
    fn parse_unknown_rope_scaling_falls_back_to_none() {
        let v = json!({
            "type": "mystery_rope",
            "factor": 2.0
        });
        assert!(matches!(parse_rope_scaling(&v), RopeScaling::None));
    }

    /// Contract: YaRN scaling in the newer `rope_parameters` key (no
    /// `rope_scaling`) is picked up, including its nested `rope_theta`.
    #[test]
    fn mistral_v3_rope_parameters_yarn_picked_up() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let config = json!({
            "architectures": ["Mistral3ForConditionalGeneration"],
            "text_config": {
                "hidden_size": 3072,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "vocab_size": 131072,
                "max_position_embeddings": 262144,
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": 16.0,
                    "rope_theta": 1000000.0,
                    "original_max_position_embeddings": 16384,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0
                }
            }
        });
        fs::write(&config_path, config.to_string()).unwrap();
        let cfg = parse(config_path.to_str().unwrap()).unwrap();
        assert!(matches!(
            cfg.rope_scaling,
            RopeScaling::Yarn { factor, original_max_pos, beta_fast, beta_slow }
                if factor == 16.0
                && original_max_pos == 16384
                && beta_fast == 32.0
                && beta_slow == 1.0
        ));
        assert_eq!(cfg.rope_theta, 1_000_000.0);
    }

    /// Contract: Gemma2 alternates sliding/global layers from its arch
    /// defaults alone; its configs publish no `layer_types`.
    #[test]
    fn gemma2_has_alternating_sliding_windows_without_layer_types() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["Gemma2ForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "vocab_size": 256000,
            "sliding_window": 4096
        });

        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();

        assert_eq!(cfg.sliding_window, Some(4096));
        assert_eq!(
            cfg.per_layer_sliding_windows,
            Some(vec![Some(4096), None, Some(4096), None])
        );
    }

    /// Contract: a checkpoint that states its per-layer attention as a period
    /// rather than a list gets the same geometry either way, and its windowed
    /// layers get the local rope base.
    ///
    /// Gemma 3 ships `sliding_window_pattern` and no `layer_types`: every
    /// sixth layer attends to everything, the rest to five hundred and twelve
    /// tokens, and those windowed layers rotate on `rope_local_base_freq`.
    /// Read as a list alone it came out windowed on all twenty-six layers with
    /// one base, which left the 1B checkpoint no path longer than its window:
    /// it answered garbage at eight hundred tokens and nothing at fifteen
    /// hundred.
    #[test]
    fn a_window_period_places_the_full_attention_layers_and_the_local_rope_base() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let config = json!({
            "architectures": ["Gemma3ForCausalLM"],
            "hidden_size": 1152,
            "intermediate_size": 6912,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "vocab_size": 262144,
            "sliding_window": 512,
            "sliding_window_pattern": 6,
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0
        });
        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();
        let windows = cfg.per_layer_sliding_windows.expect("a window per layer");
        let thetas = cfg.per_layer_rope_thetas.expect("a rope base per layer");
        for layer in 0usize..12 {
            let full = (layer + 1).is_multiple_of(6);
            assert_eq!(
                windows[layer],
                if full { None } else { Some(512) },
                "layer {layer} attention span"
            );
            assert_eq!(
                thetas[layer],
                if full { 1_000_000.0 } else { 10_000.0 },
                "layer {layer} rope base"
            );
        }
    }

    /// Contract: the alternating pattern stays scoped to Gemma2; Gemma3
    /// applies its sliding window uniformly.
    #[test]
    fn gemma3_does_not_force_alternating_sliding_windows() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["Gemma3ForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "vocab_size": 256000,
            "sliding_window": 4096
        });

        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();

        assert_eq!(cfg.sliding_window, Some(4096));
        assert!(cfg.per_layer_sliding_windows.is_none());
    }

    #[test]
    fn missing_tie_word_embeddings_on_gemma_defaults_to_true() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["Gemma2ForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "vocab_size": 256000,
        });
        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();
        assert!(cfg.tie_word_embeddings);
    }

    #[test]
    fn missing_tie_word_embeddings_on_non_gemma_defaults_to_false() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "vocab_size": 32000,
        });
        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();
        assert!(!cfg.tie_word_embeddings);
    }

    #[test]
    fn explicit_tie_word_embeddings_is_respected_on_gemma() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["GemmaForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "vocab_size": 256000,
            "tie_word_embeddings": false
        });
        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();
        assert!(!cfg.tie_word_embeddings);
    }

    /// Contract: Granite's four scalar multipliers reach the blueprint with
    /// their Granite semantics, in particular `attention_multiplier` is the
    /// softmax scale itself, not a divisor to invert.
    #[test]
    fn granite_multipliers_are_parsed() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["GraniteForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 49159,
            "attention_multiplier": 0.015625,
            "embedding_multiplier": 12.0,
            "residual_multiplier": 0.22,
            "logits_scaling": 8.0,
            "rope_theta": 10000000.0,
            "tie_word_embeddings": true
        });
        fs::write(&config_path, config.to_string()).unwrap();

        let cfg = parse(config_path.to_str().unwrap()).unwrap();
        assert_eq!(cfg.attention_scale, Some(0.015625));
        assert_eq!(cfg.embed_scale, Some(12.0));
        assert_eq!(cfg.residual_multiplier, Some(0.22));
        assert_eq!(cfg.logits_scaling, Some(8.0));
        assert!(cfg.tie_word_embeddings);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
    }

    #[test]
    fn non_granite_configs_leave_multipliers_unset() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "vocab_size": 32000
        });
        fs::write(&config_path, config.to_string()).unwrap();

        let cfg = parse(config_path.to_str().unwrap()).unwrap();
        assert_eq!(cfg.attention_scale, None);
        assert_eq!(cfg.embed_scale, None);
        assert_eq!(cfg.residual_multiplier, None);
        assert_eq!(cfg.logits_scaling, None);
    }

    #[test]
    fn granite_moe_variants_are_rejected_with_reason() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        for arch in ["GraniteMoeForCausalLM", "GraniteMoeHybridForCausalLM"] {
            let config = json!({
                "architectures": [arch],
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "vocab_size": 49155
            });
            fs::write(&config_path, config.to_string()).unwrap();
            let err = match parse(config_path.to_str().unwrap()) {
                Ok(_) => panic!("expected {arch} to be rejected"),
                Err(e) => e,
            };
            assert!(
                err.to_string().contains("not supported"),
                "expected a clean unsupported error for {arch}, got: {err}"
            );
        }
    }

    /// Contract: a checkpoint quantized by MLX is refused with its packing
    /// named, whether its config carries MLX's `quantization` object alone or
    /// repeats it as `quantization_config`.
    ///
    /// The second form has no `quant_method`, which reads as "not quantized":
    /// the load then went on to packed `U32` weights and failed on "FFN shape
    /// mismatch ... gate/up dim0 must both be 608", after `pull` had fetched
    /// every file (Qwen2.5-0.5B-Instruct-4bit, 2026-12-26).
    #[test]
    fn an_mlx_quantized_checkpoint_is_refused_with_its_packing() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let packing = json!({"group_size": 64, "bits": 4});

        for repeated in [false, true] {
            let mut config = json!({
                "architectures": ["Qwen2ForCausalLM"],
                "hidden_size": 896,
                "num_hidden_layers": 24,
                "num_attention_heads": 14,
                "num_key_value_heads": 2,
                "vocab_size": 151936,
                "quantization": packing
            });
            if repeated {
                config["quantization_config"] = packing.clone();
            }
            fs::write(&config_path, config.to_string()).unwrap();
            let err = match parse(config_path.to_str().unwrap()) {
                Ok(_) => panic!("an MLX-quantized config parsed (repeated: {repeated})"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("quantized by MLX (affine, 4 bits, groups of 64)"),
                "the refusal does not name the packing (repeated: {repeated}): {err}"
            );
        }
    }

    /// Contract: only MLX's own `quantization` object marks a checkpoint as
    /// quantized by MLX. A float MLX checkpoint has none, and the packings
    /// that are read state theirs under `quantization_config`.
    #[test]
    fn only_the_mlx_quantization_object_marks_an_mlx_packing() {
        let float = json!({"architectures": ["Qwen2ForCausalLM"], "torch_dtype": "bfloat16"});
        let awq = json!({"quantization_config": {"quant_method": "awq", "bits": 4}});
        let mode = json!({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}});

        assert_eq!(mlx_quantized_reason(&float), None);
        assert_eq!(mlx_quantized_reason(&awq), None);
        assert!(
            mlx_quantized_reason(&mode)
                .unwrap()
                .contains("(mxfp4, 4 bits, groups of 32)")
        );
    }

    #[test]
    fn parse_accepts_fp8_torch_dtype() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.json");

        let config = json!({
            "architectures": ["Mistral3ForConditionalGeneration"],
            "hidden_size": 3072,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "torch_dtype": "float8_e4m3fn"
        });

        fs::write(&config_path, serde_json::to_string_pretty(&config).unwrap()).unwrap();

        let cfg = parse(config_path.to_string_lossy().as_ref()).unwrap();

        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
    }
}
