use std::io::Write;
use std::path::{Path, PathBuf};

use crate::common::gguf_header::{GgufHeader, TensorEntry, type_name};
use anyhow::Result;
use candle_core::quantized::gguf_file;

const HF_ENDPOINT: &str = "https://huggingface.co";

pub struct EstimateArgs {
    pub model: String,
    pub models_dir: PathBuf,
    pub token: Option<String>,
    pub context_len: usize,
    pub num_sequences: usize,
}

pub fn run_estimate(args: &EstimateArgs) -> Result<()> {
    let local_path = resolve_local_path(&args.model, &args.models_dir);

    if let Some(path) = local_path {
        estimate_local(&path, &args.model, args.context_len, args.num_sequences)
    } else if args.model.contains('/') {
        estimate_remote(
            &args.model,
            args.token.as_deref(),
            args.context_len,
            args.num_sequences,
        )
    } else {
        anyhow::bail!(
            "Model '{}' not found in {}.\n\
             For remote estimation use a HF repo ID (e.g. Qwen/Qwen3-1.7B-GGUF).",
            args.model,
            args.models_dir.display()
        )
    }
}

fn resolve_local_path(model: &str, models_dir: &Path) -> Option<PathBuf> {
    if model.starts_with('/') || model.starts_with('.') {
        let p = PathBuf::from(model);
        if p.exists() {
            return Some(p);
        }
    }
    crate::models::loader::resolve_model_path(models_dir, model)
}

fn estimate_local(dir: &Path, model_id: &str, ctx_len: usize, num_seqs: usize) -> Result<()> {
    if let Some(gguf_path) = gguf_file_for(dir, model_id)? {
        return estimate_local_gguf(&gguf_path, ctx_len, num_seqs);
    }
    let has_st = std::fs::read_dir(dir)?.any(|e| {
        e.ok()
            .map(|e| {
                e.file_name()
                    .to_string_lossy()
                    .to_lowercase()
                    .ends_with(".safetensors")
            })
            .unwrap_or(false)
    });
    if has_st {
        return estimate_local_safetensors(dir, ctx_len, num_seqs);
    }
    anyhow::bail!("No GGUF or safetensors files found in {}", dir.display())
}

/// The GGUF file `model_id` names inside `dir`, chosen the way the server
/// chooses it, so an estimate describes the variant that would load. A folder
/// holding several variants used to answer for whichever file came first:
/// asked about a Q5_K_M, the estimate reported the Q4_K_M beside it.
///
/// ## Errors
/// Fails when the folder holds several variants and none matches the id.
fn gguf_file_for(dir: &Path, model_id: &str) -> Result<Option<PathBuf>> {
    let Some(all) = crate::models::loader::find_gguf_files(dir) else {
        return Ok(None);
    };
    if all.is_empty() {
        return Ok(None);
    }
    let chosen = crate::models::loader::select_gguf_paths(dir, model_id, all)?;
    Ok(chosen.into_iter().next())
}

fn estimate_local_gguf(gguf_path: &Path, ctx_len: usize, num_seqs: usize) -> Result<()> {
    let model_name = gguf_path
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "Unknown".to_string());

    let header = GgufHeader::read(gguf_path)
        .map_err(|e| anyhow::anyhow!("Cannot parse GGUF header: {e}"))?;
    let content = &header.content;

    let arch =
        meta_string(content, "general.architecture").unwrap_or_else(|| "unknown".to_string());
    let prefix = &arch;

    let weights_bytes = std::fs::metadata(gguf_path)?.len() as usize;

    let filename = gguf_path.file_name().unwrap_or_default().to_string_lossy();
    let quant_str = extract_quant_from_filename(&filename)
        .or_else(|| detect_quant_from_header(&header))
        .unwrap_or_else(|| "unknown".to_string());

    let geometry = read_geometry_from_content(content, prefix).ok();

    println!();
    println!("  Model    {}", model_name);
    println!("  File     {}", gguf_path.display());
    println!("  Arch     {}", arch);
    println!("  Format   {}", quant_str);
    let mut composition = crate::models::gguf_probe::Composition::default();
    for e in &header.tensors {
        composition.add(&e.name, e.type_id);
    }
    println!("  Tensors  {}", composition.line());
    println!();
    print_weights_kv_total(weights_bytes, geometry.as_ref(), ctx_len, num_seqs);
    print_accuracy_line(&quant_str);

    Ok(())
}

fn estimate_local_safetensors(dir: &Path, ctx_len: usize, num_seqs: usize) -> Result<()> {
    let model_name = dir
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "Unknown".to_string());

    let mut weights_bytes: usize = 0;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if name.ends_with(".safetensors") {
            weights_bytes += entry.metadata()?.len() as usize;
        }
    }

    let config_path = dir.join("config.json");
    let geometry = if config_path.exists() {
        parse_geometry_from_config_file(&config_path).ok()
    } else {
        None
    };

    let dtype_str = read_torch_dtype(&config_path).unwrap_or_else(|| "BF16".to_string());
    let is_fp8 =
        dtype_str.to_uppercase().contains("FLOAT8") || dtype_str.to_uppercase().contains("F8E4M3");
    let quant_info = read_quantization_config(&config_path);

    let (effective_bytes, format_label, accuracy_label) = if let Some(qi) = quant_info.as_ref() {
        if qi.method.eq_ignore_ascii_case("fp8") {
            (
                weights_bytes * 2,
                "FP8 (E4M3, block-scaled) safetensors  (Metal: dequantized to BF16 at load, 2× file size; streamed experts stay F8)".to_string(),
                "Quality ~lossless  (FP8 weights, near-bf16 quality)",
            )
        } else if is_packed_int_method(&qi.method)
            && let Some(expansion) = awq_qweight_expansion(qi.bits.unwrap_or(4))
        {
            let (total_bytes, qweight_bytes) =
                sum_safetensors_bytes(dir).unwrap_or((weights_bytes, 0));
            let other_bytes = total_bytes.saturating_sub(qweight_bytes);
            let mut runtime_bytes = other_bytes + (qweight_bytes as f64 * expansion) as usize;
            let bits = qi.bits.unwrap_or(4);
            let tied_extra = (bits == 4)
                .then(|| tied_lm_head_extra_bytes_from_file(&config_path))
                .flatten();
            if let Some(extra) = tied_extra {
                runtime_bytes += extra;
            }
            let gs = qi.group_size.unwrap_or(128);
            let version = qi
                .version
                .clone()
                .unwrap_or_else(|| "gemm".to_string())
                .to_lowercase();
            let resident_note = if tied_extra.is_some() {
                "W4A16 + tied lm_head quantised to 4-bit"
            } else {
                "W4A16: 4-bit weights stay resident"
            };
            let method = packed_method_label(&qi.method);
            let label = format!(
                "{method} {bits}-bit ({version}, group_size={gs}) safetensors  ({resident_note})"
            );
            (
                runtime_bytes,
                label,
                "Quality ~lossy  (AWQ-calibrated 4-bit weights, near-fp16 quality)",
            )
        } else {
            (
                weights_bytes,
                format!("{} safetensors  (unsupported variant)", qi.method),
                "Quality unknown",
            )
        }
    } else if is_fp8 {
        (
            weights_bytes * 2,
            format!("{dtype_str} safetensors  (Metal: dequantized to BF16 at load, 2× file size)"),
            "Quality 100%  (full-precision weights)",
        )
    } else {
        (
            weights_bytes,
            format!("{dtype_str} safetensors"),
            "Quality 100%  (full-precision weights)",
        )
    };

    println!();
    println!("  Model    {}", model_name);
    println!("  Dir      {}", dir.display());
    println!("  Format   {}", format_label);
    println!();
    print_weights_kv_total(effective_bytes, geometry.as_ref(), ctx_len, num_seqs);
    println!("  {}", accuracy_label);
    println!();

    Ok(())
}

fn estimate_remote(
    repo_id: &str,
    token: Option<&str>,
    ctx_len: usize,
    num_seqs: usize,
) -> Result<()> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .user_agent(concat!("oxydllm/", env!("CARGO_PKG_VERSION")))
        .build()?;

    print!("  Fetching file list for {}...", repo_id);
    std::io::stdout().flush().ok();

    let url = format!("{}/api/models/{}?blobs=true", HF_ENDPOINT, repo_id);
    let mut req = client.get(&url);
    if let Some(tok) = token {
        req = req.bearer_auth(tok);
    }
    let resp = req.send()?;
    let status = resp.status().as_u16();
    if !(200..=299).contains(&status) {
        anyhow::bail!("HuggingFace returned HTTP {} for '{}'", status, repo_id);
    }
    let json: serde_json::Value = resp.json()?;
    println!(" done");

    let siblings = json["siblings"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Unexpected HF API response (missing 'siblings')"))?;

    let mut gguf_files: Vec<(String, u64)> = siblings
        .iter()
        .filter_map(|s| {
            let name = s["rfilename"].as_str()?;
            if !name.to_lowercase().ends_with(".gguf") {
                return None;
            }
            let size = s["lfs"]["size"]
                .as_u64()
                .or_else(|| s["size"].as_u64())
                .unwrap_or(0);
            Some((name.to_string(), size))
        })
        .collect();
    gguf_files.sort_by_key(|(_, size)| *size);

    let safetensors_bytes: u64 = siblings
        .iter()
        .filter_map(|s| {
            let name = s["rfilename"].as_str()?;
            if !name.to_lowercase().ends_with(".safetensors") {
                return None;
            }
            s["lfs"]["size"].as_u64().or_else(|| s["size"].as_u64())
        })
        .sum();

    let primary_config_json = fetch_remote_config_json(&client, repo_id, token);
    let fallback_config_json = if primary_config_json.is_none() {
        let base_repo = repo_id.trim_end_matches("-GGUF").trim_end_matches("-gguf");
        if base_repo != repo_id {
            fetch_remote_config_json(&client, base_repo, token)
        } else {
            None
        }
    } else {
        None
    };
    let config_json = primary_config_json.or(fallback_config_json);
    let geometry = config_json.as_ref().and_then(parse_geometry_from_json);
    let quant_info = config_json.as_ref().and_then(parse_quantization_from_json);

    println!();
    println!("  Model  {}  (remote)", repo_id);

    if !gguf_files.is_empty() {
        println!();
        let kv_header = format!("  {:>9}", "KV cache");
        println!(
            "  {:<26}  {:>9}{kv_header}  {:>10}  Quality",
            "Format", "Weights", "Total"
        );
        println!("  {}", "─".repeat(72));

        let recommended = best_recommendation(&gguf_files);

        for (filename, size) in &gguf_files {
            let quant = extract_quant_from_filename(filename).unwrap_or_else(|| "?".to_string());
            let kv_bytes = geometry
                .as_ref()
                .map(|g| kv_cache_bytes(g, ctx_len, num_seqs));
            let total = kv_bytes.map(|kv| *size as usize + kv);
            let kv_str = kv_bytes.map(fmt_bytes).unwrap_or_else(|| "?".to_string());
            let total_str = total.map(fmt_bytes).unwrap_or_else(|| "?".to_string());
            let acc = quant_accuracy_str(&quant);
            let star = if Some(filename.as_str()) == recommended {
                " ★"
            } else {
                ""
            };

            println!(
                "  {:<26}  {:>9}  {:>9}  {:>10}  {}{}",
                quant,
                fmt_bytes(*size as usize),
                kv_str,
                total_str,
                acc,
                star,
            );
        }

        println!();
        if geometry.is_some() {
            println!(
                "  ★ recommended  |  KV cache: {} ctx × {} seq (BF16)",
                ctx_len, num_seqs
            );
        } else {
            println!("  ★ recommended  |  KV cache: unavailable (config.json not in repo)");
        }
    }

    if safetensors_bytes > 0 {
        println!();
        let is_fp8_quant = quant_info
            .as_ref()
            .is_some_and(|qi| qi.method.eq_ignore_ascii_case("fp8"));
        let is_awq = !is_fp8_quant
            && quant_info
                .as_ref()
                .filter(|qi| is_packed_int_method(&qi.method))
                .and_then(|qi| awq_qweight_expansion(qi.bits.unwrap_or(4)))
                .is_some();

        let packed_bits = quant_info.as_ref().and_then(|qi| qi.bits).unwrap_or(4);
        let tied_extra = if is_awq && packed_bits == 4 {
            config_json.as_ref().and_then(tied_lm_head_extra_bytes)
        } else {
            None
        };

        let (runtime_weight_bytes, approx) = if is_awq {
            (safetensors_bytes as usize + tied_extra.unwrap_or(0), true)
        } else {
            (safetensors_bytes as usize, false)
        };

        let kv_bytes = geometry
            .as_ref()
            .map(|g| kv_cache_bytes(g, ctx_len, num_seqs));
        let kv_str = kv_bytes.map(fmt_bytes).unwrap_or_else(|| "?".to_string());
        let total = kv_bytes.map(|b| b + runtime_weight_bytes);
        let total_str = total.map(fmt_bytes).unwrap_or_else(|| "?".to_string());
        println!("  {}", "─".repeat(72));
        let (label, accuracy) = if is_awq {
            let bits = packed_bits;
            let method = quant_info
                .as_ref()
                .map(|qi| packed_method_label(&qi.method))
                .unwrap_or_else(|| "AWQ".to_string());
            let label = if tied_extra.is_some() {
                format!("{method} {bits}-bit safetensors  (+ 4-bit tied lm_head)")
            } else {
                format!("{method} {bits}-bit safetensors")
            };
            (label, "~lossy")
        } else if is_fp8_quant {
            ("FP8 (E4M3) safetensors".to_string(), "~lossless")
        } else {
            ("safetensors (F32/BF16)".to_string(), "100%")
        };
        println!(
            "  {:<26}  {:>9}  {:>9}  {:>10}  {}",
            label,
            fmt_bytes(runtime_weight_bytes),
            kv_str,
            total_str,
            accuracy,
        );
        if approx {
            println!(
                "  (AWQ runtime weights ≈ {}: W4A16 keeps the packed 4-bit weights resident on Metal. Approximate: pull then re-estimate locally for an exact figure.)",
                fmt_bytes(runtime_weight_bytes)
            );
        }
    }

    if gguf_files.is_empty() && safetensors_bytes == 0 {
        println!();
        println!("  No GGUF or safetensors files found in this repository.");
    }

    println!();
    Ok(())
}

pub(crate) fn fetch_remote_config_json(
    client: &reqwest::blocking::Client,
    repo_id: &str,
    token: Option<&str>,
) -> Option<serde_json::Value> {
    let url = format!("{}/{}/resolve/main/config.json", HF_ENDPOINT, repo_id);
    let mut req = client.get(&url);
    if let Some(tok) = token {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json().ok()
}

/// True for the packed-integer quantization methods whose weights stay
/// packed at runtime (AWQ-class expansion applies). FP8 checkpoints carry a
/// `quantization_config` too but dequantize to BF16 on Metal.
fn is_packed_int_method(method: &str) -> bool {
    matches!(
        method.to_ascii_lowercase().as_str(),
        "awq" | "gptq" | "compressed-tensors" | "compressed_tensors"
    )
}

fn parse_quantization_from_json(json: &serde_json::Value) -> Option<QuantInfo> {
    let qc = json.get("quantization_config")?;
    let method = qc["quant_method"].as_str()?.to_string();
    Some(QuantInfo {
        method,
        bits: qc["bits"].as_u64(),
        group_size: qc["group_size"].as_u64(),
        version: qc["version"].as_str().map(|s| s.to_string()),
    })
}

struct ModelGeometry {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

fn read_geometry_from_content(content: &gguf_file::Content, prefix: &str) -> Result<ModelGeometry> {
    let num_layers = meta_u32(content, &format!("{prefix}.block_count"))
        .ok_or_else(|| anyhow::anyhow!("missing block_count"))? as usize;
    let num_attn_heads = meta_u32(content, &format!("{prefix}.attention.head_count"))
        .ok_or_else(|| anyhow::anyhow!("missing head_count"))? as usize;
    let num_kv_heads = meta_u32(content, &format!("{prefix}.attention.head_count_kv"))
        .ok_or_else(|| anyhow::anyhow!("missing head_count_kv"))? as usize;

    let head_dim = meta_u32(content, &format!("{prefix}.attention.key_length"))
        .map(|v| v as usize)
        .unwrap_or_else(|| {
            content
                .tensor_infos
                .get("blk.0.attn_q.weight")
                .map(|info| info.shape.dims()[0] / num_attn_heads)
                .unwrap_or(64)
        });

    Ok(ModelGeometry {
        num_layers,
        num_kv_heads,
        head_dim,
    })
}

fn parse_geometry_from_config_file(path: &Path) -> Result<ModelGeometry> {
    let content = std::fs::read_to_string(path)?;
    let json: serde_json::Value = serde_json::from_str(&content)?;
    parse_geometry_from_json(&json)
        .ok_or_else(|| anyhow::anyhow!("Could not parse model geometry from config.json"))
}

fn parse_geometry_from_json(json: &serde_json::Value) -> Option<ModelGeometry> {
    let root = if json["text_config"].is_object() {
        let mut merged = json.clone();
        if let (Some(obj), Some(text)) = (merged.as_object_mut(), json["text_config"].as_object()) {
            for (k, v) in text {
                obj.entry(k).or_insert_with(|| v.clone());
            }
        }
        std::borrow::Cow::Owned(merged)
    } else {
        std::borrow::Cow::Borrowed(json)
    };

    let num_layers = root["num_hidden_layers"].as_u64()? as usize;
    let num_kv_heads = root["num_key_value_heads"]
        .as_u64()
        .or_else(|| root["num_attention_heads"].as_u64())? as usize;
    let head_dim = if let Some(hd) = root["head_dim"].as_u64() {
        hd as usize
    } else {
        let hidden = root["hidden_size"].as_u64()? as usize;
        let heads = root["num_attention_heads"].as_u64()? as usize;
        hidden / heads
    };
    Some(ModelGeometry {
        num_layers,
        num_kv_heads,
        head_dim,
    })
}

fn kv_cache_bytes(g: &ModelGeometry, ctx_len: usize, num_seqs: usize) -> usize {
    let bytes = 2u128
        .checked_mul(g.num_layers as u128)
        .and_then(|v| v.checked_mul(g.num_kv_heads as u128))
        .and_then(|v| v.checked_mul(g.head_dim as u128))
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_mul(ctx_len as u128))
        .and_then(|v| v.checked_mul(num_seqs as u128));

    bytes
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(usize::MAX)
}

fn print_weights_kv_total(
    weights_bytes: usize,
    geometry: Option<&ModelGeometry>,
    ctx_len: usize,
    num_seqs: usize,
) {
    println!("  Weights  {}", fmt_bytes(weights_bytes));
    if let Some(g) = geometry {
        let kv = kv_cache_bytes(g, ctx_len, num_seqs);
        let total = weights_bytes + kv;
        println!(
            "  KV cache {}  ({} ctx × {} seq, BF16)",
            fmt_bytes(kv),
            ctx_len,
            num_seqs,
        );
        println!("           {}", "─".repeat(12));
        println!("  Total    {}", fmt_bytes(total));
    } else {
        println!("  KV cache ?  (architecture info unavailable)");
    }
    println!();
}

fn print_accuracy_line(quant: &str) {
    if let Some((pct, desc)) = quant_accuracy(quant) {
        println!(
            "  Quality {}  ({}; typical for the label, not measured on this model)",
            pct, desc
        );
    }
    println!();
}

/// The quantization label carried by a GGUF filename, e.g. `Q4_K_M` from
/// `Qwen3.8-27B-UD-Q4_K_M.gguf` and `Q4_K_M-FP16` from
/// `gemma-2-9b-it-Q4_K_M-fp16.gguf`.
///
/// Reads the label from the name's structure rather than matching a list of
/// known ones, because publishers keep inventing suffixes: unsloth's dynamic
/// quants alone add `_XL` to most of the K family, and a fixed list silently
/// truncates `Q6_K_XL` to `Q6_K`, which then collides with the real `Q6_K` and
/// with `Q6_K_M` in the same repository. A label is the last dash-separated
/// segment that opens like a quantization (`Q4`, `IQ2`, `BF16`, `F16`, `F32`),
/// taken whole, with a precision the publisher appends after it kept as part
/// of the label, so an unfamiliar suffix survives instead of being cut off.
pub fn extract_quant_from_filename(filename: &str) -> Option<String> {
    let stem = filename
        .rsplit('/')
        .next()
        .unwrap_or(filename)
        .strip_suffix(".gguf")
        .unwrap_or(filename);

    let segments: Vec<&str> = stem.split(['-', '.']).collect();
    let start = segments
        .iter()
        .rposition(|seg| is_quant_segment(seg) && !is_precision_segment(seg))
        .or_else(|| segments.iter().rposition(|seg| is_quant_segment(seg)))?;
    // A precision the publisher appends after the label names a different
    // file: bartowski ships `Q4_K_M` beside `Q4_K_M-fp16`, whose embedding
    // and output stay in half precision, and a label that stopped at the
    // quantization made the two one variant, with the larger file winning
    // the download. A split suffix is not kept.
    let label: Vec<String> = segments[start..]
        .iter()
        .take_while(|seg| is_quant_segment(seg) || is_precision_segment(seg))
        .map(|seg| seg.to_uppercase())
        .collect();
    Some(label.join("-"))
}

/// Whether a filename segment names a floating-point precision.
fn is_precision_segment(seg: &str) -> bool {
    matches!(
        seg.to_uppercase().as_str(),
        "FP16" | "FP32" | "F16" | "F32" | "BF16"
    )
}

/// Whether a filename segment opens like a quantization label.
fn is_quant_segment(seg: &str) -> bool {
    let u = seg.to_uppercase();
    if matches!(u.as_str(), "BF16" | "F16" | "F32") {
        return true;
    }
    let rest = u
        .strip_prefix("IQ")
        .or_else(|| u.strip_prefix('Q'))
        .unwrap_or("");
    let mut chars = rest.chars();
    match chars.next() {
        Some(c) if c.is_ascii_digit() => chars.all(|c| c.is_ascii_alphanumeric() || c == '_'),
        _ => false,
    }
}

/// The weight whose type stands for the file's: the first layer's down
/// projection, or its query projection where there is none.
fn leading_weight(header: &GgufHeader) -> Option<&TensorEntry> {
    let find = |name: &str| header.tensors.iter().find(|e| e.name == name);
    find("blk.0.ffn_down.weight").or_else(|| find("blk.0.attn_q.weight"))
}

fn detect_quant_from_header(header: &GgufHeader) -> Option<String> {
    leading_weight(header).map(|e| type_name(e.type_id))
}

/// The quality a quantization label typically retains against FP16, as a
/// rule of thumb, with a phrase for the estimate report.
///
/// This is a lookup by label, not a measurement: nothing here reads the file or
/// runs the model. It ranks the families reasonably and says nothing reliable
/// about a given checkpoint, since a small model loses far more at two bits
/// than a large one, and since publishers do not agree on what a label holds:
/// unsloth's "Q4_K_M" of a 27B keeps three quarters of its tensors in IQ4_XS.
/// The header of the chosen variant is what says what a file holds, and
/// [`crate::models::gguf_probe`] reads it before a download.
fn quant_accuracy(quant: &str) -> Option<(&'static str, &'static str)> {
    match quant.to_uppercase().as_str() {
        "IQ1_S" | "IQ1_M" => Some(("~92%", "extremely aggressive, strong degradation")),
        "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ2_M" | "Q2_K" | "Q2_K_S" => {
            Some(("~95%", "aggressive, noticeable quality loss"))
        }
        "IQ3_XXS" | "IQ3_XS" | "IQ3_S" | "Q3_K_S" => Some(("~96%", "compact, some quality loss")),
        "Q3_K" | "Q3_K_M" | "IQ3_M" | "IQ3_K_S" => Some(("~96.5%", "compact, moderate quality")),
        "Q3_K_L" | "IQ3_K_M" => Some(("~97%", "compact, good quality")),
        "Q4_0" | "Q4_1" => Some(("~97.5%", "good compression")),
        "Q4_K_S" | "IQ4_XS" => Some(("~97.8%", "good balance")),
        "Q4_K" | "Q4_K_M" | "IQ4_NL" => Some(("~98.5%", "excellent balance, recommended")),
        "Q5_0" | "Q5_1" => Some(("~98.8%", "high quality")),
        "Q5_K" | "Q5_K_S" => Some(("~99%", "high quality")),
        "Q5_K_M" => Some(("~99.2%", "high quality")),
        "Q6_K" | "Q6_K_L" => Some(("~99.5%", "near-lossless")),
        "Q8_0" | "Q8_K" | "Q8_K_M" | "Q8_K_S" => Some(("~99.7%", "near-lossless")),
        "F16" | "BF16" => Some(("~99.9%", "floating point, baseline")),
        "F32" => Some(("100%", "full precision")),
        _ => None,
    }
}

/// The typical quality of `quant`, or of its base label with a floor marker
/// when the label carries a suffix the table does not list.
///
/// Publishers append `_L`, `_XL` and the like to a base quantization to say
/// that some tensors are kept at higher precision, so the base's figure is a
/// floor for the variant, not an unknown. A label nobody can place stays `?`.
pub fn quant_accuracy_str(quant: &str) -> String {
    if let Some((pct, _)) = quant_accuracy(quant) {
        return pct.to_string();
    }
    let upper = quant.to_uppercase();
    if let Some((base, suffix)) = upper.rsplit_once('_')
        && matches!(suffix, "L" | "XL" | "M" | "S")
        && let Some((pct, _)) = quant_accuracy(base)
    {
        return format!(">={pct}");
    }
    "?".to_string()
}

fn best_recommendation(files: &[(String, u64)]) -> Option<&str> {
    if let Some((name, _)) = files.iter().find(|(f, _)| {
        extract_quant_from_filename(f)
            .map(|q| q.eq_ignore_ascii_case("Q4_K_M"))
            .unwrap_or(false)
    }) {
        return Some(name.as_str());
    }
    files.iter().find_map(|(name, _)| {
        let q = extract_quant_from_filename(name)?;
        match q.to_uppercase().as_str() {
            "Q4_K_S" | "Q4_K" | "Q4_0" | "Q4_1" | "IQ4_NL" | "IQ4_XS" => Some(name.as_str()),
            _ => None,
        }
    })
}

/// Approximate expansion factor from GGUF on-disk size to F32 loaded size.
/// On CPU every tensor is dequantized to F32 at load (Q4_K_M ≈ 7×, Q8_0 ≈ 4×).
pub fn gguf_cpu_expansion(gguf_path: &Path) -> f64 {
    let Ok(header) = GgufHeader::read(gguf_path) else {
        return 7.0;
    };
    match leading_weight(&header).map(|e| e.type_id) {
        Some(0) => 1.0,
        Some(1 | 30) => 2.0,
        Some(8 | 15) => 4.0,
        Some(14) => 5.0,
        Some(6 | 7 | 13) => 6.0,
        Some(2 | 3 | 12 | 20 | 23) => 7.5,
        Some(11 | 21) => 10.0,
        Some(10) => 13.0,
        _ => 7.0,
    }
}

fn meta_u32(content: &gguf_file::Content, key: &str) -> Option<u32> {
    content.metadata.get(key).and_then(|v| v.to_u32().ok())
}

fn meta_string(content: &gguf_file::Content, key: &str) -> Option<String> {
    content
        .metadata
        .get(key)
        .and_then(|v| v.to_string().ok().cloned())
}

fn read_torch_dtype(config_path: &Path) -> Option<String> {
    let content = std::fs::read_to_string(config_path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&content).ok()?;
    json["torch_dtype"].as_str().map(|s| s.to_uppercase())
}

#[derive(Clone)]
pub struct QuantInfo {
    pub method: String,
    pub bits: Option<u64>,
    pub group_size: Option<u64>,
    pub version: Option<String>,
}

pub fn read_quantization_config(config_path: &Path) -> Option<QuantInfo> {
    let content = std::fs::read_to_string(config_path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&content).ok()?;
    let qc = json.get("quantization_config")?;
    let method = qc["quant_method"].as_str()?.to_string();
    Some(QuantInfo {
        method,
        bits: qc["bits"].as_u64(),
        group_size: qc["group_size"].as_u64(),
        version: qc["version"].as_str().map(|s| s.to_string()),
    })
}

pub fn awq_qweight_expansion(bits: u64) -> Option<f64> {
    match bits {
        4 | 8 => Some(1.0),
        _ => None,
    }
}

/// The packed-int method as the label prints it: `AWQ`, `GPTQ`, or the
/// compressed-tensors name as written.
fn packed_method_label(method: &str) -> String {
    if method.eq_ignore_ascii_case("compressed-tensors") {
        method.to_string()
    } else {
        method.to_uppercase()
    }
}

fn tied_lm_head_extra_bytes(config_json: &serde_json::Value) -> Option<usize> {
    let root = if config_json["text_config"].is_object() {
        let mut merged = config_json.clone();
        if let (Some(obj), Some(text)) = (
            merged.as_object_mut(),
            config_json["text_config"].as_object(),
        ) {
            for (k, v) in text {
                obj.entry(k).or_insert_with(|| v.clone());
            }
        }
        std::borrow::Cow::Owned(merged)
    } else {
        std::borrow::Cow::Borrowed(config_json)
    };
    if !root["tie_word_embeddings"].as_bool().unwrap_or(false) {
        return None;
    }
    let vocab = root["vocab_size"].as_u64()? as usize;
    let hidden = root["hidden_size"].as_u64()? as usize;
    const GROUP_SIZE: usize = 128;
    if hidden == 0 || vocab == 0 || !hidden.is_multiple_of(GROUP_SIZE) || !vocab.is_multiple_of(8) {
        return None;
    }
    let groups = hidden / GROUP_SIZE;
    let qw = hidden.checked_mul(vocab / 8)?.checked_mul(4)?;
    let qz = groups.checked_mul(vocab / 8)?.checked_mul(4)?;
    let sc = groups.checked_mul(vocab)?.checked_mul(2)?;
    Some(qw + qz + sc)
}

fn tied_lm_head_extra_bytes_from_file(path: &Path) -> Option<usize> {
    let content = std::fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&content).ok()?;
    tied_lm_head_extra_bytes(&json)
}

pub fn sum_safetensors_bytes(dir: &Path) -> Result<(usize, usize)> {
    let paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false)
        })
        .collect();
    if paths.is_empty() {
        return Ok((0, 0));
    }
    let path_strs: Vec<&str> = paths.iter().filter_map(|p| p.to_str()).collect();
    let mmap = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&path_strs)? };

    let mut total: usize = 0;
    let mut qweight: usize = 0;
    for (name, view) in mmap.tensors() {
        let nbytes = view.data().len();
        total += nbytes;
        if name.ends_with(".qweight") {
            qweight += nbytes;
        }
    }
    Ok((total, qweight))
}

/// Bytes the float tensors of a safetensors checkpoint take once widened to
/// F32, plus its other tensors as stored; `None` for a packed-integer
/// checkpoint (one with `.qweight` tensors), which F32 does not apply to.
///
/// ## Errors
/// Fails when the directory or a file's header cannot be read.
pub fn safetensors_bytes_as_f32(dir: &Path) -> Result<Option<usize>> {
    let paths: Vec<String> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
        })
        .filter_map(|p| p.to_str().map(str::to_owned))
        .collect();
    if paths.is_empty() {
        return Ok(None);
    }
    let mmap = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&paths)? };
    let mut total = 0usize;
    for (name, view) in mmap.tensors() {
        if name.ends_with(".qweight") {
            return Ok(None);
        }
        let widening = match format!("{:?}", view.dtype()).as_str() {
            "BF16" | "F16" => 2,
            "F8_E4M3" | "F8_E5M2" => 4,
            _ => 1,
        };
        total += view.data().len() * widening;
    }
    Ok(Some(total))
}

fn fmt_bytes(bytes: usize) -> String {
    const KB: usize = 1024;
    const MB: usize = KB * 1024;
    const GB: usize = MB * 1024;
    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.0} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Contract: a label with a publisher's suffix shows its base's figure as
    /// a floor, a plain label shows its own, and a label nobody can place
    /// stays a question mark.
    /// Contract: an estimate of a variant inside a folder of several
    /// describes that variant's file, not the first file in the folder.
    #[test]
    fn an_estimate_names_the_variant_it_was_asked_about() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "Qwen3-4B-Q4_K_M.gguf",
            "Qwen3-4B-Q5_K_M.gguf",
            "Qwen3-4B-Q6_K.gguf",
        ] {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }
        let chosen = gguf_file_for(dir.path(), "Qwen/Qwen3-4B-Q5_K_M")
            .unwrap()
            .expect("a matching variant");
        assert_eq!(chosen.file_name().unwrap(), "Qwen3-4B-Q5_K_M.gguf");
        assert!(
            gguf_file_for(dir.path(), "Qwen/Qwen3-4B-Q8_0").is_err(),
            "a variant the folder does not hold is an error, not the first file"
        );
    }

    /// Contract: a precision the publisher appends after the quantization
    /// is part of the label, so `Q4_K_M` and `Q4_K_M-fp16` in one repository
    /// are two variants; a prefix before it is not, a split suffix is not,
    /// and a file that is only a precision keeps that as its label.
    #[test]
    fn a_precision_appended_to_the_label_names_another_variant() {
        for (file, label) in [
            ("gemma-2-9b-it-Q4_K_M-fp16.gguf", "Q4_K_M-FP16"),
            ("gemma-2-9b-it-Q4_K_M.gguf", "Q4_K_M"),
            ("Qwen3.8-27B-UD-Q4_K_M.gguf", "Q4_K_M"),
            ("qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf", "Q4_K_M"),
            ("model-Q4_K_M-f16.gguf", "Q4_K_M-F16"),
            ("model-bf16.gguf", "BF16"),
            ("tinyllama-1.1b-chat-v1.0.Q4_0.gguf", "Q4_0"),
            ("Qwen3-30B-A3B-UD-Q3_K_XL.gguf", "Q3_K_XL"),
        ] {
            assert_eq!(
                extract_quant_from_filename(file).as_deref(),
                Some(label),
                "{file}"
            );
        }
    }

    #[test]
    fn a_suffixed_label_shows_the_floor_of_its_base() {
        assert_eq!(quant_accuracy_str("Q4_K_M"), "~98.5%");
        assert_eq!(quant_accuracy_str("Q4_K_XL"), ">=~98.5%");
        assert_eq!(quant_accuracy_str("Q6_K_M"), ">=~99.5%");
        assert_eq!(quant_accuracy_str("q2_k_l"), ">=~95%");
        assert_eq!(quant_accuracy_str("TQ1_0"), "?");
    }
}
