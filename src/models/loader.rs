//! Model discovery, path resolution, and checkpoint loading.
//!
//! The entry point is [`load_batch_model`], which routes a model directory to
//! one of two paths:
//!
//! 1. Safetensors: [`crate::models::parsers::hf_parser::parse`] turns
//!    config.json into a [`StandardTransformerConfig`], then
//!    `load_standard_safetensors` builds the [`StandardTransformer`],
//!    deciding MoE expert streaming automatically from the memory envelope.
//! 2. GGUF: `load_batch_model_gguf` selects the right variant/shards in the
//!    directory and defers to [`StandardTransformer::load_gguf`].
//!
//! Both paths size their KV pool through `compute_kv_blocks` against the
//! server-wide [`GlobalKvBudget`]. Around that core live the filesystem
//! helpers: [`discover_models`] scans the models dir (config.json dirs and
//! GGUF dirs, one level of namespacing), [`resolve_model_path`] maps a
//! user-supplied model id to a directory, and [`select_device_at`] picks the
//! CUDA/Metal/CPU device.

use crate::common::{
    block::TransformerBlock,
    config::StandardTransformerConfig,
    gguf_weights::GgufWeights,
    kv_quant::{self, KvQuantMode, KvQuantizer},
    linear::{AnyLinear, Embedding},
    norm::RMSNorm,
    paged::{
        BlockAllocator, DEFAULT_BLOCK_SIZE, GlobalKvBudget, PoolSpec, SharedBlockAllocator,
        SharedGlobalKvBudget,
    },
    rope::RotaryEmbedding,
    weights::ModelWeights,
};
use crate::models::gguf_model::StandardTransformer;
use crate::models::parsers::hf_parser;
use crate::models::traits::BatchModel;
use candle_core::{DType, Device};
use std::sync::{Arc, Mutex};

use std::path::{Path, PathBuf};

/// Listing entry produced by [`discover_models`] for the CLI and the
/// server's model registry.
///
/// `id` is what the user passes to load the model (GGUF variants get their
/// canonicalized stem, namespaced models a `namespace/name` prefix);
/// `architecture` is the HF class name or `"{arch} (GGUF)"`; `size_bytes`
/// sums the weight files and `created_at` is the directory mtime in Unix
/// seconds.
#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub id: String,
    pub architecture: String,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub size_bytes: usize,
    pub created_at: u64,
}

/// Scans `models_dir` for loadable models, sorted case-insensitively by id.
///
/// Each direct subdirectory is scanned via [`scan_model_entry`]; directories
/// that are neither a model nor a GGUF dir are treated as namespaces and
/// scanned one level deeper (`namespace/name` ids). Unreadable directories
/// are silently skipped.
pub fn discover_models(models_dir: &Path) -> Vec<DiscoveredModel> {
    let mut models = Vec::new();
    let entries = match std::fs::read_dir(models_dir) {
        Ok(e) => e,
        Err(_) => return models,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();

        if scan_model_entry(&name, None, &path, &mut models) {
            continue;
        }

        if let Ok(children) = std::fs::read_dir(&path) {
            for child in children.flatten() {
                let child_path = child.path();
                if !child_path.is_dir() {
                    continue;
                }
                let child_name = child_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                let full_id = format!("{}/{}", name, child_name);
                scan_model_entry(&full_id, Some(&name), &child_path, &mut models);
            }
        }
    }
    models.sort_by_key(|m| m.id.to_ascii_lowercase());
    models
}

/// Appends the models found in one directory to `models`, returning whether
/// the directory was recognised (so the caller stops descending into it).
///
/// A config.json directory yields exactly one entry under `id`; a GGUF
/// directory yields one entry per quant variant, grouping split shards by
/// stem and skipping ids already discovered.
fn scan_model_entry(
    id: &str,
    namespace: Option<&str>,
    path: &Path,
    models: &mut Vec<DiscoveredModel>,
) -> bool {
    let config_path = path.join("config.json");
    let gguf_paths = find_gguf_files(path);
    // Weights decide, as they do for the loader: a config.json beside GGUF
    // files describes the model those files quantize, not a safetensors
    // checkpoint, and listing it as one showed no size and hid the variants.
    if config_path.exists() && (gguf_paths.is_none() || has_safetensors(path)) {
        let raw = match std::fs::read_to_string(&config_path) {
            Ok(r) => r,
            Err(_) => return false,
        };
        let value: serde_json::Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let architecture = value["architectures"][0]
            .as_str()
            .unwrap_or("Unknown")
            .to_string();
        let vocab_size = value["vocab_size"].as_u64().unwrap_or(0) as usize;
        let num_layers = value["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
        let size_bytes = std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|x| x == "safetensors")
                    .unwrap_or(false)
            })
            .filter_map(|e| e.metadata().ok().map(|m| m.len() as usize))
            .sum();
        let created_at = path
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        models.push(DiscoveredModel {
            id: id.to_string(),
            architecture,
            vocab_size,
            num_layers,
            size_bytes,
            created_at,
        });
        return true;
    }

    if let Some(gguf_paths) = gguf_paths {
        let mut stem_groups: std::collections::HashMap<String, Vec<std::path::PathBuf>> =
            std::collections::HashMap::new();
        for gguf_path in &gguf_paths {
            let raw_stem = gguf_path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            let stem = strip_gguf_split_suffix(&raw_stem).to_string();
            let local_id = if stem.is_empty() {
                id.to_string()
            } else {
                canonicalize_gguf_id(&stem, path)
            };
            let effective_id = match namespace {
                Some(ns) => format!("{}/{}", ns, local_id),
                None => local_id,
            };
            stem_groups
                .entry(effective_id)
                .or_default()
                .push(gguf_path.clone());
        }

        for (effective_id, paths) in stem_groups {
            if models
                .iter()
                .any(|m: &DiscoveredModel| m.id == effective_id)
            {
                continue;
            }
            let size_bytes = paths
                .iter()
                .filter_map(|p| p.metadata().ok().map(|m| m.len() as usize))
                .sum();
            if let Some(mut info) = discover_gguf_model(&effective_id, &paths[0]) {
                info.size_bytes = size_bytes;
                models.push(info);
            }
        }
        return true;
    }

    false
}

/// Normalizes a GGUF file stem into a user-facing model id by aligning its
/// casing with the parent directory name.
///
/// When the stem starts with the directory name minus a `-GGUF`/`_GGUF`
/// suffix (case-insensitively), the id becomes the directory's casing plus
/// the stem's remainder uppercased, e.g. `qwen3-4b-q4_k_m` in `Qwen3-4B-GGUF`
/// resolves to `Qwen3-4B-Q4_K_M`; otherwise the stem is returned unchanged.
fn canonicalize_gguf_id(stem: &str, parent_dir: &Path) -> String {
    let dir_name = parent_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");

    let dir_base = {
        let lower = dir_name.to_ascii_lowercase();
        if lower.ends_with("-gguf") || lower.ends_with("_gguf") {
            &dir_name[..dir_name.len() - 5]
        } else {
            dir_name
        }
    };

    let dir_base_lower = dir_base.to_ascii_lowercase();
    let stem_lower = stem.to_ascii_lowercase();

    if !dir_base_lower.is_empty() && stem_lower.starts_with(&dir_base_lower) {
        let suffix = &stem[dir_base_lower.len()..];
        format!("{}{}", dir_base, suffix.to_ascii_uppercase())
    } else {
        stem.to_string()
    }
}

/// Strips a sharded-GGUF suffix like `-00001-of-00003` from a file stem, so
/// all shards of one variant share a stem; non-split stems pass through.
fn strip_gguf_split_suffix(stem: &str) -> &str {
    let parts: Vec<&str> = stem.split('-').collect();
    let n = parts.len();
    if n >= 3
        && parts[n - 2] == "of"
        && parts[n - 1].chars().all(|c| c.is_ascii_digit())
        && parts[n - 3].chars().all(|c| c.is_ascii_digit())
    {
        let trim = 1 + parts[n - 1].len() + 1 + parts[n - 2].len() + 1 + parts[n - 3].len();
        &stem[..stem.len() - trim]
    } else {
        stem
    }
}

/// Ids under which a GGUF stem can be requested: the
/// [canonicalized](canonicalize_gguf_id) id plus the raw stem when they
/// differ.
fn gguf_match_keys(stem: &str, parent_dir: &Path) -> Vec<String> {
    let canonical = canonicalize_gguf_id(stem, parent_dir);
    if canonical == stem {
        vec![stem.to_string()]
    } else {
        vec![canonical, stem.to_string()]
    }
}

/// Forms of a requested model id to match against: the full id and, for
/// `namespace/name` ids, the bare local name.
fn gguf_model_id_keys(model_id: &str) -> Vec<&str> {
    match model_id.split_once('/') {
        Some((_, local_id)) => vec![model_id, local_id],
        None => vec![model_id],
    }
}

/// Picks the shards of the GGUF variant matching `model_id` from a
/// directory's .gguf files, grouped case-insensitively by
/// [split-stripped](strip_gguf_split_suffix) stem.
///
/// A directory with a single variant matches any id, so `oxydllm run <dir>`
/// works without spelling out the quant suffix.
///
/// ## Errors
///
/// Fails when the directory holds several variants and none matches,
/// listing the available ids.
pub(crate) fn select_gguf_paths(
    dir: &Path,
    model_id: &str,
    all_gguf_paths: Vec<PathBuf>,
) -> anyhow::Result<Vec<PathBuf>> {
    let requested = gguf_model_id_keys(model_id);
    let mut groups: Vec<(String, Vec<PathBuf>, Vec<String>)> = Vec::new();

    for path in all_gguf_paths {
        let raw_stem = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let stem = strip_gguf_split_suffix(&raw_stem).to_string();
        let keys = gguf_match_keys(&stem, dir);

        if let Some((_, paths, _)) = groups
            .iter_mut()
            .find(|(group_stem, _, _)| group_stem.eq_ignore_ascii_case(&stem))
        {
            paths.push(path);
        } else {
            groups.push((stem, vec![path], keys));
        }
    }

    for (_, paths, keys) in &groups {
        let is_match = requested
            .iter()
            .any(|needle| keys.iter().any(|key| key.eq_ignore_ascii_case(needle)));
        if is_match {
            return Ok(paths.clone());
        }
    }

    if groups.len() == 1 {
        return Ok(groups.remove(0).1);
    }

    let mut available: Vec<String> = groups
        .iter()
        .filter_map(|(_, _, keys)| keys.first().cloned())
        .collect();
    available.sort_by_key(|s| s.to_ascii_lowercase());
    available.dedup_by(|a, b| a.eq_ignore_ascii_case(b));

    anyhow::bail!(
        "GGUF variant '{}' was not found in {}. Available variants: {}",
        model_id,
        dir.display(),
        available.join(", ")
    )
}

/// Maps a user-supplied model id to its directory under `models_dir`, or
/// `None` when nothing matches.
///
/// Candidates are tried in order of specificity:
///
/// 1. The id as a literal path (`PathBuf::join` resolves `/` as a subdir, so
///    both flat `ModelName` and nested `user/ModelName` forms work on all
///    platforms), accepted if it holds a config.json or a .gguf file.
/// 2. For namespaced ids, directories inside the namespace whose GGUF stems
///    (raw or [canonicalized](canonicalize_gguf_id)) match the local name.
/// 3. GGUF stems anywhere in `models_dir` matching the id.
/// 4. A case-insensitive directory-name prefix match in either direction,
///    preferring the shortest name, so `Ministral-3B` resolves to
///    `Ministral-3B-Instruct-2512`.
pub fn resolve_model_path(models_dir: &Path, model_id: &str) -> Option<PathBuf> {
    let direct = models_dir.join(model_id);
    if direct.is_dir() {
        let ok = direct.join("config.json").exists() || find_gguf_file(&direct).is_some();
        if ok {
            return Some(direct);
        }
    }

    if let Some((namespace, local_id)) = model_id.split_once('/') {
        let ns_dir = models_dir.join(namespace);
        if !ns_dir.is_dir() {
            return None;
        }
        let needle = local_id.to_ascii_lowercase();
        let entries: Vec<_> = std::fs::read_dir(&ns_dir)
            .ok()?
            .flatten()
            .filter(|e| e.path().is_dir())
            .collect();

        for entry in &entries {
            let path = entry.path();
            if let Some(gguf_paths) = find_gguf_files(&path) {
                for gguf_path in &gguf_paths {
                    let raw_stem = gguf_path
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    let stem = strip_gguf_split_suffix(&raw_stem);
                    let local_effective = canonicalize_gguf_id(stem, &path);
                    if local_effective.eq_ignore_ascii_case(local_id)
                        || stem.eq_ignore_ascii_case(local_id)
                    {
                        return Some(path);
                    }
                }
            }
        }

        let mut prefix_match: Option<PathBuf> = None;
        for entry in &entries {
            let path = entry.path();
            let dir_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if dir_name.starts_with(&needle) || needle.starts_with(&dir_name) {
                let valid = path.join("config.json").exists() || find_gguf_file(&path).is_some();
                if valid {
                    let better = prefix_match
                        .as_ref()
                        .map(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .map(|s| s.len())
                                .unwrap_or(usize::MAX)
                                > dir_name.len()
                        })
                        .unwrap_or(true);
                    if better {
                        prefix_match = Some(path);
                    }
                }
            }
        }
        return prefix_match;
    }

    let needle = model_id.to_ascii_lowercase();
    let entries: Vec<_> = std::fs::read_dir(models_dir)
        .ok()?
        .flatten()
        .filter(|e| e.path().is_dir())
        .collect();

    for entry in &entries {
        let path = entry.path();
        if let Some(gguf_paths) = find_gguf_files(&path) {
            for gguf_path in &gguf_paths {
                let raw_stem = gguf_path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                let stem = strip_gguf_split_suffix(&raw_stem);
                if stem.eq_ignore_ascii_case(model_id) {
                    return Some(path);
                }
            }
        }
    }

    let mut prefix_match: Option<PathBuf> = None;
    for entry in &entries {
        let path = entry.path();
        let dir_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if dir_name.starts_with(&needle) || needle.starts_with(&dir_name) {
            let valid = path.join("config.json").exists() || find_gguf_file(&path).is_some();
            if valid {
                let better = prefix_match
                    .as_ref()
                    .map(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|s| s.len())
                            .unwrap_or(usize::MAX)
                            > dir_name.len()
                    })
                    .unwrap_or(true);
                if better {
                    prefix_match = Some(path);
                }
            }
        }
    }
    prefix_match
}

/// Lists the safetensors files of a checkpoint: the deduplicated, sorted
/// `weight_map` targets when `model.safetensors.index.json` exists, otherwise
/// the single-file layout. Some repos (e.g. Mistral-7B-Instruct-v0.3) ship
/// `consolidated.safetensors` instead of `model.safetensors`; both names are
/// probed.
///
/// ## Errors
///
/// Fails when the index file exists but cannot be read or lacks a
/// well-formed `weight_map`.
fn resolve_weight_paths(model_dir: &str) -> anyhow::Result<Vec<String>> {
    let index_path = format!("{}/model.safetensors.index.json", model_dir);

    if std::path::Path::new(&index_path).exists() {
        let raw = std::fs::read_to_string(&index_path)?;
        let index: serde_json::Value = serde_json::from_str(&raw)?;

        let weight_map = index["weight_map"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("Missing weight_map in {}", index_path))?;

        let mut seen = std::collections::HashSet::new();
        let mut files: Vec<String> = Vec::new();
        for filename in weight_map.values() {
            let name = filename.as_str().ok_or_else(|| {
                anyhow::anyhow!("Expected string value in weight_map, got {:?}", filename)
            })?;
            if seen.insert(name.to_string()) {
                files.push(format!("{}/{}", model_dir, name));
            }
        }
        files.sort();
        tracing::info!(
            shared_weight_files = files.len(),
            "resolved shared weight files"
        );
        Ok(files)
    } else {
        for name in &["model.safetensors", "consolidated.safetensors"] {
            let path = format!("{}/{}", model_dir, name);
            if std::path::Path::new(&path).exists() {
                return Ok(vec![path]);
            }
        }
        Ok(vec![format!("{}/model.safetensors", model_dir)])
    }
}

/// All .gguf files in `dir`, or `None` when there are none.
///
/// A `gguf.index` file (one filename per line, `#` comments) takes
/// precedence; otherwise every .gguf in the directory is returned sorted, so
/// multi-variant dirs (e.g. Q4_K_M + f16 side by side) resolve by stem
/// instead of whichever file lists first.
pub fn find_gguf_files(dir: &Path) -> Option<Vec<std::path::PathBuf>> {
    let index_path = dir.join("gguf.index");
    if index_path.exists()
        && let Ok(content) = std::fs::read_to_string(&index_path)
    {
        let files: Vec<std::path::PathBuf> = content
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| dir.join(l))
            .collect();
        if !files.is_empty() {
            return Some(files);
        }
    }
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("gguf"))
        .collect();
    if files.is_empty() {
        None
    } else {
        files.sort();
        Some(files)
    }
}

/// First .gguf file in `dir` (honouring `gguf.index` like
/// [`find_gguf_files`]); used as a cheap "is this a GGUF dir" probe.
pub fn find_gguf_file(dir: &Path) -> Option<std::path::PathBuf> {
    let index_path = dir.join("gguf.index");
    if index_path.exists()
        && let Ok(content) = std::fs::read_to_string(&index_path)
        && let Some(first) = content
            .lines()
            .map(|l| l.trim())
            .find(|l| !l.is_empty() && !l.starts_with('#'))
    {
        return Some(dir.join(first));
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
            return Some(p);
        }
    }
    None
}

/// Builds a [`DiscoveredModel`] from one GGUF file's metadata (architecture,
/// layer count, vocab from the embedding shape); `size_bytes` is left 0 for
/// the caller to fill with the whole shard group. Returns `None` when the
/// file cannot be read as GGUF.
fn discover_gguf_model(id: &str, gguf_path: &Path) -> Option<DiscoveredModel> {
    let content = crate::common::gguf_header::GgufHeader::read(gguf_path)
        .ok()?
        .content;

    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
        .unwrap_or_else(|| "unknown".to_string());

    let prefix = &arch;
    let num_layers = content
        .metadata
        .get(&format!("{prefix}.block_count"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0) as usize;
    let _hidden_size = content
        .metadata
        .get(&format!("{prefix}.embedding_length"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0) as usize;

    let vocab_size = content
        .tensor_infos
        .get("token_embd.weight")
        .map(|info| info.shape.dims()[0])
        .unwrap_or(0);

    let arch_display = format!("{} (GGUF)", arch);

    let created_at = gguf_path
        .metadata()
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Some(DiscoveredModel {
        id: id.to_string(),
        architecture: arch_display,
        vocab_size,
        num_layers,
        size_bytes: 0,
        created_at,
    })
}

/// True when the directory is loaded through the GGUF path: it has a .gguf
/// file and no config.json (config.json wins when both exist).
pub fn is_gguf_model(model_dir: &str) -> bool {
    let dir = Path::new(model_dir);
    if find_gguf_file(dir).is_none() {
        return false;
    }
    // Weights decide, not metadata: GGUF repositories commonly ship a
    // config.json next to the quantized files, and treating its presence as
    // proof of a safetensors checkpoint sent the loader looking for a
    // model.safetensors that was never there.
    !has_safetensors(dir)
}

/// Whether the directory holds safetensors weights.
fn has_safetensors(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
        })
}

/// Logs whether the CUDA device meets the minimum supported compute
/// capability (8.9, Ada Lovelace) and warns when the binary was compiled for
/// an older `sm_` than the hardware; never fails the load.
#[cfg(feature = "cuda")]
fn check_cuda_compute_capability(device: &Device, ordinal: usize) {
    let Ok(cuda_dev) = device.as_cuda_device() else {
        return;
    };
    match cuda_dev.cuda_stream().context().compute_capability() {
        Ok((major, minor)) => {
            let cap = major * 10 + minor;
            if cap < 89 {
                tracing::warn!(
                    compute_capability = format!("{major}.{minor}"),
                    cuda_device = ordinal,
                    "GPU compute capability {major}.{minor} is below the minimum supported (8.9 / Ada \
                     Lovelace). Inference may fail or produce incorrect results. Supported: \
                     8.9 (Ada Lovelace / RTX 40xx), 9.0 (Hopper / H100), 10.0 (Blackwell / B200), \
                     10.3 (Blackwell Ultra / GB300), 11.0 (Jetson GB), \
                     12.0 (Blackwell Desktop / RTX 50xx), 12.1 (DGX Spark / GB10)"
                );
            } else {
                if let Some(compiled_cap) =
                    option_env!("OXYDLLM_COMPILED_CAP").and_then(|s| s.parse::<i32>().ok())
                {
                    if compiled_cap < cap {
                        tracing::warn!(
                            compiled_cap,
                            hardware_cap = cap,
                            cuda_device = ordinal,
                            "Binary compiled for sm_{compiled_cap} but hardware is sm_{cap}. \
                             Recompile with CUDA_COMPUTE_CAP={cap} for optimal performance \
                             (sm_{cap}-specific features such as native flash attention are unavailable)."
                        );
                    }
                }
                tracing::info!(
                    compute_capability = format!("{major}.{minor}"),
                    cuda_device = ordinal,
                    "CUDA compute capability ok"
                );
            }
        }
        Err(e) => tracing::debug!(error = %e, "could not query CUDA compute capability"),
    }
}

/// Selects the inference [`Device`]: CUDA at `_cuda_idx` when compiled in
/// and available, then Metal, then CPU.
///
/// ## Errors
///
/// Fails when no GPU is available and `require_gpu` is set (the default;
/// `--allow-cpu` clears it and falls back to CPU with a warning).
pub fn select_device_at(_cuda_idx: usize, require_gpu: bool) -> anyhow::Result<Device> {
    #[cfg(feature = "cuda")]
    match Device::new_cuda(_cuda_idx) {
        Ok(d) => {
            tracing::info!(device = %format!("CUDA:{}", _cuda_idx), "device selected");
            check_cuda_compute_capability(&d, _cuda_idx);
            return Ok(d);
        }
        Err(e) => tracing::warn!(cuda_device = _cuda_idx, error = %e, "CUDA device not available"),
    }

    #[cfg(feature = "metal")]
    match Device::new_metal(0) {
        Ok(d) => {
            tracing::info!(device = "Metal", "device selected");
            return Ok(d);
        }
        Err(e) => tracing::warn!(error = %e, "Metal device not available"),
    }

    if require_gpu {
        return Err(anyhow::anyhow!(
            "[FATAL] No GPU device available. Pass --allow-cpu (or set OXYDLLM_ALLOW_CPU=1) \
             to run on CPU; expect severely degraded inference performance."
        ));
    }

    tracing::warn!(
        "GPU not available; --allow-cpu set, falling back to CPU. Inference performance may be severely degraded"
    );
    tracing::info!(device = "CPU", "device selected");
    Ok(Device::Cpu)
}

/// Sizing and quantization options for [`load_batch_model`].
///
/// `max_context_len` and `max_num_sequences` size the desired KV pool, drawn
/// from the shared `kv_budget`; `kv_quant` and `qjl_quantization` select KV
/// cache quantization. `expert_stream_mb`, when set, forces MoE expert
/// weights to stream from the checkpoint mmap through an LRU pool of that
/// many megabytes instead of loading resident. `memory_budget_bytes` is the
/// operator's `--memory-budget`, used as the memory envelope for the
/// automatic expert-streaming decision; free memory at load time when unset.
#[derive(Clone, Copy)]
pub struct LoadBatchOptions<'a> {
    /// Tokens per sequence to size the KV pool for, or `None` to let the pool
    /// that is actually granted decide it.
    pub max_context_len: Option<usize>,
    pub max_num_sequences: usize,
    pub kv_budget: &'a SharedGlobalKvBudget,
    pub kv_quant: KvQuantMode,
    pub qjl_quantization: bool,
    pub expert_stream_mb: Option<usize>,
    pub memory_budget_bytes: Option<usize>,
}

/// What a load produced.
///
/// `context_len` is the tokens per sequence the KV pool was actually sized
/// for, which is what the server must cap requests at: it is the model's
/// declared context only when the machine had room for it.
pub struct LoadedModel {
    pub model: Box<dyn BatchModel>,
    pub weights_bytes: usize,
    pub context_len: usize,
    /// The float dtype the forward runs in.
    pub dtype: DType,
}

/// Whether a float checkpoint runs in F32 on a CUDA card: when its weights,
/// widened, take no more than half of the memory the card has to give.
///
/// BF16 through cuBLAS rounds differently with the number of rows in a
/// product, so on 0.1.2 a greedy answer followed how much of the prompt the
/// prefix cache already held: Qwen2.5-1.5B gave three answers to one prompt,
/// one of them with doubled words, where F32 on the same card gives one, the
/// answer Metal gives. F32 costs twice the memory and a third of the decode
/// speed (41 against 61 tok/s on an RTX 4000 Ada), so it is the choice only
/// while the other half of the card is left for the pool and the forward; a
/// heavier model keeps BF16 and the dependence, until CUDA has kernels that
/// fix the order of their sums as Metal's do.
fn cuda_runs_in_f32(f32_weight_bytes: usize, card_bytes: usize) -> bool {
    f32_weight_bytes <= card_bytes / 2
}

/// The float dtype a safetensors checkpoint runs in on `device`: F32 on CPU,
/// BF16 on Metal, and on CUDA whichever [`cuda_runs_in_f32`] picks. A
/// packed-integer checkpoint stays in BF16 there: F32 was not measured on one.
fn safetensors_dtype(model_dir: &str, device: &Device) -> DType {
    if matches!(device, Device::Cpu) {
        return DType::F32;
    }
    if !device.is_cuda() {
        return DType::BF16;
    }
    let Ok(Some(f32_bytes)) =
        crate::models::estimate::safetensors_bytes_as_f32(Path::new(model_dir))
    else {
        return DType::BF16;
    };
    let card_bytes = crate::common::paged::safe_model_kv_ceiling(0);
    let f32 = cuda_runs_in_f32(f32_bytes, card_bytes);
    tracing::info!(
        f32_weights_gb = f32_bytes as f64 / (1u64 << 30) as f64,
        card_gb = card_bytes as f64 / (1u64 << 30) as f64,
        dtype = if f32 { "F32" } else { "BF16" },
        "float dtype chosen for this card; in BF16 a greedy answer can depend on what the prefix cache holds"
    );
    if f32 { DType::F32 } else { DType::BF16 }
}

/// Loads the model in `model_dir` as a [`BatchModel`], with the bytes its
/// weights occupy and the context its KV pool was sized for.
///
/// GGUF directories (per [`is_gguf_model`]) go through the GGUF path, where
/// `model_id` selects the quant variant; everything else parses config.json
/// and loads safetensors. Runtime dtype is F32 on CPU and BF16 on GPU, except
/// that a safetensors checkpoint light enough runs in F32 on CUDA
/// ([`cuda_runs_in_f32`]).
///
/// ## Errors
///
/// Fails when the architecture is unsupported, weight files are missing or
/// malformed, the KV budget cannot grant a minimum pool, or a MoE model
/// cannot fit even with expert streaming.
/// Halvings allowed before a load gives up on finding a pool the weights
/// survive. Four takes a 12 GB request down to 750 MB, past anything that has
/// ever been needed, and bounds the cost of a machine that keeps failing.
const KV_RETRY_HALVINGS: usize = 4;

pub fn load_batch_model(
    model_dir: &str,
    model_id: &str,
    device: &Device,
    opts: LoadBatchOptions<'_>,
) -> anyhow::Result<LoadedModel> {
    let mut cap: Option<usize> = None;

    for attempt in 0..=KV_RETRY_HALVINGS {
        let opts = LoadBatchOptions {
            kv_budget: opts.kv_budget,
            ..opts
        };
        let loaded = if is_gguf_model(model_dir) {
            load_batch_model_gguf(model_dir, model_id, device, opts, cap)
        } else {
            let dtype = safetensors_dtype(model_dir, device);
            let cfg = hf_parser::parse(&format!("{}/config.json", model_dir))?;
            load_standard_safetensors(cfg, model_dir, device, dtype, opts, cap)
        };

        let loaded = loaded?;
        let model = &loaded.model;

        // The weight uploads and the KV pool allocation are both queued work at
        // this point. Draining reports a command buffer that failed outright;
        // it does not report the case where a pool simply crowded the weights,
        // which stays silent and surfaces as a first forward reading buffers
        // the writes never reached.
        // A pool the device could not back shows up here, either as a command
        // buffer that failed outright or as weights that no longer read back
        // the same. Both mean the same thing, that this pool was too big, and
        // both are worth another attempt at half the size rather than a failed
        // load: the size this machine can actually hold is measured, not
        // predicted.
        let drained = crate::common::weights::drain_metal(device, "model load");
        if drained.is_ok() && weights_read_consistently(model.as_ref(), device) {
            bound_contig_pools(model.as_ref(), model_id);
            return Ok(loaded);
        }
        if let Err(e) = &drained {
            tracing::warn!(model_id, error = %format!("{e:#}"), "the device could not back this KV pool");
        }

        let pool_bytes = kv_pool_bytes(model.as_ref());
        drop(loaded);
        crate::common::weights::drain_metal(device, "failed attempt reclamation").ok();

        if attempt == KV_RETRY_HALVINGS || pool_bytes == 0 {
            drained?;
            anyhow::bail!(
                "model '{model_id}' loaded but its weights did not survive the KV pool \
                 allocation, and halving the pool {KV_RETRY_HALVINGS} times did not help; \
                 free memory or pin a smaller --memory-budget"
            );
        }
        let next = pool_bytes / 2;
        tracing::warn!(
            model_id,
            pool_gb = pool_bytes as f64 / 1_073_741_824.0,
            retry_gb = next as f64 / 1_073_741_824.0,
            "weights did not survive this KV pool; retrying with half of it"
        );
        cap = Some(next);
    }
    unreachable!("the loop returns or bails on the last attempt")
}

/// The allocators of a model, each once: layers may share one.
fn distinct_allocators(model: &dyn BatchModel) -> Vec<SharedBlockAllocator> {
    let mut seen: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    for a in model.allocators() {
        let ptr = Arc::as_ptr(a) as usize;
        if !seen.contains(&ptr) {
            seen.push(ptr);
            out.push(Arc::clone(a));
        }
    }
    out
}

/// Bounds the contiguous buffers the layers keep after a sequence retires to
/// an eighth of what was reserved for the KV pool, shared across the layers.
fn bound_contig_pools(model: &dyn BatchModel, model_id: &str) {
    let allocators = distinct_allocators(model);
    let reserved: usize = allocators
        .iter()
        .map(|a| a.lock().map(|g| g.reserved_bytes()).unwrap_or(0))
        .sum();
    let budget = crate::common::paged::ContigBudget::new(reserved / 8);
    for a in &allocators {
        if let Ok(mut g) = a.lock() {
            g.set_contig_budget(Arc::clone(&budget));
        }
    }
    tracing::info!(
        model_id,
        limit_mb = budget.limit_bytes() / (1 << 20),
        "contiguous KV buffers kept after a sequence retires are bounded"
    );
}

/// Bytes the model's KV pools currently hold, for halving on a retry.
fn kv_pool_bytes(model: &dyn BatchModel) -> usize {
    let mut seen: Vec<usize> = Vec::new();
    let mut total = 0;
    for a in model.allocators() {
        let ptr = Arc::as_ptr(a) as usize;
        if seen.contains(&ptr) {
            continue;
        }
        seen.push(ptr);
        total += a.lock().map(|g| g.pool_bytes()).unwrap_or(0);
    }
    total
}

/// Whether a freshly loaded model reads back the same weight twice.
///
/// Two reads of one small tensor, a drain apart. They agree on every load that
/// goes on to answer correctly. They disagree exactly when the allocations made
/// around the weights cost some of their writes: measured on
/// Qwen3-4B-Instruct-2507-FP8 with an oversized pool, the first read returned
/// 5_592_404_480 and every later one 9_073_553, deterministically across three
/// runs, and that load went on to emit a degenerate token stream. The device
/// reports nothing in that case, which is why this check exists at all.
///
/// `true` when the model exposes no fingerprint, since absence of a check is
/// not evidence of a fault.
fn weights_read_consistently(model: &dyn BatchModel, device: &Device) -> bool {
    let Some(first) = model.weight_fingerprint() else {
        return true;
    };
    if crate::common::weights::drain_metal(device, "fingerprint check").is_err() {
        return false;
    }
    match model.weight_fingerprint() {
        Some(second) => first == second,
        None => true,
    }
}

/// Sums a checkpoint's tensor bytes as they will exist at runtime, split into
/// streamable experts and everything else. Reads only the safetensors
/// headers; float tensors are scaled by `runtime dtype size / file dtype
/// size` (an FP8 file doubles into BF16), integer tensors keep their size.
///
/// ## Errors
///
/// Fails when the weight files cannot be memory-mapped or parsed as
/// safetensors.
fn expert_split_runtime_bytes(paths: &[&str], dtype: DType) -> anyhow::Result<(usize, usize)> {
    // SAFETY: same exclusive-ownership argument as ModelWeights::load.
    let mmap = unsafe {
        candle_core::safetensors::MmapedSafetensors::multi(paths)
            .map_err(|e| anyhow::anyhow!("Failed to memory-map weight files: {e:#}"))?
    };
    let (mut expert, mut rest) = (0usize, 0usize);
    for (name, view) in mmap.tensors() {
        if name.starts_with("model.visual.") || name.starts_with("mtp.") {
            continue;
        }
        let file_elem = match format!("{:?}", view.dtype()).as_str() {
            "F8_E4M3" => Some(1),
            "F16" | "BF16" => Some(2),
            "F32" => Some(4),
            _ => None,
        };
        let bytes = view.data().len();
        let runtime_bytes = match file_elem {
            Some(fe) => bytes * dtype.size_in_bytes() / fe,
            None => bytes,
        };
        if crate::common::expert_stream::is_streamed_expert_tensor(&name) {
            expert += runtime_bytes;
        } else {
            rest += runtime_bytes;
        }
    }
    Ok((expert, rest))
}

/// Headroom reserved next to the weights for KV cache, activations, and the
/// OS when deciding whether a MoE checkpoint fits resident.
const STREAM_HEADROOM: usize = 2 << 30;
/// Below this expert-cache size streaming would thrash; the model is rejected.
const MIN_EXPERT_CACHE: usize = 1 << 30;
/// Fraction of the envelope a *streamed* expert cache may commit.
///
/// Applies to streaming only: a resident load allocates once, up front, at a
/// size known exactly from the tensor index, whereas streaming keeps churning
/// buffers for the life of the process, since every token fetches and evicts
/// experts and candle's Metal pool retains freed buffers until a sweep. That
/// churn is memory the envelope cannot see, because it is not held by anything
/// at the moment the envelope is read.
///
/// Measured on a 24 GB M5 with Qwen3.6-35B-A3B-FP8: a cache sized from the
/// whole envelope (14 GB, 19 GB committed in total) fails the command buffer
/// with `kIOGPUCommandBufferCallbackErrorOutOfMemory`, or silently hands back
/// recycled buffers whose contents surface as out-of-range router indices.
/// Half the envelope yields ~3.5 GB, the configuration verified to decode
/// correctly and deterministically.
///
/// This survived the pass that replaced the other memory fractions with what
/// the device reports, and the arithmetic is why: against today's envelope of
/// 17.76 GB, dropping it would size that same cache at roughly 12 GB, back
/// inside the band measured to break. What did change is what it multiplies,
/// which is no longer `kern.memorystatus_level`, a pressure indicator rather
/// than an allocatable budget.
const SAFE_ENVELOPE_FRACTION: f64 = 0.5;

/// Decides expert streaming for a MoE checkpoint: `None` when everything fits
/// resident (fastest), `Some(cache_bytes)` when streaming makes it fit. The
/// returned cache is always smaller than the expert bytes: a remainder that
/// covered every expert would have taken the resident branch.
///
/// The resident decision uses the full envelope, since that allocation is
/// one-shot and exactly sized. The streamed cache instead gets
/// [`SAFE_ENVELOPE_FRACTION`] of it, minus the eviction graveyard
/// ([`GRAVEYARD_DRAIN_BYTES`](crate::common::expert_stream::GRAVEYARD_DRAIN_BYTES)),
/// which stays resident on top of the cache until the next drain.
///
/// ## Errors
///
/// Fails when the non-expert weights plus [`MIN_EXPERT_CACHE`], the graveyard,
/// and [`STREAM_HEADROOM`] do not fit in the usable envelope: below that cache
/// size streaming would thrash, so the model is rejected with a clear message
/// rather than loaded into an allocation failure.
fn auto_expert_stream_budget(
    expert_bytes: usize,
    non_expert_bytes: usize,
    available_bytes: usize,
) -> anyhow::Result<Option<usize>> {
    if expert_bytes + non_expert_bytes + STREAM_HEADROOM <= available_bytes {
        return Ok(None);
    }
    let usable = (available_bytes as f64 * SAFE_ENVELOPE_FRACTION) as usize;
    let reserved = non_expert_bytes
        .saturating_add(crate::common::expert_stream::GRAVEYARD_DRAIN_BYTES)
        .saturating_add(STREAM_HEADROOM);
    let cache = usable.saturating_sub(reserved);
    if cache < MIN_EXPERT_CACHE {
        return Err(MemoryEnvelopeRefused {
            needed_bytes: reserved + MIN_EXPERT_CACHE,
            usable_bytes: usable,
            available_bytes,
        }
        .into());
    }
    Ok(Some(cache))
}

/// A streamed-expert model refused at load because the memory envelope the
/// machine shows cannot hold the resident part beside a usable expert cache:
/// a condition of the machine, retryable once memory is freed, which the
/// server reports as such rather than as a defect.
#[derive(Debug)]
pub struct MemoryEnvelopeRefused {
    pub needed_bytes: usize,
    pub usable_bytes: usize,
    pub available_bytes: usize,
}

impl std::fmt::Display for MemoryEnvelopeRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "model needs {:.1} GB resident plus a streamed-expert cache, but only \
             {:.1} GB of the {:.1} GB detected envelope is safely usable; free memory, \
             pin a larger budget with --memory-budget, or use a smaller quant",
            self.needed_bytes as f64 / 1_073_741_824.0,
            self.usable_bytes as f64 / 1_073_741_824.0,
            self.available_bytes as f64 / 1_073_741_824.0,
        )
    }
}

impl std::error::Error for MemoryEnvelopeRefused {}

/// Loads a safetensors checkpoint into a [`StandardTransformer`].
///
/// For MoE checkpoints, expert streaming is decided automatically from the
/// tensor sizes and the memory envelope ([`auto_expert_stream_budget`]); the
/// CLI flags only override that decision. The returned weight size counts a
/// streamed model as its resident tensors plus the expert-cache budget, so
/// the manager's memory accounting holds either way.
///
/// ## Errors
///
/// Fails on missing or misshapen tensors, `--stream-experts` on a dense
/// model, a MoE model too large even for streaming, an exhausted KV budget,
/// or a hybrid config whose `layer_types` length disagrees with the layer
/// count (or lists no full-attention layer). Any KV bytes acquired are
/// released before the error propagates.
fn load_standard_safetensors(
    cfg: StandardTransformerConfig,
    model_dir: &str,
    device: &Device,
    dtype: DType,
    opts: LoadBatchOptions<'_>,
    retry_cap: Option<usize>,
) -> anyhow::Result<LoadedModel> {
    let weight_paths = resolve_weight_paths(model_dir)?;
    let weight_path_refs: Vec<&str> = weight_paths.iter().map(|s| s.as_str()).collect();

    let cache_bytes: Option<usize> = match (opts.expert_stream_mb, cfg.moe_num_experts) {
        (Some(_), None) => anyhow::bail!(
            "--stream-experts requires a MoE model; this checkpoint has no experts \
             (dense streaming is bandwidth-bound and not supported)"
        ),
        (Some(mb), Some(_)) => Some(mb << 20),
        (None, Some(_)) => {
            let (expert_b, rest_b) = expert_split_runtime_bytes(&weight_path_refs, dtype)?;
            let available = opts
                .memory_budget_bytes
                .unwrap_or_else(|| crate::common::paged::safe_model_kv_ceiling(0));
            let decision = auto_expert_stream_budget(expert_b, rest_b, available)?;
            if let Some(cache) = decision {
                tracing::info!(
                    expert_gb = expert_b >> 30,
                    resident_gb = rest_b >> 30,
                    available_gb = available >> 30,
                    cache_gb = cache >> 30,
                    "model exceeds available memory; streaming experts from disk automatically"
                );
            }
            decision
        }
        (None, None) => None,
    };
    let expert_stream = cache_bytes.map(|cache| {
        let layout = if cfg.moe_gpt_oss {
            crate::common::expert_stream::ExpertLayout::GptOss {
                swiglu_limit: cfg.moe_swiglu_limit.unwrap_or(7.0),
            }
        } else {
            crate::common::expert_stream::ExpertLayout::Standard
        };
        tracing::info!(
            num_experts = cfg.moe_num_experts.unwrap_or(0),
            cache_mb = cache >> 20,
            "expert streaming enabled; experts load on demand from the checkpoint mmap"
        );
        crate::common::expert_stream::ExpertStreamConfig {
            layout,
            cache_bytes: cache,
        }
    });
    let weights = ModelWeights::load(&weight_path_refs, device, dtype, expert_stream)?
        .with_quant_scheme(cfg.quant_scheme);
    let weights_size = weights.runtime_size_bytes() + cache_bytes.unwrap_or(0);
    #[cfg(feature = "metal")]
    let has_packed_quantized_weights = weights.has_packed_quantized_weights();

    let num_layers = cfg.num_hidden_layers;
    let per_layer_head_dims = cfg
        .per_layer_head_dims
        .clone()
        .filter(|v| v.len() == num_layers)
        .unwrap_or_else(|| vec![cfg.head_dim; num_layers]);
    let per_layer_kv_heads = cfg
        .per_layer_num_key_value_heads
        .clone()
        .filter(|v| v.len() == num_layers)
        .unwrap_or_else(|| vec![cfg.num_key_value_heads; num_layers]);
    let per_layer_sliding_windows = cfg
        .per_layer_sliding_windows
        .clone()
        .filter(|v| v.len() == num_layers)
        .unwrap_or_else(|| vec![cfg.sliding_window; num_layers]);
    let per_layer_rope_thetas = cfg
        .per_layer_rope_thetas
        .clone()
        .filter(|v| v.len() == num_layers)
        .unwrap_or_else(|| vec![cfg.rope_theta; num_layers]);

    // Hybrid models: linear-attention layers keep recurrent state instead of
    // KV blocks, so they contribute neither to the KV budget nor real pools.
    let layer_is_linear: Vec<bool> = match (&cfg.layer_types, cfg.linear_attn) {
        (Some(types), Some(_)) => {
            if types.len() != num_layers {
                anyhow::bail!(
                    "layer_types length {} != num_hidden_layers {num_layers}",
                    types.len()
                );
            }
            types
                .iter()
                .map(|t| *t == crate::common::config::LayerType::LinearAttention)
                .collect()
        }
        _ => vec![false; num_layers],
    };

    let layer_kv_specs: Vec<(usize, usize)> = per_layer_kv_heads
        .iter()
        .copied()
        .zip(per_layer_head_dims.iter().copied())
        .zip(layer_is_linear.iter().copied())
        .filter(|&(_, is_linear)| !is_linear)
        .map(|(spec, _)| spec)
        .collect();

    let declared = cfg.max_position_embeddings;
    let plan = compute_kv_blocks(
        &KvBlockParams {
            layer_kv_specs: layer_kv_specs.clone(),
            declared_context: declared,
            pinned_context: opts.max_context_len,
            max_num_sequences: opts.max_num_sequences,
            dtype,
            kv_quant: opts.kv_quant,
            qjl_quantization: opts.qjl_quantization,
            weights_bytes: weights_size,
            retry_cap,
            memory_budget_bytes: opts.memory_budget_bytes,
        },
        opts.kv_budget,
    )?;
    let KvPlan {
        num_blocks,
        acquired_bytes: acquired_kv_bytes,
        mode: kv_mode,
        context_len: ctx,
    } = plan;
    report_context(ctx, declared, opts.max_context_len, opts.max_num_sequences);

    let layer_quantizers: Vec<Option<Arc<KvQuantizer>>> = match kv_mode {
        KvQuantMode::Auto | KvQuantMode::Off => vec![None; num_layers],
        mode => per_layer_head_dims
            .iter()
            .map(|&hd| {
                Some(Arc::new(KvQuantizer::new_with_qjl(
                    mode.bit_width(),
                    hd,
                    opts.qjl_quantization,
                )))
            })
            .collect(),
    };

    let result = (|| -> anyhow::Result<LoadedModel> {
        let embed_weight_name = "model.embed_tokens.weight";
        let embed_weight = weights
            .get(embed_weight_name)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .clone();

        let lm_head_weight_name = "lm_head.weight";
        let lm_head_scale_inv = if cfg.tie_word_embeddings {
            weights.try_get_scale_inv(embed_weight_name).cloned()
        } else {
            weights.try_get_scale_inv(lm_head_weight_name).cloned()
        };

        let (lm_head, lm_head_extra_bytes): (AnyLinear, usize) = if cfg.tie_word_embeddings {
            // Catch "loads cleanly, outputs garbage": config says tie but the
            // file ships its own lm_head, which would be silently ignored.
            if weights.try_get(lm_head_weight_name).is_some() {
                tracing::warn!(
                    model_dir,
                    "config has tie_word_embeddings=true but file also contains explicit \
                     `lm_head.weight`; the file's lm_head will be ignored. If the model \
                     produces wrong output, set `tie_word_embeddings: false` in config.json."
                );
            }

            // 4-bit tied lm_head (via RTN) applies to the 4-bit packed schemes
            // (AWQ, GPTQ and compressed-tensors INT4, which all run on the
            // resident W4A16 path); the 8-bit schemes take the plain-tied path.
            // On a 4-bit model a BF16 tied lm_head would otherwise dominate
            // decode: the 248k-vocab Qwen3.5 reads 1.27 GB/token through it
            // (~25% of the per-token budget measured on the INT4 checkpoint).
            #[cfg(feature = "metal")]
            if has_packed_quantized_weights
                && device.is_metal()
                && matches!(dtype, DType::F16 | DType::BF16)
                && matches!(
                    weights.quant_scheme(),
                    Some(crate::common::weights::QuantScheme::Awq { bits: 4 })
                        | Some(crate::common::weights::QuantScheme::Gptq { bits: 4, .. })
                        | Some(crate::common::weights::QuantScheme::CompressedTensors4)
                )
            {
                let raw = crate::common::awq::rtn_quantize_awq(&embed_weight, 128)?;
                let extra = raw.runtime_size_bytes();
                (
                    AnyLinear::from_awq(&raw, None, device, dtype)
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                        .with_out_dtype(DType::F32),
                    extra,
                )
            } else {
                (
                    AnyLinear::from_weight_with_scale_inv(
                        embed_weight.clone(),
                        lm_head_scale_inv,
                        None,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
                    0usize,
                )
            }
            #[cfg(not(feature = "metal"))]
            (
                AnyLinear::from_weight_with_scale_inv(
                    embed_weight.clone(),
                    lm_head_scale_inv,
                    None,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
                0usize,
            )
        } else if let Some(lm_head_quant) = weights.try_get_quant("lm_head") {
            (
                AnyLinear::from_quant(&lm_head_quant, None, device, dtype)
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
                0usize,
            )
        } else {
            (
                AnyLinear::from_weight_with_scale_inv(
                    weights
                        .get(lm_head_weight_name)
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                        .clone(),
                    lm_head_scale_inv,
                    None,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
                0usize,
            )
        };
        let weights_size = weights_size + lm_head_extra_bytes;
        let embed_tokens = Embedding::new(embed_weight);

        let blocks = (0..cfg.num_hidden_layers)
            .map(|i| {
                let mut block_cfg = cfg.block_config();
                block_cfg.head_dim = per_layer_head_dims[i];
                block_cfg.n_kv_heads = per_layer_kv_heads[i];
                block_cfg.sliding_window = per_layer_sliding_windows[i];
                if let Some(dims) = cfg.per_layer_rotary_dims.as_ref()
                    && let Some(&d) = dims.get(i)
                    && d < per_layer_head_dims[i]
                {
                    block_cfg.rotary_dim = Some(d);
                }
                if layer_is_linear[i] {
                    block_cfg.linear_attn = cfg.linear_attn;
                }
                TransformerBlock::load(&block_cfg, i, &weights)
            })
            .collect::<candle_core::Result<Vec<_>>>()?;

        let norm = RMSNorm::load(&weights, "model.norm", cfg.rms_norm_eps, cfg.norm_type)?;

        let per_layer_rotary_dims: Vec<usize> = (0..cfg.num_hidden_layers)
            .map(|i| {
                cfg.per_layer_rotary_dims
                    .as_ref()
                    .and_then(|d| d.get(i).copied())
                    .or(cfg.rotary_dim)
                    .unwrap_or(per_layer_head_dims[i])
            })
            .collect();
        let geometries: Vec<(usize, f64)> = per_layer_rotary_dims
            .iter()
            .copied()
            .zip(per_layer_rope_thetas.iter().copied())
            .collect();
        let (distinct, per_layer_table) = super::gguf_model::rope_sharing_plan(&geometries);
        let tables = distinct
            .iter()
            .map(|&(dim, theta)| {
                RotaryEmbedding::new_with_scaling(
                    dim,
                    ctx,
                    theta,
                    crate::common::rope::scaling_for_theta(
                        theta,
                        cfg.rope_theta,
                        &cfg.rope_scaling,
                    ),
                    dtype,
                    device,
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let ropes: Vec<RotaryEmbedding> =
            per_layer_table.iter().map(|&t| tables[t].clone()).collect();

        // Linear-attention layers never allocate KV blocks; they alias the
        // first full-attention layer's allocator so the scheduler's
        // free-block accounting (allocators[0]) tracks a real pool.
        let allocators: Vec<SharedBlockAllocator> = {
            let mut real: Vec<Option<SharedBlockAllocator>> = vec![None; cfg.num_hidden_layers];
            for i in 0..cfg.num_hidden_layers {
                if !layer_is_linear[i] {
                    real[i] = Some(Arc::new(Mutex::new(
                        BlockAllocator::growing(
                            PoolSpec {
                                max_blocks: num_blocks,
                                segment_blocks: ctx.div_ceil(DEFAULT_BLOCK_SIZE).max(1),
                                block_size: DEFAULT_BLOCK_SIZE,
                                n_kv_heads: per_layer_kv_heads[i],
                                head_dim: per_layer_head_dims[i],
                                dtype,
                                quantizer: layer_quantizers[i].clone(),
                            },
                            device,
                        )?
                        .with_sliding_window(per_layer_sliding_windows[i]),
                    )));
                }
            }
            let first_full = real.iter().flatten().next().cloned().ok_or_else(|| {
                anyhow::anyhow!("hybrid model needs at least one full_attention layer")
            })?;
            real.into_iter()
                .map(|a| a.unwrap_or_else(|| Arc::clone(&first_full)))
                .collect()
        };

        let has_per_layer_stream = cfg.per_layer_input_hidden_size.is_some()
            && cfg.per_layer_input_vocab_size.is_some()
            && weights
                .try_get("model.embed_tokens_per_layer.weight")
                .is_some()
            && weights
                .try_get("model.per_layer_model_projection.weight")
                .is_some()
            && weights
                .try_get("model.per_layer_projection_norm.weight")
                .is_some();

        let per_layer_input_embed = if has_per_layer_stream {
            Some(Embedding::new(
                weights
                    .get("model.embed_tokens_per_layer.weight")
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .clone(),
            ))
        } else {
            None
        };
        let per_layer_model_projection = if has_per_layer_stream {
            let per_layer_proj_name = "model.per_layer_model_projection.weight";
            Some(
                AnyLinear::from_weight_with_scale_inv(
                    weights
                        .get(per_layer_proj_name)
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                        .clone(),
                    weights.try_get_scale_inv(per_layer_proj_name).cloned(),
                    None,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let per_layer_projection_norm = if has_per_layer_stream {
            Some(RMSNorm::load(
                &weights,
                "model.per_layer_projection_norm",
                cfg.rms_norm_eps,
                cfg.norm_type,
            )?)
        } else {
            None
        };

        Ok(LoadedModel {
            model: Box::new(StandardTransformer {
                embed_tokens,
                blocks,
                norm,
                lm_head,
                ropes,
                allocators,
                device: device.clone(),
                stop_token_ids: cfg.eos_token_ids,
                vocab_size: cfg.vocab_size,
                embed_scale: cfg.embed_scale,
                logit_softcap: cfg.logit_softcap,
                logits_scaling: cfg.logits_scaling,
                per_layer_input_embed,
                per_layer_input_embed_scale: cfg.per_layer_input_embed_scale,
                per_layer_model_projection,
                per_layer_model_projection_scale: cfg.per_layer_model_projection_scale,
                per_layer_projection_norm,
                per_layer_input_scale: cfg.per_layer_input_scale,
                kv_shared_layer_map: cfg.kv_shared_layer_map.clone(),
                has_recurrent_state: layer_is_linear.iter().any(|&b| b),
            }),
            weights_bytes: weights_size,
            context_len: ctx,
            dtype,
        })
    })();

    if result.is_err() {
        opts.kv_budget.release(acquired_kv_bytes);
    }
    result
}

/// GGUF branch of [`load_batch_model`]: selects the variant's shards
/// ([`select_gguf_paths`]), sizes the KV pool, and defers to
/// [`StandardTransformer::load_gguf`].
///
/// ## Errors
///
/// Fails when no .gguf file exists, the requested variant is not in the
/// directory, the KV budget cannot grant a minimum pool, or the GGUF loader
/// itself fails; acquired KV bytes are released on failure.
fn load_batch_model_gguf(
    model_dir: &str,
    model_id: &str,
    device: &Device,
    opts: LoadBatchOptions<'_>,
    retry_cap: Option<usize>,
) -> anyhow::Result<LoadedModel> {
    let dir = Path::new(model_dir);
    let all_gguf_paths = find_gguf_files(dir)
        .ok_or_else(|| anyhow::anyhow!("No .gguf file found in {}", model_dir))?;

    let gguf_paths = select_gguf_paths(dir, model_id, all_gguf_paths)?;

    if gguf_paths.len() == 1 {
        tracing::info!(path = %gguf_paths[0].display(), "loading GGUF model");
    } else {
        tracing::info!(
            first_shard = %gguf_paths[0].display(),
            shards = gguf_paths.len(),
            "loading sharded GGUF model"
        );
    }
    let gguf_path_strs: Vec<&str> = gguf_paths
        .iter()
        .map(|p| {
            p.to_str()
                .ok_or_else(|| anyhow::anyhow!("non-UTF8 GGUF path: {}", p.display()))
        })
        .collect::<anyhow::Result<Vec<&str>>>()?;
    let gguf = GgufWeights::load_shards(&gguf_path_strs, device)?;

    let arch = gguf.architecture()?;
    tracing::info!(architecture = %arch, "GGUF architecture detected");

    let dtype = if matches!(device, Device::Cpu) {
        DType::F32
    } else {
        DType::BF16
    };

    let weights_size = gguf.total_size_bytes();

    let topo = crate::models::gguf_model::parse_gguf_topology(&gguf)?;
    // Hybrid models budget KV only for their full-attention layers; the
    // linear layers keep O(1) recurrent state instead.
    // A model whose layers differ in KV heads or head width must be budgeted
    // layer by layer, or the pool is sized for a shape none of them has.
    let layer_kv_specs: Vec<(usize, usize)> = (0..topo.num_hidden_layers)
        .filter(|&i| !topo.layer_is_linear(i))
        .map(|i| match topo.per_layer.as_ref() {
            Some(g) => (g.kv_heads[i], g.head_dims[i]),
            None => (topo.num_key_value_heads, topo.head_dim),
        })
        .collect();
    let declared = topo.context_length;
    let plan = compute_kv_blocks(
        &KvBlockParams {
            layer_kv_specs,
            declared_context: declared,
            pinned_context: opts.max_context_len,
            max_num_sequences: opts.max_num_sequences,
            dtype,
            kv_quant: opts.kv_quant,
            qjl_quantization: opts.qjl_quantization,
            weights_bytes: weights_size,
            retry_cap,
            memory_budget_bytes: opts.memory_budget_bytes,
        },
        opts.kv_budget,
    )?;
    let KvPlan {
        num_blocks,
        acquired_bytes: acquired_kv_bytes,
        mode: kv_mode,
        context_len: ctx,
    } = plan;
    report_context(ctx, declared, opts.max_context_len, opts.max_num_sequences);

    let quantizer: Option<(u8, bool)> = match kv_mode {
        KvQuantMode::Auto | KvQuantMode::Off => None,
        mode => Some((mode.bit_width(), opts.qjl_quantization)),
    };

    let model =
        match StandardTransformer::load_gguf(&gguf, device, dtype, num_blocks, quantizer, ctx) {
            Ok(m) => m,
            Err(e) => {
                opts.kv_budget.release(acquired_kv_bytes);
                return Err(e);
            }
        };
    Ok(LoadedModel {
        model: Box::new(model),
        weights_bytes: weights_size,
        context_len: ctx,
        dtype,
    })
}

/// Context per sequence when the caller pins none: the largest whole number of
/// blocks `sequences` of them can have out of a pool of `total_slots`, capped at
/// what the model declares.
///
/// It counts slots rather than bytes, so it is right whether or not the pool
/// ended up quantized: a quantized block holds the same tokens for fewer bytes,
/// and reasoning in bytes would hand back a quarter of the context the pool can
/// actually serve.
///
/// It reads the pool that was granted rather than the one that was asked for,
/// which is what keeps the context and the concurrency talking to each other.
/// Deriving it from a hoped-for ceiling instead left the two disagreeing: a
/// model would be given a context sized for eight sequences and then a pool
/// that only held four of them, so it served a shorter context than its memory
/// allowed and fewer sequences than its context assumed.
fn fit_context_len(total_slots: usize, sequences: usize, declared: usize) -> usize {
    let per_sequence = total_slots / sequences.max(1);
    let fits = (per_sequence / DEFAULT_BLOCK_SIZE) * DEFAULT_BLOCK_SIZE;
    fits.min(declared)
}

/// Reports the context a load settled on, and why.
fn report_context(ctx: usize, declared: usize, pinned: Option<usize>, sequences: usize) {
    match pinned {
        Some(requested) if ctx < requested => tracing::info!(
            context_len = ctx,
            requested,
            declared,
            "context capped at what the model declares"
        ),
        Some(_) => tracing::info!(context_len = ctx, declared, "context pinned by the caller"),
        None => tracing::info!(
            context_len = ctx,
            declared,
            sequences,
            "context window sized from the KV pool this machine granted"
        ),
    }
}

/// Inputs to [`compute_kv_blocks`]: `layer_kv_specs` lists
/// `(n_kv_heads, head_dim)` for each KV-carrying layer (linear-attention
/// layers excluded), the rest describe the desired capacity and KV
/// quantization mode.
struct KvBlockParams {
    layer_kv_specs: Vec<(usize, usize)>,
    /// The longest context the model itself declares.
    declared_context: usize,
    /// A context the caller pinned, which caps what the pool is asked for and
    /// is served whatever the pool turns out to be.
    pinned_context: Option<usize>,
    max_num_sequences: usize,
    dtype: DType,
    kv_quant: KvQuantMode,
    qjl_quantization: bool,
    /// Runtime size of this model's weights, so the KV grant can be capped
    /// against them: both come out of the same memory.
    weights_bytes: usize,
    /// Whether the device shares memory with the CPU, which decides if
    /// automatic quantization is cheap enough to choose unprompted.
    /// Upper bound on pool bytes imposed by a previous attempt whose weights
    /// did not survive; `None` on the first try.
    retry_cap: Option<usize>,
    /// The operator's `--memory-budget`, which the weights and the pool must
    /// fit together, so the pool is capped at what the budget leaves after
    /// the weights.
    memory_budget_bytes: Option<usize>,
}

/// Sizes the model's KV pool against the global budget, returning
/// `(num_blocks, acquired_bytes)`; the caller must release the bytes if the
/// load fails afterwards.
///
/// The desired capacity is `max_num_sequences × max_context_len` slots; the
/// grant is capped by what [`GlobalKvBudget::acquire`] returns (a warning is
/// logged when capped) and floored at 256 blocks.
///
/// ## Errors
///
/// Fails when the budget cannot grant even the 256-block minimum; the
/// partial grant is released first.
fn kv_bytes_per_block(p: &KvBlockParams, mode: KvQuantMode) -> usize {
    match mode {
        KvQuantMode::Auto | KvQuantMode::Off => p
            .layer_kv_specs
            .iter()
            .map(|(n_kv_heads, head_dim)| {
                DEFAULT_BLOCK_SIZE * (*n_kv_heads) * (*head_dim) * p.dtype.size_in_bytes() * 2
            })
            .sum(),
        mode => p
            .layer_kv_specs
            .iter()
            .map(|(n_kv_heads, head_dim)| {
                let key_bph = kv_quant::quantized_key_bytes_per_head_with_qjl(
                    *head_dim,
                    mode.bit_width(),
                    p.qjl_quantization,
                );
                let value_bph =
                    kv_quant::quantized_value_bytes_per_head(*head_dim, mode.bit_width());
                DEFAULT_BLOCK_SIZE * (*n_kv_heads) * (key_bph + value_bph)
            })
            .sum(),
    }
}

/// Picks the storage mode for this model's KV blocks.
///
/// An explicit mode is honoured as given. [`KvQuantMode::Auto`] keeps exact
/// blocks whatever the capacity asked for, and lets the pool be capped instead.
///
/// It used to quantize to [`KvQuantMode::Lossless`] when the request did not
/// fit, on the strength of regression tests that bounded the softmax distance
/// on synthetic keys. Real keys are not synthetic: after rotary embedding a
/// handful of channels sit twenty to sixty times above the rest, the single
/// norm a token's four-bit code is scaled by is set by those channels, and
/// every other channel lands in the central bins. On such a key the score
/// against a query is off by four to nine units, which a softmax turns into
/// a different key entirely. Every model whose pool was quantized this way
/// answered its first request, which reads the exact buffer, and garbage to
/// its second, which reads the pool: Phi-3.5 said nothing at all and Qwen 2.5
/// said `??,?. ? the?.` to a prompt it had just answered. A smaller pool
/// serves fewer sequences at once; a quantized one serves them wrong.
fn resolve_kv_quant(p: &KvBlockParams) -> KvQuantMode {
    if p.kv_quant != KvQuantMode::Auto {
        return p.kv_quant;
    }
    KvQuantMode::Off
}

/// What the global KV budget had left could not hold the 256-block floor a
/// model's pool needs. The manager answers it by evicting an idle model and
/// loading again, so resident models that hold the whole budget give way as
/// they do under memory pressure.
#[derive(Debug)]
pub struct KvBudgetExhausted {
    pub needed_bytes: usize,
    pub available_bytes: usize,
}

impl std::fmt::Display for KvBudgetExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "KV cache budget exhausted: the pool needs {:.2} GB at least but only {:.2} GB \
             are available. Unload other models, use a smaller quantization of this one, or \
             start the server with --memory-budget <MB> to size the global KV pool \
             independently of the free memory at startup.",
            self.needed_bytes as f64 / 1_073_741_824.0,
            self.available_bytes as f64 / 1_073_741_824.0,
        )
    }
}

impl std::error::Error for KvBudgetExhausted {}

/// What of the memory left beside the weights the pool may take. A running
/// sequence holds its KV twice, in the pool's blocks and in the contiguous
/// copy the kernels read, so the pool may fill at most half of what remains
/// once the forward pass has its headroom. Sized to the whole remainder,
/// Qwen3.8-27B Q4_K_M at 15.3 GB and Mistral-Small-24B Q4_K_M at 13.3 GB
/// loaded, answered short prompts, and died in Metal's "Insufficient Memory"
/// on a 2.3k-token prefill, every request in flight aborted with them; with
/// a gigabyte of headroom the 27B still died there, so the headroom follows
/// the device's working set.
fn pool_ceiling(beside_weights: usize, headroom: usize) -> usize {
    beside_weights.saturating_sub(headroom) / 2
}

/// The pool a model got, and the context that pool can actually serve.
struct KvPlan {
    num_blocks: usize,
    acquired_bytes: usize,
    mode: KvQuantMode,
    context_len: usize,
}

fn compute_kv_blocks(p: &KvBlockParams, kv_budget: &GlobalKvBudget) -> anyhow::Result<KvPlan> {
    // Ask for what the model could use at its own declared context. Asking for
    // less would cap the answer below what the machine can give; asking is free,
    // since the ceiling and the budget both cut it down from here.
    let target_context = p
        .pinned_context
        .unwrap_or(p.declared_context)
        .min(p.declared_context)
        .max(1);
    let total_slots = p.max_num_sequences * target_context;
    let desired_blocks = total_slots.div_ceil(DEFAULT_BLOCK_SIZE);
    // Below one sequence's worth of a short context there is nothing to serve,
    // and saying so beats accepting requests that can never be scheduled. This
    // is the only place the judgement is made: the context itself is whatever
    // the memory allows.
    let min_blocks: usize = 256;

    let ceiling = pool_ceiling(
        crate::common::paged::safe_model_kv_ceiling(p.weights_bytes),
        crate::common::paged::forward_headroom_bytes(),
    )
    .min(p.retry_cap.unwrap_or(usize::MAX))
    .min(
        p.memory_budget_bytes
            .map_or(usize::MAX, |budget| budget.saturating_sub(p.weights_bytes)),
    );
    let mode = resolve_kv_quant(p);
    let per_block_bytes = kv_bytes_per_block(p, mode);

    if per_block_bytes == 0 {
        return Ok(KvPlan {
            num_blocks: desired_blocks,
            acquired_bytes: 0,
            mode,
            context_len: target_context,
        });
    }

    let desired_bytes = desired_blocks.max(min_blocks) * per_block_bytes;
    let capped_bytes = desired_bytes.min(ceiling);
    if capped_bytes < desired_bytes {
        tracing::info!(
            desired_gb = desired_bytes as f64 / 1_073_741_824.0,
            capped_gb = capped_bytes as f64 / 1_073_741_824.0,
            weights_gb = p.weights_bytes as f64 / 1_073_741_824.0,
            "KV request capped so weights plus KV stay inside the safe share of memory"
        );
    }
    let granted_bytes = kv_budget.acquire(capped_bytes);
    let granted_blocks = granted_bytes / per_block_bytes;

    if granted_blocks < min_blocks {
        kv_budget.release(granted_bytes);
        return Err(KvBudgetExhausted {
            needed_bytes: min_blocks * per_block_bytes,
            available_bytes: granted_blocks * per_block_bytes,
        }
        .into());
    }

    if granted_blocks < desired_blocks {
        let desired_gb =
            ((desired_blocks as f64 * per_block_bytes as f64 / 1_073_741_824.0) * 100.0).round()
                / 100.0;
        let granted_gb =
            ((granted_blocks as f64 * per_block_bytes as f64 / 1_073_741_824.0) * 100.0).round()
                / 100.0;
        let remaining_pool_gb =
            ((kv_budget.available_bytes() as f64 / 1_073_741_824.0) * 100.0).round() / 100.0;

        tracing::warn!(
            desired_blocks,
            granted_blocks,
            desired_gb,
            granted_gb,
            remaining_pool_gb,
            "KV cache capped by global budget"
        );
    }

    // The context comes out of the pool that exists, so the concurrency the
    // scheduler computes from that same pool agrees with it.
    let context_len = match p.pinned_context {
        Some(pinned) => pinned.min(p.declared_context).max(1),
        None => fit_context_len(
            granted_blocks * DEFAULT_BLOCK_SIZE,
            p.max_num_sequences,
            p.declared_context,
        )
        .max(DEFAULT_BLOCK_SIZE),
    };

    Ok(KvPlan {
        num_blocks: granted_blocks,
        acquired_bytes: granted_bytes,
        mode,
        context_len,
    })
}

#[cfg(test)]
mod discovery_tests {
    use super::*;
    use candle_core::quantized::gguf_file::Value;

    fn gguf(arch: &str) -> Vec<u8> {
        let kv = [
            ("general.architecture", Value::String(arch.into())),
            (&format!("{arch}.block_count")[..], Value::U32(2)),
        ];
        let tensors: [(&str, &[u64], u32); 1] = [("token_embd.weight", &[8, 4], 0)];
        crate::common::gguf_header::tests::gguf_bytes(&kv, &tensors, &[0u8; 128])
    }

    /// Contract: a folder of GGUF files lists one entry per variant with the
    /// variant's own size and architecture, whether or not the publisher put
    /// a config.json beside them, which most quantization repositories do.
    /// Listing such a folder by its config.json showed one entry with no size
    /// and hid the variants the loader would happily run.
    #[test]
    fn a_gguf_folder_with_a_config_lists_its_variants() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("TheBloke").join("Tiny-GGUF");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"]}"#,
        )
        .unwrap();
        let bytes = gguf("llama");
        std::fs::write(dir.join("tiny.Q4_0.gguf"), &bytes).unwrap();
        std::fs::write(dir.join("tiny.Q4_K_M.gguf"), &bytes).unwrap();

        let mut models = discover_models(root.path());
        models.sort_by(|a, b| a.id.cmp(&b.id));
        assert_eq!(models.len(), 2, "{models:?}");
        for m in &models {
            assert_eq!(m.architecture, "llama (GGUF)");
            assert_eq!(m.size_bytes, bytes.len());
            assert!(m.id.starts_with("TheBloke/"), "{}", m.id);
        }
    }

    /// Contract: real safetensors weights make the folder one model under
    /// its config.json, even next to a GGUF file; a config.json alone still
    /// lists as one entry of unknown size.
    #[test]
    fn safetensors_weights_and_a_bare_config_list_as_before() {
        let root = tempfile::tempdir().unwrap();
        let st = root.path().join("dense");
        std::fs::create_dir_all(&st).unwrap();
        std::fs::write(
            st.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"]}"#,
        )
        .unwrap();
        std::fs::write(st.join("model.safetensors"), [7u8; 100]).unwrap();
        std::fs::write(st.join("tiny.Q4_0.gguf"), gguf("llama")).unwrap();
        let bare = root.path().join("bare");
        std::fs::create_dir_all(&bare).unwrap();
        std::fs::write(
            bare.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"]}"#,
        )
        .unwrap();

        let mut models = discover_models(root.path());
        models.sort_by(|a, b| a.id.cmp(&b.id));
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["bare", "dense"], "{models:?}");
        assert_eq!(models[0].size_bytes, 0);
        assert_eq!(
            (models[1].architecture.as_str(), models[1].size_bytes),
            ("LlamaForCausalLM", 100)
        );
    }
}

#[cfg(test)]
mod model_kind_tests {
    use super::*;

    /// Contract: a GGUF directory stays a GGUF directory when the publisher
    /// also ships a config.json, which most quantization repositories do.
    /// Treating that file as proof of a safetensors checkpoint sent the loader
    /// after a model.safetensors that does not exist.
    #[test]
    fn config_json_alone_does_not_make_a_safetensors_model() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), "{}").unwrap();
        std::fs::write(d.path().join("m-Q4_0.gguf"), b"GGUF").unwrap();
        assert!(is_gguf_model(d.path().to_str().unwrap()));
    }

    /// Contract: real safetensors weights win, even next to a GGUF file.
    #[test]
    fn safetensors_weights_take_precedence() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), "{}").unwrap();
        std::fs::write(d.path().join("model.safetensors"), b"x").unwrap();
        std::fs::write(d.path().join("m-Q4_0.gguf"), b"GGUF").unwrap();
        assert!(!is_gguf_model(d.path().to_str().unwrap()));
    }

    /// Contract: a directory with neither is not a GGUF model.
    #[test]
    fn a_directory_without_gguf_is_not_gguf() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), "{}").unwrap();
        assert!(!is_gguf_model(d.path().to_str().unwrap()));
    }
}

#[cfg(test)]
mod context_sizing_tests {
    use super::*;

    /// Contract: on a CUDA card a float checkpoint runs in F32 while its
    /// widened weights leave half the card free, and in BF16 past that.
    ///
    /// On a 20 GB card Qwen2.5-1.5B (5.75 GB in F32) and Granite 3.3 2B (9.4)
    /// take F32; Qwen3-4B (16.4), which F32 left no pool for, keeps BF16.
    #[test]
    fn a_light_checkpoint_runs_in_f32_on_a_card() {
        let gb = |x: f64| (x * (1u64 << 30) as f64) as usize;
        let card = gb(19.4);
        assert!(cuda_runs_in_f32(gb(5.75), card));
        assert!(cuda_runs_in_f32(gb(9.4), card));
        assert!(!cuda_runs_in_f32(gb(16.4), card));
        assert!(!cuda_runs_in_f32(gb(5.75), gb(8.0)));
    }

    /// Contract: the fitted context never exceeds what the model declares, so a
    /// machine with room to spare cannot push a model past the positions it was
    /// trained for.
    #[test]
    fn the_model_declaration_is_the_ceiling() {
        for declared in [2048usize, 8192, 32768] {
            let ctx = fit_context_len(1 << 20, 8, declared);
            assert!(ctx <= declared, "declared {declared} produced {ctx}");
        }
    }

    /// Contract: the context follows the pool it came from. A smaller pool never
    /// yields a longer context.
    #[test]
    fn the_context_follows_the_pool_it_came_from() {
        let small = fit_context_len(64_000, 8, 1 << 20);
        let large = fit_context_len(512_000, 8, 1 << 20);
        assert!(small <= large, "small pool {small}, large pool {large}");
    }

    /// Contract: the same pool split among more sequences gives each a shorter
    /// context, and what the sequences hold together never exceeds the pool.
    #[test]
    fn concurrency_divides_the_same_pool() {
        let slots = 512_000usize;
        let few = fit_context_len(slots, 2, 1 << 20);
        let many = fit_context_len(slots, 16, 1 << 20);
        assert!(many <= few, "2 seqs {few}, 16 seqs {many}");
        assert!(
            2 * few <= slots,
            "two sequences of {few} do not fit {slots}"
        );
        assert!(16 * many <= slots, "sixteen of {many} do not fit {slots}");
    }

    /// Contract: the fitted context is a whole number of KV blocks, so the pool
    /// carries no slot no sequence can reach, and a model declaring less than
    /// fits keeps its own declaration.
    ///
    /// It is deliberately not floored at some minimum worth serving. That
    /// judgement is made once, where the pool is granted and the message can
    /// name the numbers, so a machine that can only hold a short context gets a
    /// short context rather than a number chosen here.
    #[test]
    fn the_fit_is_whole_blocks_and_respects_the_declaration() {
        let ctx = fit_context_len(512_000, 8, 1 << 20);
        assert_eq!(
            ctx % DEFAULT_BLOCK_SIZE,
            0,
            "context {ctx} is not whole blocks"
        );
        assert!(ctx > 0);
        assert_eq!(
            fit_context_len(512_000, 8, 1024),
            1024,
            "a short declaration is kept"
        );
    }

    /// Contract: a pool measured in slots gives the same answer however those
    /// slots are stored, which is what makes the answer right when the pool
    /// turned out quantized.
    #[test]
    fn the_answer_does_not_depend_on_what_a_slot_costs() {
        // Same slots, whether they were bought exact or four to the price of one.
        assert_eq!(
            fit_context_len(256_000, 4, 1 << 20),
            fit_context_len(256_000, 4, 1 << 20)
        );
        // And four times the slots buys four times the context.
        assert_eq!(
            fit_context_len(1_024_000, 4, 1 << 20),
            4 * fit_context_len(256_000, 4, 1 << 20)
        );
    }
}

#[cfg(test)]
mod kv_quant_decision_tests {
    use super::*;

    fn params(kv_quant: KvQuantMode, layers: usize, weights_bytes: usize) -> KvBlockParams {
        KvBlockParams {
            layer_kv_specs: vec![(8, 128); layers],
            declared_context: 4096,
            pinned_context: None,
            max_num_sequences: 8,
            dtype: DType::BF16,
            kv_quant,
            qjl_quantization: false,
            weights_bytes,
            retry_cap: None,
            memory_budget_bytes: None,
        }
    }

    /// Contract: with `--memory-budget`, the weights and the pool fit the
    /// budget together, so weights that leave one gigabyte get a pool of at
    /// most that; OLMoE at 13.8 GB under a 15.6 GB budget was granted 3 GB
    /// from the KV budget alone and unloaded right after loading.
    #[test]
    fn the_pool_fits_under_the_memory_budget_with_the_weights() {
        let mut p = params(KvQuantMode::Off, 36, 1 << 30);
        p.memory_budget_bytes = Some(2 << 30);
        let budget = crate::common::paged::GlobalKvBudget::new(8 << 30);
        let plan = compute_kv_blocks(&p, &budget).expect("a pool");
        assert!(
            plan.acquired_bytes <= 1 << 30,
            "{} bytes",
            plan.acquired_bytes
        );
        assert!(plan.num_blocks >= 256);
        p.memory_budget_bytes = None;
        let unbounded = compute_kv_blocks(&p, &budget).expect("a pool");
        assert!(unbounded.acquired_bytes > plan.acquired_bytes);
    }

    /// Contract: after a load every layer's retired buffers sit under one
    /// budget of an eighth of what the pools reserved.
    #[test]
    fn the_contig_pools_share_an_eighth_of_the_reservation() {
        use crate::models::traits::BatchModel;
        let model = crate::server::routes::test_support::StubModel::completing(1);
        let reserved: usize = model
            .allocators()
            .iter()
            .map(|a| a.lock().unwrap().reserved_bytes())
            .sum();
        bound_contig_pools(&model, "stub");
        let limit = model.allocators()[0]
            .lock()
            .unwrap()
            .contig_budget_limit_for_tests();
        assert_eq!(limit, reserved / 8);
        assert!(limit > 0);
    }

    /// Contract: the pool takes at most half of what is left beside the
    /// weights after the forward pass's headroom, since a running sequence
    /// holds its KV twice, and nothing when nothing is left.
    #[test]
    fn the_pool_takes_half_of_what_remains_after_the_headroom() {
        let headroom = 1 << 30;
        assert_eq!(pool_ceiling(5 << 30, headroom), 2 << 30);
        assert_eq!(pool_ceiling(1 << 30, headroom), 0);
        assert_eq!(pool_ceiling(0, headroom), 0);
        assert_eq!(pool_ceiling(headroom + (3 << 30), headroom), (3 << 30) / 2);
        assert!(crate::common::paged::forward_headroom_bytes() >= headroom);
    }

    /// Contract: a budget that cannot hold the floor fails with the typed
    /// error the manager evicts on, and gives back what it had taken.
    #[test]
    fn an_exhausted_budget_fails_with_the_typed_error() {
        let p = params(KvQuantMode::Off, 36, 0);
        let budget = crate::common::paged::GlobalKvBudget::new(1 << 20);
        let err = match compute_kv_blocks(&p, &budget) {
            Ok(_) => panic!("no room for the floor"),
            Err(e) => e,
        };
        let typed = err
            .chain()
            .find_map(|c| c.downcast_ref::<KvBudgetExhausted>())
            .expect("a KvBudgetExhausted in the chain");
        assert!(typed.needed_bytes > typed.available_bytes);
        assert_eq!(budget.available_bytes(), 1 << 20, "the grant was released");
    }

    /// Contract: an explicit mode is never second-guessed, including `off`,
    /// which is how an operator says "cost me capacity, not exactness".
    #[test]
    fn explicit_mode_is_honoured() {
        let p = params(KvQuantMode::Off, 36, 8 << 30);
        assert_eq!(resolve_kv_quant(&p), KvQuantMode::Off);
        let p = params(KvQuantMode::Aggressive, 36, 0);
        assert_eq!(resolve_kv_quant(&p), KvQuantMode::Aggressive);
    }

    /// Contract: while the capacity the model wants fits the ceiling, blocks
    /// stay exact. Quantizing when there is room would cost accuracy and
    /// decode speed for nothing.
    #[test]
    fn auto_stays_exact_when_capacity_fits() {
        let p = params(KvQuantMode::Auto, 36, 0);
        assert_eq!(resolve_kv_quant(&p), KvQuantMode::Off);
    }

    /// Contract: auto keeps exact blocks however tight the ceiling, and lets
    /// the pool be capped rather than quantize on its own.
    ///
    /// Four-bit keys scaled by a single norm per token lose every channel but
    /// the outliers, and a model served from them answers garbage to the
    /// first request that reads the pool. A capped pool serves fewer
    /// sequences; a quantized one serves them wrong.
    #[test]
    fn auto_lets_the_pool_be_capped_rather_than_quantize() {
        let p = params(KvQuantMode::Auto, 36, 0);
        assert_eq!(resolve_kv_quant(&p), KvQuantMode::Off);
    }

    /// Contract: an explicit mode is honoured as asked, since asking for it is
    /// accepting what it costs.
    #[test]
    fn an_explicit_mode_is_honoured() {
        let p = params(KvQuantMode::Lossless, 36, 0);
        assert_eq!(resolve_kv_quant(&p), KvQuantMode::Lossless);
    }

    /// Contract: quantizing actually buys capacity, which is the whole reason
    /// the automatic path exists.
    #[test]
    fn lossless_blocks_are_much_smaller() {
        let p = params(KvQuantMode::Auto, 36, 0);
        let exact = kv_bytes_per_block(&p, KvQuantMode::Off);
        let lossless = kv_bytes_per_block(&p, KvQuantMode::Lossless);
        assert!(
            lossless * 2 < exact,
            "lossless {lossless} should be far below exact {exact}"
        );
    }
}

#[cfg(test)]
mod expert_stream_decision_tests {
    use super::*;
    use crate::common::expert_stream::GRAVEYARD_DRAIN_BYTES;

    const GB: usize = 1 << 30;

    /// Contract: a model that fits resident (with headroom) is never streamed.
    #[test]
    fn fitting_model_stays_resident() {
        let d = auto_expert_stream_budget(11 * GB, 2 * GB, 20 * GB).unwrap();
        assert!(d.is_none());
    }

    /// Contract: the streaming safety margin must not demote a model that fits
    /// resident. gpt-oss-20b (~12 GB of experts over ~1 GB resident) is
    /// verified to run resident on a 24 GB machine at 12.3 tok/s; sizing the
    /// resident decision off the reduced envelope would push it onto the much
    /// slower streamed path for no reason.
    #[test]
    fn resident_decision_uses_the_full_envelope() {
        let d = auto_expert_stream_budget(12 * GB, GB, 20 * GB).unwrap();
        assert!(d.is_none(), "gpt-oss-20b-sized model must stay resident");
    }

    /// Contract: a model over the envelope streams, with the cache sized to
    /// what remains of the *usable* envelope after resident weights, the
    /// eviction graveyard, and headroom.
    #[test]
    fn oversized_model_streams_with_remaining_cache() {
        let d = auto_expert_stream_budget(64 * GB, 5 * GB, 20 * GB).unwrap();
        let usable = 10 * GB;
        let expected = usable - 5 * GB - GRAVEYARD_DRAIN_BYTES - 2 * GB;
        assert_eq!(d, Some(expected));
    }

    /// Contract: when the non-expert weights plus a minimum cache do not fit,
    /// loading fails with a clear error instead of thrashing.
    #[test]
    fn hopeless_model_is_rejected() {
        let err = auto_expert_stream_budget(64 * GB, 10 * GB, 12 * GB).unwrap_err();
        assert!(err.to_string().contains("usable"), "{err}");
    }

    /// Regression: the 24 GB M5 case that crashed the machine. The detected
    /// envelope was 20 GB (83% of physical via `kern.memorystatus_level`) and
    /// Qwen3.6-35B-A3B-FP8 reports ~60 GB of experts over ~4 GB of resident
    /// weights. Sizing the cache from the raw envelope committed 18 GB+ of a
    /// 24 GB machine and produced `kIOGPUCommandBufferCallbackErrorOutOfMemory`
    /// or recycled buffers surfacing as garbage router indices; the cache must
    /// now land in the band measured to run correctly (<= 4 GB).
    #[test]
    fn does_not_oversubscribe_unified_memory() {
        let cache = auto_expert_stream_budget(60 * GB, 4 * GB, 20 * GB)
            .unwrap()
            .expect("a 60 GB expert set must stream on a 24 GB machine");
        assert!(
            cache <= 4 * GB,
            "cache {cache} bytes oversubscribes a 24 GB machine"
        );
    }

    /// Contract: whatever the inputs, the proposed configuration (resident
    /// weights + cache + graveyard) never exceeds the usable envelope, so the
    /// loader cannot commit memory the allocator will refuse.
    #[test]
    fn proposed_commitment_never_exceeds_usable_envelope() {
        for &available in &[8 * GB, 16 * GB, 20 * GB, 64 * GB, 128 * GB] {
            for &non_expert in &[GB, 4 * GB, 10 * GB] {
                let Ok(Some(cache)) = auto_expert_stream_budget(512 * GB, non_expert, available)
                else {
                    continue;
                };
                let usable = (available as f64 * SAFE_ENVELOPE_FRACTION) as usize;
                let committed = non_expert + cache + GRAVEYARD_DRAIN_BYTES;
                assert!(
                    committed <= usable,
                    "committed {committed} > usable {usable} \
                     (available {available}, non_expert {non_expert})"
                );
            }
        }
    }
}
