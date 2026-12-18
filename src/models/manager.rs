//! Model lifecycle manager: on-demand loading, eviction, and the registry.
//!
//! [`ModelManager`] tracks one slot per decoder model.
//! [`ModelManager::get_or_load`] returns a ready handle, joins an in-flight
//! load, or spawns a fresh one ([`spawn_load`]: an OS thread loads and warms
//! the model, then runs the engine loop; a companion tokio task installs the
//! slot and notifies waiters). Eviction is two-fold: idle models past their
//! keep-alive are dropped by [`spawn_eviction_task`], and
//! [`ModelManager::evict_lru_for_bytes`] frees least-recently-used models
//! when a `--memory-budget` would be exceeded. Loaded-model metadata
//! persists in the on-disk registry ([`RegistryEntry`]) so later loads can
//! project memory needs; encoder (embedding) models live in a separate
//! always-resident cache ([`EncoderHandle`]).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use candle_core::Tensor;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::common::kv_quant::KvQuantMode;
use crate::common::paged::{
    GlobalKvBudget, PagedKvCache, SharedGlobalKvBudget, detect_system_kv_budget,
};
use crate::common::phase::{Phase, with_phase};
use crate::engine::Engine;
use crate::models::estimate::{
    awq_qweight_expansion, read_quantization_config, sum_safetensors_bytes,
};
use crate::models::loader;
use crate::models::traits::BatchModel;
use crate::scheduler::SchedulerConfig;
use crate::server::{IncomingRequest, engine_loop};
use crate::tokenizer::Tokenizer;

/// Per-request handle to a loaded model: the channel into its engine loop,
/// its tokenizer, and the context-length limit.
#[derive(Clone)]
pub struct ReadyHandle {
    pub request_tx: tokio_mpsc::Sender<IncomingRequest>,
    pub tokenizer: Arc<Tokenizer>,
    pub max_seq_len: usize,
    /// Tokens the model's KV pool can hold in all, which bounds a single
    /// request below `max_seq_len` when the pool came out smaller than the
    /// pinned context.
    pub kv_capacity_tokens: usize,
}

/// Lifecycle state of one model slot.
///
/// `Loading` queues the waiters to notify when the load resolves. `Ready`
/// holds the engine-loop channel plus the metadata reported for running
/// models and the eviction inputs: `last_used` and `effective_keep_alive`
/// drive both keep-alive expiry and LRU selection, the size fields count
/// against the memory budget, and setting `shutdown` makes the engine-loop
/// thread exit and drop the model.
enum SlotState {
    Loading {
        waiters: Vec<oneshot::Sender<Result<ReadyHandle, LoadFailure>>>,
    },
    Ready {
        request_tx: tokio_mpsc::Sender<IncomingRequest>,
        tokenizer: Arc<Tokenizer>,
        max_seq_len: usize,
        kv_capacity_tokens: usize,
        architecture: String,
        vocab_size: usize,
        num_layers: usize,
        last_used: Instant,
        effective_keep_alive: Duration,
        weights_size_bytes: usize,
        kv_cache_bytes: usize,
        shutdown: Arc<AtomicBool>,
    },
}

/// Snapshot of one loaded model as returned by the running-models listing.
pub struct RunningModelInfo {
    pub id: String,
    pub architecture: String,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub idle_seconds: u64,
    pub weights_size_bytes: usize,
    pub kv_cache_bytes: usize,
}

/// Persisted per-model metadata in the on-disk registry
/// (`.oxydllm_registry.json`).
///
/// Written only when a model is loaded through the HTTP server; the recorded
/// sizes give later loads an exact memory projection for eviction decisions.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RegistryEntry {
    pub architecture: String,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub size_bytes: usize,
    #[serde(default)]
    pub kv_cache_bytes: usize,
    pub last_used_secs: u64,
}

/// A loaded encoder-only embedding model, shared across requests.
#[derive(Clone)]
pub struct EncoderHandle {
    pub model: Arc<crate::models::encoder::EncoderModel>,
    pub tokenizer: Arc<Tokenizer>,
}

/// Owns every loaded model and decides what loads, stays, and gets evicted.
///
/// Holds the decoder slots ([`SlotState`]), the always-resident encoder
/// cache, the persistent registry, and the load-time configuration shared by
/// all models (device selection, KV budget and quantization, scheduler
/// limits, optional speculative draft). Wrapped in [`SharedModelManager`]
/// and locked briefly around slot bookkeeping; actual model loads run
/// outside the lock.
///
/// Eviction rules: models idle past their effective keep-alive are always
/// evicted, and loading a new model first evicts least-recently-used models
/// until the projected total fits. The ceiling for that is
/// `memory_budget_bytes` when the operator set one, otherwise the share of
/// physical memory models may collectively hold
/// ([`safe_total_commitment_bytes`](crate::common::paged::safe_total_commitment_bytes)),
/// so room is made without anyone having to know a flag exists. Only an
/// explicit budget also unloads a model whose real size exceeds it after the
/// load completes: doing that against an implicit ceiling would throw away the
/// very model the request asked for.
pub struct ModelManager {
    models_dir: PathBuf,
    slots: HashMap<String, SlotState>,
    encoders: HashMap<String, EncoderHandle>,
    keep_alive: Duration,
    memory_budget_bytes: Option<usize>,
    registry: BTreeMap<String, RegistryEntry>,
    cuda_devices: Vec<usize>,
    max_context_len: Option<usize>,
    kv_budget: SharedGlobalKvBudget,
    kv_quant: KvQuantMode,
    qjl_quantization: bool,
    require_gpu: bool,
    max_num_seqs: Option<usize>,
    max_queued_requests: usize,
    draft_model: Option<String>,
    expert_stream_mb: Option<usize>,
    discovery_cache: Option<DiscoveryCache>,
}

/// Cached filesystem discovery result, valid for [`DISCOVERY_CACHE_TTL`].
struct DiscoveryCache {
    discovered: Vec<loader::DiscoveredModel>,
    refreshed_at: Instant,
}

const DISCOVERY_CACHE_TTL: Duration = Duration::from_secs(5);

/// Shared, async-locked handle to the [`ModelManager`] used by all routes.
pub type SharedModelManager = Arc<tokio::sync::Mutex<ModelManager>>;

/// Why a model did not come up, for the response a waiting request gets:
/// a model that is not there, a machine without the memory for it (a KV
/// budget or a streamed-expert envelope refusal, retryable once memory is
/// freed), or anything else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadFailureKind {
    NotFound,
    Memory,
    Other,
}

/// A load that failed, with the message for the client and the kind the
/// status code follows.
#[derive(Clone, Debug)]
pub struct LoadFailure {
    pub message: String,
    pub kind: LoadFailureKind,
}

impl LoadFailure {
    fn other(message: String) -> Self {
        Self {
            message,
            kind: LoadFailureKind::Other,
        }
    }

    /// The failure of a load whose error chain says whether memory was the
    /// cause.
    fn from_load_error(e: &anyhow::Error) -> Self {
        let memory = e.chain().any(|c| {
            c.downcast_ref::<loader::KvBudgetExhausted>().is_some()
                || c.downcast_ref::<loader::MemoryEnvelopeRefused>().is_some()
        });
        Self {
            message: format!("Failed to load model: {e:#}"),
            kind: if memory {
                LoadFailureKind::Memory
            } else {
                LoadFailureKind::Other
            },
        }
    }
}

impl std::fmt::Display for LoadFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Outcome of [`ModelManager::get_or_load`]: `Ready` carries an immediately
/// usable handle, `Wait` a receiver that resolves when the (possibly already
/// in-flight) load completes or fails.
pub enum GetResult {
    Ready(ReadyHandle),
    Wait(oneshot::Receiver<Result<ReadyHandle, LoadFailure>>),
}

/// Path of the registry file inside the models directory.
pub fn registry_path(models_dir: &Path) -> PathBuf {
    models_dir.join(".oxydllm_registry.json")
}

/// Loads the registry from disk; a missing or malformed file yields an
/// empty registry (malformed JSON is logged and discarded).
pub fn load_registry(models_dir: &Path) -> BTreeMap<String, RegistryEntry> {
    let path = registry_path(models_dir);
    let raw = match std::fs::read_to_string(&path) {
        Ok(r) => r,
        Err(_) => return BTreeMap::new(),
    };
    match serde_json::from_str(&raw) {
        Ok(reg) => reg,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "registry JSON is malformed, starting with empty registry");
            BTreeMap::new()
        }
    }
}

/// Persists the registry atomically (write to a temp file, then rename);
/// failures are logged, never propagated.
pub fn save_registry(models_dir: &Path, registry: &BTreeMap<String, RegistryEntry>) {
    let path = registry_path(models_dir);
    let Ok(json) = serde_json::to_string_pretty(registry) else {
        return;
    };
    let tmp_path = path.with_extension("json.tmp");
    if let Err(e) = std::fs::write(&tmp_path, &json) {
        tracing::error!(path = %tmp_path.display(), error = %e, "failed to write registry tmp file");
        return;
    }
    if let Err(e) = std::fs::rename(&tmp_path, &path) {
        tracing::error!(
            from = %tmp_path.display(),
            to = %path.display(),
            error = %e,
            "failed to rename registry tmp file"
        );
        let _ = std::fs::remove_file(&tmp_path);
    }
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

const BYTES_PER_GB: f64 = 1_073_741_824.0;

fn gb(bytes: usize) -> f64 {
    bytes as f64 / BYTES_PER_GB
}

fn round_2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round_1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Sums the on-disk bytes of a model directory's safetensors and GGUF files.
pub fn estimate_model_size(model_dir: &Path) -> usize {
    std::fs::read_dir(model_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            e.path()
                .extension()
                .map(|x| x == "safetensors" || x == "gguf")
                .unwrap_or(false)
        })
        .filter_map(|e| std::fs::metadata(e.path()).ok())
        .map(|m| m.len() as usize)
        .sum()
}

/// Startup configuration for the [`ModelManager`], mirroring the server CLI
/// flags.
///
/// `memory_budget_bytes` enables LRU eviction and sizes the KV budget
/// deterministically; `keep_alive` is the default idle-eviction window
/// (overridable per request); `max_queued_requests` bounds each model's
/// request channel; `draft_model` names an optional speculative-decoding
/// draft; `expert_stream_mb` overrides the automatic streamed-expert cache
/// size for MoE models.
pub struct ModelManagerConfig {
    pub models_dir: PathBuf,
    pub keep_alive: Duration,
    pub memory_budget_bytes: Option<usize>,
    pub cuda_devices: Vec<usize>,
    pub max_context_len: Option<usize>,
    pub kv_quant: KvQuantMode,
    pub qjl_quantization: bool,
    pub require_gpu: bool,
    pub max_num_seqs: Option<usize>,
    pub max_queued_requests: usize,
    pub draft_model: Option<String>,
    pub expert_stream_mb: Option<usize>,
}

impl ModelManager {
    /// Builds the manager: loads the registry, prunes entries whose models no
    /// longer exist on disk, and sizes the global KV budget.
    ///
    /// Without `--memory-budget` the KV budget derives from the memory free
    /// at startup; under system memory pressure it can start near zero and
    /// every model load then fails with "KV cache budget exhausted", so a
    /// very low budget is warned about explicitly.
    pub fn new(config: ModelManagerConfig) -> Self {
        let ModelManagerConfig {
            models_dir,
            keep_alive,
            memory_budget_bytes,
            cuda_devices,
            max_context_len,
            kv_quant,
            qjl_quantization,
            require_gpu,
            max_num_seqs,
            max_queued_requests,
            draft_model,
            expert_stream_mb,
        } = config;
        let mut registry = load_registry(&models_dir);
        let valid_ids: std::collections::HashSet<String> = loader::discover_models(&models_dir)
            .into_iter()
            .map(|m| m.id)
            .collect();
        let before = registry.len();
        registry.retain(|id, _| valid_ids.contains(id));
        if registry.len() < before {
            tracing::info!(
                removed_entries = before - registry.len(),
                "removed stale registry entries"
            );
            save_registry(&models_dir, &registry);
        }
        let is_cpu = cuda_devices.is_empty();
        crate::common::paged::set_cuda_ordinal(cuda_devices.first().copied().unwrap_or(0));
        let kv_total = detect_system_kv_budget(memory_budget_bytes, is_cpu);
        tracing::info!(
            kv_cache_budget_gb = round_2(gb(kv_total)),
            "global KV cache budget configured"
        );
        if memory_budget_bytes.is_none() && kv_total < 1024 * 1024 * 1024 {
            tracing::warn!(
                kv_cache_budget_gb = round_2(gb(kv_total)),
                "KV cache budget is very low because system free memory was low at \
                 startup; model loads will likely fail. Pass --memory-budget <MB> \
                 to size the budget deterministically."
            );
        }
        let kv_budget = Arc::new(GlobalKvBudget::new(kv_total));
        if !matches!(kv_quant, KvQuantMode::Off | KvQuantMode::Auto) {
            tracing::info!(mode = %kv_quant.label(), "KV cache quantization enabled");
            tracing::info!(qjl_quantization, "QJL key quantization configuration");
            tracing::warn!(
                "KV quantization currently runs on CPU: each write performs a \
                 GPU -> CPU transfer + F32 cast. Expect throughput regression vs \
                 --kv-quant off (most pronounced on discrete CUDA GPUs)."
            );
        }

        Self {
            models_dir,
            slots: HashMap::new(),
            keep_alive,
            memory_budget_bytes,
            registry,
            cuda_devices,
            max_context_len,
            kv_budget,
            kv_quant,
            qjl_quantization,
            require_gpu,
            max_num_seqs,
            max_queued_requests,
            draft_model,
            expert_stream_mb,
            discovery_cache: None,
            encoders: HashMap::new(),
        }
    }

    pub fn memory_budget_bytes(&self) -> Option<usize> {
        self.memory_budget_bytes
    }

    /// Total weights plus KV bytes of all `Ready` slots, as counted against
    /// the memory budget.
    pub fn total_loaded_bytes(&self) -> usize {
        self.slots
            .values()
            .filter_map(|s| match s {
                SlotState::Ready {
                    weights_size_bytes,
                    kv_cache_bytes,
                    ..
                } => Some(*weights_size_bytes + *kv_cache_bytes),
                _ => None,
            })
            .sum()
    }

    /// Snapshot of every `Ready` model for the running-models listing.
    pub fn list_running(&self) -> Vec<RunningModelInfo> {
        let now = Instant::now();
        self.slots
            .iter()
            .filter_map(|(id, slot)| match slot {
                SlotState::Ready {
                    architecture,
                    vocab_size,
                    num_layers,
                    last_used,
                    weights_size_bytes,
                    kv_cache_bytes,
                    ..
                } => Some(RunningModelInfo {
                    id: id.clone(),
                    architecture: architecture.clone(),
                    vocab_size: *vocab_size,
                    num_layers: *num_layers,
                    idle_seconds: now.duration_since(*last_used).as_secs(),
                    weights_size_bytes: *weights_size_bytes,
                    kv_cache_bytes: *kv_cache_bytes,
                }),
                _ => None,
            })
            .collect()
    }

    /// Atomic `(discovered, registry)` snapshot; both reads happen under the
    /// same manager lock acquisition, with discovery cached for
    /// `DISCOVERY_CACHE_TTL` to avoid re-scanning the filesystem on each call.
    pub fn discovered_with_registry(
        &mut self,
    ) -> (
        Vec<loader::DiscoveredModel>,
        BTreeMap<String, RegistryEntry>,
    ) {
        let fresh = self
            .discovery_cache
            .as_ref()
            .is_some_and(|c| c.refreshed_at.elapsed() < DISCOVERY_CACHE_TTL);
        if !fresh {
            self.discovery_cache = Some(DiscoveryCache {
                discovered: loader::discover_models(&self.models_dir),
                refreshed_at: Instant::now(),
            });
        }
        let discovered = self.discovery_cache.as_ref().unwrap().discovered.clone();
        (discovered, self.registry.clone())
    }

    #[cfg(test)]
    pub fn discovery_cache_age(&self) -> Option<Duration> {
        self.discovery_cache
            .as_ref()
            .map(|c| c.refreshed_at.elapsed())
    }

    #[cfg(test)]
    pub fn invalidate_discovery_cache(&mut self) {
        self.discovery_cache = None;
    }

    /// The cached encoder for `model_id`, if one is already loaded.
    pub fn encoder_cached(&self, model_id: &str) -> Option<EncoderHandle> {
        self.encoders.get(model_id).cloned()
    }

    /// Caches a loaded encoder. Encoder models are small (hundreds of MB)
    /// and stay resident until shutdown; they are not part of the decoder
    /// LRU or memory-budget accounting.
    pub fn insert_encoder(&mut self, model_id: &str, handle: EncoderHandle) {
        self.encoders.insert(model_id.to_string(), handle);
    }

    /// Resolves the on-disk directory and device parameters an encoder load
    /// needs, without holding anything locked during the load itself.
    ///
    /// ## Errors
    ///
    /// Returns a message when `model_id` does not resolve to a directory in
    /// the models dir.
    pub fn encoder_load_info(
        &self,
        model_id: &str,
    ) -> Result<(String, Option<usize>, bool), String> {
        let path = loader::resolve_model_path(&self.models_dir, model_id)
            .ok_or_else(|| format!("model '{model_id}' not found in models directory"))?;
        Ok((
            path.to_string_lossy().to_string(),
            self.cuda_devices.first().copied(),
            self.require_gpu,
        ))
    }

    /// Best pre-load size estimate (weights + KV) for eviction decisions.
    /// Uses registry data when available; otherwise estimates from disk with
    /// dtype correction (CPU=F32 doubles BF16, AWQ keeps packed 4-bit).
    fn projected_size_bytes(&self, model_id: &str, model_path: &Path) -> usize {
        if let Some(entry) = self.registry.get(model_id)
            && entry.size_bytes > 0
        {
            return entry.size_bytes + entry.kv_cache_bytes;
        }

        let disk_bytes = estimate_model_size(model_path);
        let is_cpu = self.cuda_devices.is_empty();

        let config_path = model_path.join("config.json");
        let gpu_bytes = read_quantization_config(&config_path)
            .and_then(|qi| awq_qweight_expansion(qi.bits.unwrap_or(4)))
            .and_then(|expansion| {
                let (total, qweight) = sum_safetensors_bytes(model_path).ok()?;
                if qweight == 0 {
                    return None;
                }
                let other = total.saturating_sub(qweight);
                Some(other + (qweight as f64 * expansion) as usize)
            })
            .unwrap_or(disk_bytes);

        let (corrected, cpu_expansion) = if is_cpu {
            if let Some(gguf_path) = crate::models::loader::find_gguf_file(model_path) {
                let factor = crate::models::estimate::gguf_cpu_expansion(&gguf_path);
                ((gpu_bytes as f64 * factor) as usize, factor)
            } else {
                (gpu_bytes * 2, 2.0)
            }
        } else {
            (gpu_bytes, 1.0)
        };

        tracing::info!(
            model_id,
            projected_gb = round_2(gb(corrected)),
            estimate_source = "disk",
            cpu_expansion_factor = if is_cpu { cpu_expansion } else { 1.0 },
            "model not in registry, using projected memory size"
        );
        corrected
    }

    /// Evicts least-recently-used `Ready` models until `needed_bytes` fits
    /// in the memory budget, returning how many were evicted.
    ///
    /// A no-op (returns 0) when no memory budget is configured. Each
    /// eviction releases the model's KV budget reservation and sets its
    /// shutdown flag, which makes the engine-loop thread exit and drop the
    /// weights.
    pub fn evict_lru_for_bytes(&mut self, needed_bytes: usize) -> usize {
        let budget = self
            .memory_budget_bytes
            .unwrap_or_else(crate::common::paged::safe_total_commitment_bytes);
        let mut evicted = 0;
        loop {
            let used = self.total_loaded_bytes();
            if used + needed_bytes <= budget {
                break;
            }
            match self.evict_lru_one() {
                Some((id, freed)) => {
                    tracing::warn!(
                        model_id = %id,
                        evicted_gb = round_2(gb(freed)),
                        needed_gb = round_2(gb(needed_bytes)),
                        budget_gb = round_2(gb(budget)),
                        used_gb = round_2(gb(used)),
                        "evicting LRU model due to memory pressure"
                    );
                    evicted += 1;
                }
                None => break,
            }
        }
        evicted
    }

    /// Evicts the least recently used ready model, handing its KV bytes back
    /// to the budget and ending its engine loop; returns its id and the bytes
    /// it held, or `None` when no ready model remains.
    pub fn evict_lru_one(&mut self) -> Option<(String, usize)> {
        let id = self
            .slots
            .iter()
            .filter_map(|(id, s)| match s {
                SlotState::Ready { last_used, .. } => Some((id.clone(), *last_used)),
                _ => None,
            })
            .min_by_key(|(_, lu)| *lu)
            .map(|(id, _)| id)?;
        let (freed, kv_bytes, shutdown) = match self.slots.get(&id) {
            Some(SlotState::Ready {
                weights_size_bytes,
                kv_cache_bytes,
                shutdown,
                ..
            }) => (
                *weights_size_bytes + *kv_cache_bytes,
                *kv_cache_bytes,
                Some(Arc::clone(shutdown)),
            ),
            _ => (0, 0, None),
        };
        self.kv_budget.release(kv_bytes);
        self.slots.remove(&id);
        if let Some(s) = shutdown {
            s.store(true, Ordering::Release);
        }
        Some((id, freed))
    }

    /// Returns a handle to `model_id`, loading the model on demand.
    ///
    /// A `Ready` slot is returned immediately (bumping `last_used` and
    /// applying any per-request keep-alive override); a `Loading` slot
    /// registers the caller as a waiter. Otherwise LRU eviction makes room
    /// for the projected model size and a background load is spawned; load
    /// failures (including "model not found") are delivered through the
    /// returned [`GetResult::Wait`] receiver.
    pub fn get_or_load(
        &mut self,
        model_id: &str,
        manager_handle: SharedModelManager,
        keep_alive_override: Option<Duration>,
    ) -> GetResult {
        let model_path = match crate::models::loader::resolve_model_path(&self.models_dir, model_id)
        {
            Some(p) => p,
            None => {
                let (tx, rx) = oneshot::channel();
                let _ = tx.send(Err(LoadFailure {
                    message: format!("model '{}' not found in models directory", model_id),
                    kind: LoadFailureKind::NotFound,
                }));
                return GetResult::Wait(rx);
            }
        };

        if let Some(slot) = self.slots.get_mut(model_id) {
            match slot {
                SlotState::Ready {
                    request_tx,
                    tokenizer,
                    max_seq_len,
                    kv_capacity_tokens,
                    last_used,
                    effective_keep_alive,
                    ..
                } => {
                    *last_used = Instant::now();
                    if let Some(override_ka) = keep_alive_override {
                        *effective_keep_alive = override_ka;
                    }
                    return GetResult::Ready(ReadyHandle {
                        request_tx: request_tx.clone(),
                        tokenizer: Arc::clone(tokenizer),
                        max_seq_len: *max_seq_len,
                        kv_capacity_tokens: *kv_capacity_tokens,
                    });
                }
                SlotState::Loading { waiters } => {
                    let (tx, rx) = oneshot::channel();
                    waiters.push(tx);
                    return GetResult::Wait(rx);
                }
            }
        }

        let needed_bytes = self.projected_size_bytes(model_id, &model_path);
        self.evict_lru_for_bytes(needed_bytes);

        let effective_keep_alive = keep_alive_override.unwrap_or(self.keep_alive);

        let (tx, rx) = oneshot::channel();
        self.slots.insert(
            model_id.to_string(),
            SlotState::Loading { waiters: vec![tx] },
        );

        let draft_model = self.draft_model.as_ref().and_then(|name| {
            loader::resolve_model_path(&self.models_dir, name).map(|p| (p, name.clone()))
        });

        spawn_load(SpawnLoadParams {
            model_id: model_id.to_string(),
            model_path,
            manager: manager_handle,
            effective_keep_alive,
            cuda_devices: self.cuda_devices.clone(),
            max_context_len: self.max_context_len,
            kv_budget: Arc::clone(&self.kv_budget),
            kv_quant: self.kv_quant,
            qjl_quantization: self.qjl_quantization,
            require_gpu: self.require_gpu,
            max_num_seqs: self.max_num_seqs,
            max_queued_requests: self.max_queued_requests,
            expert_stream_mb: self.expert_stream_mb,
            memory_budget_bytes: self.memory_budget_bytes,
            draft_model,
        });

        GetResult::Wait(rx)
    }

    /// Evicts every `Ready` model idle for longer than its effective
    /// keep-alive, releasing its KV budget and signalling its engine loop to
    /// shut down.
    pub fn evict_expired(&mut self) {
        let now = Instant::now();
        let expired: Vec<String> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| match slot {
                SlotState::Ready {
                    last_used,
                    effective_keep_alive,
                    ..
                } if now.duration_since(*last_used) > *effective_keep_alive => Some(id.clone()),
                _ => None,
            })
            .collect();

        for id in &expired {
            let (kv_bytes, shutdown) = match self.slots.get(id) {
                Some(SlotState::Ready {
                    kv_cache_bytes,
                    shutdown,
                    ..
                }) => (*kv_cache_bytes, Some(Arc::clone(shutdown))),
                _ => (0, None),
            };
            tracing::info!(model_id = %id, "evicting idle model (keep-alive expired)");
            self.kv_budget.release(kv_bytes);
            self.slots.remove(id);
            if let Some(s) = shutdown {
                s.store(true, Ordering::Release);
            }
        }
    }

    #[cfg(test)]
    pub fn insert_ready_with_size_for_tests(
        &mut self,
        model_id: &str,
        handle: ReadyHandle,
        weights_bytes: usize,
        kv_bytes: usize,
    ) {
        self.slots.insert(
            model_id.to_string(),
            SlotState::Ready {
                request_tx: handle.request_tx,
                tokenizer: handle.tokenizer,
                max_seq_len: handle.max_seq_len,
                kv_capacity_tokens: handle.kv_capacity_tokens,
                architecture: "TestArchitecture".to_string(),
                vocab_size: 0,
                num_layers: 0,
                last_used: Instant::now(),
                effective_keep_alive: self.keep_alive,
                weights_size_bytes: weights_bytes,
                kv_cache_bytes: kv_bytes,
                shutdown: Arc::new(AtomicBool::new(false)),
            },
        );
    }

    #[cfg(test)]
    pub fn insert_aged_slot_for_tests(
        &mut self,
        model_id: &str,
        handle: ReadyHandle,
        age: Duration,
        shutdown: Arc<AtomicBool>,
    ) {
        self.slots.insert(
            model_id.to_string(),
            SlotState::Ready {
                request_tx: handle.request_tx,
                tokenizer: handle.tokenizer,
                max_seq_len: handle.max_seq_len,
                kv_capacity_tokens: handle.kv_capacity_tokens,
                architecture: "TestArchitecture".to_string(),
                vocab_size: 0,
                num_layers: 0,
                last_used: Instant::now() - age,
                effective_keep_alive: self.keep_alive,
                weights_size_bytes: 0,
                kv_cache_bytes: 0,
                shutdown,
            },
        );
    }

    /// Installs a `Ready` slot and returns the shutdown flag it was given,
    /// which is what identifies the slot to its [`EngineSlotGuard`].
    #[cfg(test)]
    pub fn insert_ready_for_tests(
        &mut self,
        model_id: &str,
        handle: ReadyHandle,
    ) -> Arc<AtomicBool> {
        let shutdown = Arc::new(AtomicBool::new(false));
        self.slots.insert(
            model_id.to_string(),
            SlotState::Ready {
                request_tx: handle.request_tx,
                tokenizer: handle.tokenizer,
                max_seq_len: handle.max_seq_len,
                kv_capacity_tokens: handle.kv_capacity_tokens,
                architecture: "TestArchitecture".to_string(),
                vocab_size: 0,
                num_layers: 0,
                last_used: Instant::now(),
                effective_keep_alive: self.keep_alive,
                weights_size_bytes: 0,
                kv_cache_bytes: 0,
                shutdown: Arc::clone(&shutdown),
            },
        );
        shutdown
    }

    /// Upserts a model's registry entry with its measured sizes and persists
    /// the registry to disk.
    pub fn update_registry(
        &mut self,
        model_id: &str,
        architecture: &str,
        vocab_size: usize,
        num_layers: usize,
        size_bytes: usize,
        kv_cache_bytes: usize,
    ) {
        let entry = self.registry.entry(model_id.to_string()).or_default();
        entry.architecture = architecture.to_string();
        entry.vocab_size = vocab_size;
        entry.num_layers = num_layers;
        entry.size_bytes = size_bytes;
        entry.kv_cache_bytes = kv_cache_bytes;
        entry.last_used_secs = now_unix_secs();
        save_registry(&self.models_dir, &self.registry);
    }
}

/// Everything a completed load hands back to the manager task that installs
/// the `Ready` slot.
struct LoadResult {
    request_tx: tokio_mpsc::Sender<IncomingRequest>,
    tokenizer: Arc<Tokenizer>,
    max_seq_len: usize,
    kv_capacity_tokens: usize,
    architecture: String,
    vocab_size: usize,
    num_layers: usize,
    weights_size_bytes: usize,
    kv_cache_bytes: usize,
    shutdown: Arc<AtomicBool>,
}

/// Arguments for [`spawn_load`]: the model's identity and path, the shared
/// manager to install the result into, and a snapshot of the load-time
/// configuration. `draft_model` is the optional speculative-decoding draft
/// as `(resolved_path, id)`.
struct SpawnLoadParams {
    model_id: String,
    model_path: PathBuf,
    manager: SharedModelManager,
    effective_keep_alive: Duration,
    cuda_devices: Vec<usize>,
    max_context_len: Option<usize>,
    kv_budget: SharedGlobalKvBudget,
    kv_quant: KvQuantMode,
    qjl_quantization: bool,
    require_gpu: bool,
    max_num_seqs: Option<usize>,
    max_queued_requests: usize,
    draft_model: Option<(PathBuf, String)>,
    expert_stream_mb: Option<usize>,
    memory_budget_bytes: Option<usize>,
}

/// Tokens of the prefill that closes the warm-up: a full chunk of the
/// recurrent scans and more rows than any GEMM threshold.
const FULL_WARMUP_TOKENS: usize = 64;

/// Runs the forwards a request will run, under the phases the engine states
/// for them, before the model is marked Ready: two prompts prefilled
/// together, one of them decoded alone, both decoded together, then a
/// prefill of [`FULL_WARMUP_TOKENS`] on a fresh cache. Each compiles the
/// pipelines its phase selects (the TensorOps GEMM and the attention of a
/// prefill, the one-row and the batched gemv of a decode), which would
/// otherwise be compiled inside the first request that reaches them. The
/// full prefill MUST be last: a Metal candle bug emits NaN logits on the
/// first `call_sdpa_full` after a `call_sdpa_vector` call without an
/// intervening full.
pub(crate) fn warm_up_model(model: &dyn BatchModel) {
    fn step(
        model: &dyn BatchModel,
        phase: Phase,
        tokens: Vec<u32>,
        positions: Vec<u32>,
        caches: &mut [&mut [PagedKvCache]],
        counts: &[usize],
        what: &str,
    ) {
        let t = tokens.len();
        let device = model.device();
        let run = || -> candle_core::Result<()> {
            let input = Tensor::from_vec(tokens, (1, t), device)?;
            let position_ids = Tensor::from_vec(positions, (t,), device)?;
            with_phase(phase, || {
                model.forward_batch(&input, &position_ids, caches, counts)
            })?;
            if phase == Phase::Prefill {
                crate::common::block::flush_caches(caches)?;
            }
            Ok(())
        };
        if let Err(e) = run() {
            tracing::warn!(error = %e, "warmup {what} failed (non-fatal)");
        }
    }

    let device = model.device();
    let allocators = model.allocators();

    let lock = crate::gpu_lock::gpu_lock_for(device);
    let _gpu = lock.acquire();

    let fresh = || -> Vec<PagedKvCache> {
        allocators
            .iter()
            .map(|a| PagedKvCache::new(std::sync::Arc::clone(a)))
            .collect()
    };
    let (mut first, mut second) = (fresh(), fresh());

    let prompt: Vec<u32> = (1..=8).collect();
    let prompt_positions: Vec<u32> = (0..8).collect();
    step(
        model,
        Phase::Prefill,
        [prompt.clone(), prompt].concat(),
        [prompt_positions.clone(), prompt_positions].concat(),
        &mut [first.as_mut_slice(), second.as_mut_slice()],
        &[8, 8],
        "prefill of two prompts",
    );
    step(
        model,
        Phase::Decode,
        vec![1],
        vec![8],
        &mut [first.as_mut_slice()],
        &[1],
        "decode of one sequence",
    );
    step(
        model,
        Phase::Decode,
        vec![1, 1],
        vec![9, 8],
        &mut [first.as_mut_slice(), second.as_mut_slice()],
        &[1, 1],
        "decode of two sequences",
    );
    for cache in first.iter_mut().chain(second.iter_mut()) {
        cache.clear();
    }

    step(
        model,
        Phase::Prefill,
        (1..=FULL_WARMUP_TOKENS as u32).collect(),
        (0..FULL_WARMUP_TOKENS as u32).collect(),
        &mut [first.as_mut_slice()],
        &[FULL_WARMUP_TOKENS],
        "full prefill",
    );
    for cache in &mut first {
        cache.clear();
    }

    #[cfg(feature = "metal")]
    if let candle_core::Device::Metal(dev) = device {
        dev.wait_until_completed().ok();
    }
}

/// Removes a model's slot if its engine-loop thread dies without going
/// through eviction (a panic in the engine or a kernel).
///
/// Lives on the engine thread for the whole life of [`engine_loop`] and runs
/// on drop, unwinding included. Normal teardown paths (keep-alive expiry,
/// LRU eviction, over-budget unload) remove the slot before the loop exits,
/// so the drop-time check, "is this exact engine's slot still registered",
/// fails and the guard does nothing; the slot is recognised by its shutdown
/// flag, which every spawn allocates afresh, so the guard never touches a
/// reloaded successor slot. When the check passes the slot is stale: it is
/// removed and its KV budget released, so the next request reloads the model
/// instead of getting 503 forever.
///
/// The guard deliberately holds no `Sender` of the request channel. An idle
/// engine loop parks in `blocking_recv`, which returns only when a request
/// arrives or every `Sender` is gone, and eviction sends nothing: removing
/// the slot drops the slot's `Sender`, and once the last in-flight
/// [`ReadyHandle`] is dropped the channel closes and the loop exits. A
/// `Sender` kept here would hold the channel open and leave the evicted
/// engine, its weights and its KV pool resident for good.
struct EngineSlotGuard {
    manager: SharedModelManager,
    model_id: String,
    shutdown: Arc<AtomicBool>,
}

impl Drop for EngineSlotGuard {
    fn drop(&mut self) {
        let panicked = std::thread::panicking();
        let mut mgr = self.manager.blocking_lock();
        let stale = matches!(
            mgr.slots.get(&self.model_id),
            Some(SlotState::Ready { shutdown, .. }) if Arc::ptr_eq(shutdown, &self.shutdown)
        );
        if !stale {
            return;
        }
        if let Some(SlotState::Ready { kv_cache_bytes, .. }) = mgr.slots.remove(&self.model_id) {
            mgr.kv_budget.release(kv_cache_bytes);
        }
        if panicked {
            tracing::error!(
                model_id = %self.model_id,
                "engine loop panicked; slot removed so the next request reloads the model"
            );
        } else {
            tracing::warn!(
                model_id = %self.model_id,
                "engine loop exited with its slot still registered; slot removed"
            );
        }
    }
}

/// Spawns the two halves of a model load.
///
/// A dedicated OS thread loads the tokenizer and weights, warms up the model
/// ([`warm_up_model`]), optionally loads the speculative draft on the same
/// device (sharing the KV budget; a load failure or vocab mismatch disables
/// speculation instead of failing the load), and then runs the engine loop
/// until shutdown; load and warmup are traced under a standalone
/// `model.load` root span since the thread is decoupled from the triggering
/// request. A companion tokio task awaits the result, installs the `Ready`
/// slot, updates the registry, notifies waiters, and unloads the model again
/// if its real size exceeds the memory budget.
fn spawn_load(params: SpawnLoadParams) {
    let SpawnLoadParams {
        model_id,
        model_path,
        manager,
        effective_keep_alive,
        cuda_devices,
        max_context_len,
        kv_budget,
        kv_quant,
        qjl_quantization,
        require_gpu,
        max_num_seqs,
        max_queued_requests,
        draft_model,
        expert_stream_mb,
        memory_budget_bytes,
    } = params;

    let (result_tx, result_rx) = oneshot::channel::<Result<LoadResult, LoadFailure>>();

    let manager_thread = Arc::clone(&manager);
    let model_id_thread = model_id.clone();
    let model_path_thread = model_path.clone();
    let cuda_devices_thread = cuda_devices;
    let require_gpu_thread = require_gpu;
    std::thread::spawn(move || {
        let model_dir = model_path_thread.to_string_lossy().to_string();

        let load_span = tracing::info_span!(
            "model.load",
            model_id = %model_id_thread,
            weights_gb = tracing::field::Empty,
            kv_cache_gb = tracing::field::Empty,
            num_layers = tracing::field::Empty,
            warmup_s = tracing::field::Empty,
        );
        let load_guard = load_span.enter();

        let tokenizer = match Tokenizer::from_dir(&model_dir) {
            Ok(t) => Arc::new(t),
            Err(e) => {
                let _ = result_tx.send(Err(LoadFailure::other(format!(
                    "Failed to load tokenizer: {e:#}"
                ))));
                return;
            }
        };

        let cuda_idx = cuda_devices_thread.first().copied().unwrap_or(0);
        let device = match loader::select_device_at(cuda_idx, require_gpu_thread) {
            Ok(d) => d,
            Err(e) => {
                let _ = result_tx.send(Err(LoadFailure::other(format!(
                    "Failed to select device: {e:#}"
                ))));
                return;
            }
        };

        tracing::info!(model_id = %model_id_thread, "loading model");
        let load_max_num_sequences: usize = max_num_seqs.unwrap_or(8);

        // A configured draft shares the GlobalKvBudget; acquire() is first-come, so
        // reserve half for the draft or the target takes 100% and the draft load
        // fails (spec silently off). Draft per-block KV cost <= target's, so its
        // half always holds >= the target's sequence capacity (no runtime starve).
        let draft_kv_reservation = draft_model
            .is_some()
            .then(|| kv_budget.acquire(kv_budget.available_bytes() / 2));

        // Resident idle models may hold the whole KV budget while the memory
        // budget still has room; the pool then fails its floor, and an idle
        // model gives way as it would under memory pressure.
        let manager_for_room = Arc::clone(&manager_thread);
        let loaded = loop {
            match loader::load_batch_model(
                &model_dir,
                &model_id_thread,
                &device,
                loader::LoadBatchOptions {
                    max_context_len,
                    max_num_sequences: load_max_num_sequences,
                    kv_budget: &kv_budget,
                    kv_quant,
                    qjl_quantization,
                    expert_stream_mb,
                    memory_budget_bytes,
                },
            ) {
                Ok(m) => break m,
                Err(e) => {
                    let exhausted = e
                        .chain()
                        .any(|c| c.downcast_ref::<loader::KvBudgetExhausted>().is_some());
                    if exhausted
                        && let Some((id, freed)) = manager_for_room.blocking_lock().evict_lru_one()
                    {
                        tracing::warn!(
                            model_id = %id,
                            evicted_gb = round_2(gb(freed)),
                            loading = %model_id_thread,
                            "evicting LRU model to free KV budget"
                        );
                        continue;
                    }
                    if let Some(reserved) = draft_kv_reservation {
                        kv_budget.release(reserved);
                    }
                    let _ = result_tx.send(Err(LoadFailure::from_load_error(&e)));
                    return;
                }
            }
        };

        let loader::LoadedModel {
            model: batch_model,
            weights_bytes: weights_size_bytes,
            context_len: max_context_len,
            dtype: model_dtype,
        } = loaded;
        let max_seq_len = max_context_len;
        let vocab_size = batch_model.vocab_size();
        let num_layers = batch_model.num_layers();
        let kv_cache_bytes = batch_model.kv_cache_bytes();

        let config_path = model_path_thread.join("config.json");
        let architecture = std::fs::read_to_string(&config_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .and_then(|v| v["architectures"][0].as_str().map(|s| s.to_string()))
            .unwrap_or_else(|| {
                if loader::is_gguf_model(&model_dir) {
                    "GGUF".to_string()
                } else {
                    "Unknown".to_string()
                }
            });

        let total_bytes = weights_size_bytes + kv_cache_bytes;
        tracing::info!(
            model_id = %model_id_thread,
            vocab_size,
            max_seq_len,
            num_layers,
            weights_gb = round_2(gb(weights_size_bytes)),
            kv_cache_gb = round_2(gb(kv_cache_bytes)),
            total_gb = round_2(gb(total_bytes)),
            precision_profile = match (&device, model_dtype) {
                (candle_core::Device::Cpu, _) => "F32/CPU",
                (_, candle_core::DType::F32) => "F32/GPU",
                _ => "BF16/GPU",
            },
            "model loaded"
        );
        load_span.record("weights_gb", round_2(gb(weights_size_bytes)));
        load_span.record("kv_cache_gb", round_2(gb(kv_cache_bytes)));
        load_span.record("num_layers", num_layers);

        tracing::info!(model_id = %model_id_thread, "warming up model");
        let t_warmup = std::time::Instant::now();
        warm_up_model(batch_model.as_ref());
        let warmup_s = round_1(t_warmup.elapsed().as_secs_f64());
        tracing::info!(model_id = %model_id_thread, warmup_s, "model ready");
        load_span.record("warmup_s", warmup_s);
        drop(load_guard);
        drop(load_span);

        let block_size = if batch_model.allocators().is_empty() {
            crate::common::paged::DEFAULT_BLOCK_SIZE
        } else {
            batch_model.allocators()[0].lock().unwrap().block_size()
        };
        let total_blocks = if batch_model.allocators().is_empty() {
            0
        } else {
            batch_model.allocators()[0].lock().unwrap().num_total()
        };
        let blocks_per_seq = max_context_len.div_ceil(block_size).max(1);
        let dynamic_max = (total_blocks / blocks_per_seq).clamp(1, 256);
        let scheduler_max_seqs = match max_num_seqs {
            Some(n) => {
                let capped = n.min(dynamic_max);
                if capped < n {
                    tracing::warn!(
                        model_id = %model_id_thread,
                        requested = n,
                        capacity = dynamic_max,
                        "max-num-seqs capped by available KV blocks"
                    );
                }
                capped
            }
            None => {
                tracing::info!(
                    model_id = %model_id_thread,
                    max_num_seqs = dynamic_max,
                    "max concurrent sequences computed from KV block capacity"
                );
                dynamic_max
            }
        };

        let (request_tx, request_rx) = tokio_mpsc::channel(max_queued_requests);
        let shutdown = Arc::new(AtomicBool::new(false));

        let result = LoadResult {
            request_tx,
            tokenizer: Arc::clone(&tokenizer),
            max_seq_len,
            kv_capacity_tokens: total_blocks * block_size,
            architecture,
            vocab_size,
            num_layers,
            weights_size_bytes,
            kv_cache_bytes,
            shutdown: Arc::clone(&shutdown),
        };
        let _ = result_tx.send(Ok(result));

        let config = SchedulerConfig {
            max_num_sequences: scheduler_max_seqs,
            max_tokens_per_step: 4096,
        };
        let extra_stop_ids = tokenizer.stop_token_ids();
        let extra_stop_sequences = tokenizer.stop_token_sequences();

        // Release the reservation so the draft can acquire its half of the budget.
        if let Some(reserved) = draft_kv_reservation {
            kv_budget.release(reserved);
        }

        let draft = draft_model.as_ref().and_then(|(draft_path, draft_id)| {
            let draft_dir = draft_path.to_string_lossy().to_string();
            match loader::load_batch_model(
                &draft_dir,
                draft_id,
                &device,
                loader::LoadBatchOptions {
                    max_context_len: Some(max_context_len),
                    max_num_sequences: load_max_num_sequences,
                    kv_budget: &kv_budget,
                    kv_quant,
                    qjl_quantization,
                    expert_stream_mb: None,
                    memory_budget_bytes,
                },
            ) {
                Ok(d) if d.model.vocab_size() == vocab_size => {
                    tracing::info!(model_id = %model_id_thread, draft = %draft_id, "speculative draft model loaded");
                    Some(d.model)
                }
                Ok(d) => {
                    tracing::warn!(
                        model_id = %model_id_thread, draft = %draft_id,
                        draft_vocab = d.model.vocab_size(), target_vocab = vocab_size,
                        "draft vocab mismatch; speculative decoding disabled for this model"
                    );
                    None
                }
                Err(e) => {
                    tracing::warn!(model_id = %model_id_thread, draft = %draft_id, error = %e, "failed to load draft model; speculative decoding disabled");
                    None
                }
            }
        });

        let mut engine = Engine::new_with_stop_controls(
            batch_model,
            config,
            &extra_stop_ids,
            &extra_stop_sequences,
        );
        if let Some(d) = draft {
            engine = engine.with_draft_model(d);
        }
        let _slot_guard = EngineSlotGuard {
            manager: manager_thread,
            model_id: model_id_thread.clone(),
            shutdown: Arc::clone(&shutdown),
        };
        engine_loop(engine, tokenizer, request_rx, shutdown, model_id_thread);
    });

    tokio::spawn(async move {
        match result_rx.await {
            Ok(Ok(result)) if result.request_tx.is_closed() => {
                let mut mgr = manager.lock().await;
                let slot = mgr.slots.remove(&model_id);
                let waiters = match slot {
                    Some(SlotState::Loading { waiters }) => waiters,
                    _ => Vec::new(),
                };
                mgr.kv_budget.release(result.kv_cache_bytes);
                drop(mgr);

                let err =
                    LoadFailure::other(format!("Model '{}' engine died during startup", model_id));
                tracing::error!(model_id = %model_id, error = %err, "engine loop died before its slot was installed");
                for waiter in waiters {
                    let _ = waiter.send(Err(err.clone()));
                }
            }
            Ok(Ok(result)) => {
                let mut mgr = manager.lock().await;
                let slot = mgr.slots.remove(&model_id);
                let waiters = match slot {
                    Some(SlotState::Loading { waiters }) => waiters,
                    _ => Vec::new(),
                };

                let handle = ReadyHandle {
                    request_tx: result.request_tx.clone(),
                    tokenizer: Arc::clone(&result.tokenizer),
                    max_seq_len: result.max_seq_len,
                    kv_capacity_tokens: result.kv_capacity_tokens,
                };

                mgr.update_registry(
                    &model_id,
                    &result.architecture,
                    result.vocab_size,
                    result.num_layers,
                    result.weights_size_bytes,
                    result.kv_cache_bytes,
                );

                mgr.slots.insert(
                    model_id.clone(),
                    SlotState::Ready {
                        request_tx: result.request_tx,
                        tokenizer: result.tokenizer,
                        max_seq_len: result.max_seq_len,
                        kv_capacity_tokens: result.kv_capacity_tokens,
                        architecture: result.architecture,
                        vocab_size: result.vocab_size,
                        num_layers: result.num_layers,
                        last_used: Instant::now(),
                        effective_keep_alive,
                        weights_size_bytes: result.weights_size_bytes,
                        kv_cache_bytes: result.kv_cache_bytes,
                        shutdown: result.shutdown,
                    },
                );

                if let Some(budget) = mgr.memory_budget_bytes {
                    let total = mgr.total_loaded_bytes();
                    if total > budget {
                        let model_bytes = result.weights_size_bytes + result.kv_cache_bytes;
                        tracing::warn!(
                            model_id = %model_id,
                            used_gb = round_2(gb(total)),
                            budget_gb = round_2(gb(budget)),
                            model_gb = round_2(gb(model_bytes)),
                            "post-load memory budget exceeded, unloading model"
                        );
                        let (kv_bytes, shutdown) = match mgr.slots.get(&model_id) {
                            Some(SlotState::Ready {
                                kv_cache_bytes,
                                shutdown,
                                ..
                            }) => (*kv_cache_bytes, Some(Arc::clone(shutdown))),
                            _ => (0, None),
                        };
                        mgr.kv_budget.release(kv_bytes);
                        mgr.slots.remove(&model_id);
                        drop(mgr);
                        if let Some(s) = shutdown {
                            s.store(true, Ordering::Release);
                        }
                        let err = LoadFailure {
                            message: format!(
                                "model '{}' ({:.2} GB) exceeds memory budget ({:.2} GB): \
                                 use --memory-budget to increase the limit or --max-context-len \
                                 to reduce KV cache size",
                                model_id,
                                model_bytes as f64 / 1_073_741_824.0,
                                budget as f64 / 1_073_741_824.0,
                            ),
                            kind: LoadFailureKind::Memory,
                        };
                        tracing::error!(model_id = %model_id, error = %err, "loaded model exceeds memory budget");
                        for waiter in waiters {
                            let _ = waiter.send(Err(err.clone()));
                        }
                        return;
                    }
                }

                drop(mgr);

                for waiter in waiters {
                    let _ = waiter.send(Ok(handle.clone()));
                }
            }
            Ok(Err(err)) => {
                let mut mgr = manager.lock().await;
                let slot = mgr.slots.remove(&model_id);
                let waiters = match slot {
                    Some(SlotState::Loading { waiters }) => waiters,
                    _ => Vec::new(),
                };
                drop(mgr);

                tracing::error!(model_id = %model_id, error = %err, "failed to load model");
                for waiter in waiters {
                    let _ = waiter.send(Err(err.clone()));
                }
            }
            Err(_) => {
                let mut mgr = manager.lock().await;
                let slot = mgr.slots.remove(&model_id);
                let waiters = match slot {
                    Some(SlotState::Loading { waiters }) => waiters,
                    _ => Vec::new(),
                };
                drop(mgr);

                let err =
                    LoadFailure::other(format!("Model '{}' loader thread panicked", model_id));
                tracing::error!(model_id = %model_id, error = %err, "model loader thread panicked");
                for waiter in waiters {
                    let _ = waiter.send(Err(err.clone()));
                }
            }
        }
    });
}

/// Background task that runs [`ModelManager::evict_expired`] every 30
/// seconds.
pub fn spawn_eviction_task(manager: SharedModelManager) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(30));
        loop {
            interval.tick().await;
            let mut mgr = manager.lock().await;
            mgr.evict_expired();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Contract: a load refused for memory, by the KV budget or by the
    /// streamed-expert envelope, is reported as a memory failure, so the
    /// request gets a retryable status; any other load error is not.
    #[test]
    fn a_load_refused_for_memory_is_reported_as_such() {
        let budget = anyhow::Error::new(loader::KvBudgetExhausted {
            needed_bytes: 1 << 30,
            available_bytes: 1 << 29,
        })
        .context("Failed to allocate the KV pool");
        assert_eq!(
            LoadFailure::from_load_error(&budget).kind,
            LoadFailureKind::Memory
        );
        let envelope = anyhow::Error::new(loader::MemoryEnvelopeRefused {
            needed_bytes: 8 << 30,
            usable_bytes: 4 << 30,
            available_bytes: 9 << 30,
        });
        let failure = LoadFailure::from_load_error(&envelope);
        assert_eq!(failure.kind, LoadFailureKind::Memory);
        assert!(
            failure.message.contains("detected envelope"),
            "{}",
            failure.message
        );
        let other = anyhow::anyhow!("config.json: missing field `architectures`");
        assert_eq!(
            LoadFailure::from_load_error(&other).kind,
            LoadFailureKind::Other
        );
    }
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    fn build_test_manager(
        tmp: &tempfile::TempDir,
        keep_alive: Duration,
        budget: Option<usize>,
    ) -> ModelManager {
        ModelManager::new(ModelManagerConfig {
            models_dir: tmp.path().to_path_buf(),
            keep_alive,
            memory_budget_bytes: budget,
            cuda_devices: vec![],
            max_context_len: Some(512),
            kv_quant: crate::common::kv_quant::KvQuantMode::Off,
            qjl_quantization: false,
            require_gpu: false,
            max_num_seqs: None,
            max_queued_requests: 200,
            draft_model: None,
            expert_stream_mb: None,
        })
    }

    fn build_dummy_handle() -> ReadyHandle {
        let tmp = tempfile::tempdir().unwrap();
        let model = WordLevel::builder()
            .vocab([("[UNK]".to_string(), 0u32)].into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut inner = tokenizers::Tokenizer::new(model);
        inner.with_pre_tokenizer(Some(Whitespace {}));
        inner
            .save(tmp.path().join("tokenizer.json"), false)
            .unwrap();
        std::fs::write(tmp.path().join("tokenizer_config.json"), "{}").unwrap();
        let tok =
            Arc::new(crate::tokenizer::Tokenizer::from_dir(tmp.path().to_str().unwrap()).unwrap());
        let (tx, _rx) = tokio_mpsc::channel(200);
        ReadyHandle {
            request_tx: tx,
            tokenizer: tok,
            max_seq_len: 1024,
            kv_capacity_tokens: 1024,
        }
    }

    #[test]
    fn registry_save_load_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let mut reg = BTreeMap::new();
        reg.insert(
            "model-a".to_string(),
            RegistryEntry {
                architecture: "TestArch".to_string(),
                vocab_size: 32000,
                num_layers: 32,
                size_bytes: 100,
                kv_cache_bytes: 50,
                last_used_secs: 12345,
            },
        );
        save_registry(tmp.path(), &reg);
        let loaded = load_registry(tmp.path());
        assert_eq!(loaded["model-a"].architecture, "TestArch");
        assert_eq!(loaded["model-a"].vocab_size, 32000);
        assert_eq!(loaded["model-a"].size_bytes, 100);
    }

    #[test]
    fn registry_keys_are_serialized_in_alphabetical_order() {
        let tmp = tempfile::tempdir().unwrap();
        let mut reg = BTreeMap::new();
        reg.insert("z-model".to_string(), RegistryEntry::default());
        reg.insert("a-model".to_string(), RegistryEntry::default());
        reg.insert("m-model".to_string(), RegistryEntry::default());
        save_registry(tmp.path(), &reg);
        let content = std::fs::read_to_string(registry_path(tmp.path())).unwrap();
        let a = content.find("a-model").unwrap();
        let m = content.find("m-model").unwrap();
        let z = content.find("z-model").unwrap();
        assert!(
            a < m && m < z,
            "registry keys must appear in alphabetical order"
        );
    }

    #[test]
    fn new_prunes_stale_registry_entry() {
        let tmp = tempfile::tempdir().unwrap();
        let mut reg = BTreeMap::new();
        reg.insert("ghost-model".to_string(), RegistryEntry::default());
        save_registry(tmp.path(), &reg);

        let mgr = build_test_manager(&tmp, Duration::from_secs(60), None);
        assert!(
            !mgr.registry.contains_key("ghost-model"),
            "stale registry entry should be pruned on startup"
        );
    }

    #[test]
    fn update_registry_upserts_and_persists_entry() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), None);

        mgr.update_registry(
            "my-model",
            "LlamaForCausalLM",
            32000,
            32,
            1_000_000,
            500_000,
        );

        let entry = mgr.registry.get("my-model").expect("entry must exist");
        assert_eq!(entry.architecture, "LlamaForCausalLM");
        assert_eq!(entry.vocab_size, 32000);
        assert_eq!(entry.size_bytes, 1_000_000);

        let on_disk = load_registry(tmp.path());
        assert!(
            on_disk.contains_key("my-model"),
            "entry must be written to disk"
        );
    }

    #[test]
    fn discovery_cache_serves_repeated_reads_without_rescan() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), None);

        let (_, _) = mgr.discovered_with_registry();
        let age_after_first = mgr.discovery_cache_age().expect("cache must be populated");

        std::thread::sleep(Duration::from_millis(20));
        let (_, _) = mgr.discovered_with_registry();
        let age_after_second = mgr.discovery_cache_age().expect("cache still populated");
        assert!(
            age_after_second >= age_after_first,
            "cached entry should not be refreshed within TTL: first={age_after_first:?} second={age_after_second:?}"
        );

        mgr.invalidate_discovery_cache();
        assert!(mgr.discovery_cache_age().is_none());
        let (_, _) = mgr.discovered_with_registry();
        assert!(
            mgr.discovery_cache_age().is_some(),
            "cache must be re-populated after invalidation"
        );
    }

    #[test]
    fn discovery_cache_snapshot_is_consistent_with_registry() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), None);

        mgr.update_registry("registered", "LlamaForCausalLM", 32000, 32, 1_000, 500);
        let (_, registry) = mgr.discovered_with_registry();
        assert!(registry.contains_key("registered"));
        assert_eq!(registry["registered"].size_bytes, 1_000);
    }

    #[test]
    fn engine_panic_removes_stale_slot() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = build_test_manager(&tmp, Duration::from_secs(60), None);
        let shared: SharedModelManager = Arc::new(tokio::sync::Mutex::new(mgr));

        let handle = build_dummy_handle();
        let shutdown = shared
            .blocking_lock()
            .insert_ready_for_tests("crashy", handle);

        let guard = EngineSlotGuard {
            manager: Arc::clone(&shared),
            model_id: "crashy".to_string(),
            shutdown,
        };
        let t = std::thread::spawn(move || {
            let _guard = guard;
            panic!("simulated engine panic");
        });
        assert!(t.join().is_err());
        assert!(
            shared.blocking_lock().list_running().is_empty(),
            "a panicked engine must not leave its slot registered"
        );
    }

    #[test]
    fn engine_guard_leaves_replaced_slot_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = build_test_manager(&tmp, Duration::from_secs(60), None);
        let shared: SharedModelManager = Arc::new(tokio::sync::Mutex::new(mgr));

        let replacement = build_dummy_handle();
        shared
            .blocking_lock()
            .insert_ready_for_tests("reloaded", replacement);

        drop(EngineSlotGuard {
            manager: Arc::clone(&shared),
            model_id: "reloaded".to_string(),
            shutdown: Arc::new(AtomicBool::new(false)),
        });
        assert_eq!(
            shared.blocking_lock().list_running().len(),
            1,
            "the guard of a dead engine must not evict the reloaded slot"
        );
    }

    /// Contract: evicting one model takes the least recently used ready one,
    /// returns its KV bytes to the budget, and reports nothing once no ready
    /// model is left, which is what a load that found the KV budget held by
    /// idle residents relies on.
    #[test]
    fn evicting_one_model_frees_the_least_recently_used() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), Some(1_000));
        mgr.kv_budget = Arc::new(GlobalKvBudget::new(1_000));
        mgr.insert_ready_with_size_for_tests("older", build_dummy_handle(), 100, 40);
        mgr.insert_ready_with_size_for_tests("newer", build_dummy_handle(), 100, 60);
        assert_eq!(mgr.kv_budget.acquire(100), 100);
        assert_eq!(mgr.kv_budget.available_bytes(), 900);

        assert_eq!(mgr.evict_lru_one(), Some(("older".to_string(), 140)));
        assert_eq!(
            mgr.kv_budget.available_bytes(),
            940,
            "the older model's KV came back"
        );
        assert_eq!(mgr.list_running().len(), 1);
        assert_eq!(mgr.evict_lru_one(), Some(("newer".to_string(), 160)));
        assert_eq!(mgr.evict_lru_one(), None);
        assert_eq!(mgr.kv_budget.available_bytes(), 1_000);
    }

    #[test]
    fn evict_lru_leaves_small_models_alone_without_a_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), None);
        assert_eq!(mgr.evict_lru_for_bytes(1_000_000), 0);
    }

    /// Contract: with no `--memory-budget` the manager still makes room, using
    /// the share of physical memory models may collectively hold. Before this
    /// a new model that did not fit was refused while older idle models kept
    /// their memory, which is not what an operator expects.
    #[test]
    fn evict_lru_makes_room_without_an_explicit_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), None);
        let share = crate::common::paged::safe_total_commitment_bytes();
        if share == usize::MAX {
            return;
        }

        mgr.insert_ready_with_size_for_tests("idle-model", build_dummy_handle(), share, 0);
        assert_eq!(mgr.list_running().len(), 1);

        let evicted = mgr.evict_lru_for_bytes(share / 2);
        assert_eq!(evicted, 1, "the idle model must be evicted to make room");
        assert!(mgr.list_running().is_empty());
    }

    #[test]
    fn evict_lru_removes_model_when_over_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let budget: usize = 100;
        let mut mgr = build_test_manager(&tmp, Duration::from_secs(60), Some(budget));

        let h = build_dummy_handle();
        mgr.insert_ready_with_size_for_tests("big-model", h, 80, 0);

        let evicted = mgr.evict_lru_for_bytes(50);
        assert_eq!(evicted, 1);
        assert_eq!(
            mgr.list_running().len(),
            0,
            "evicted model must be removed from running"
        );
    }

    #[test]
    fn evict_expired_removes_idle_slot() {
        let tmp = tempfile::tempdir().unwrap();
        let keep_alive = Duration::from_secs(10);
        let mut mgr = build_test_manager(&tmp, keep_alive, None);

        let h = build_dummy_handle();
        mgr.insert_aged_slot_for_tests(
            "old-model",
            h,
            Duration::from_secs(60),
            Arc::new(AtomicBool::new(false)),
        );

        assert_eq!(mgr.list_running().len(), 1);
        mgr.evict_expired();
        assert_eq!(
            mgr.list_running().len(),
            0,
            "slot past keep-alive must be evicted"
        );
    }

    /// Contract: evicting an idle model ends its engine loop, so the weights
    /// and KV pool the loop owns go away with the slot.
    ///
    /// An idle loop is parked in `blocking_recv` and never reads the shutdown
    /// flag; only the request channel closing wakes it. While the guard on the
    /// engine thread held a `Sender` of that channel, every keep-alive or LRU
    /// eviction left the loop parked for good, with the model resident on the
    /// GPU after its KV budget had already been handed back. The slot here
    /// carries a flag of its own rather than the loop's, so the test proves
    /// that dropping the slot closes the channel and that alone ends the loop:
    /// a loop that happened to read the flag before parking would pass for the
    /// wrong reason.
    #[test]
    fn evicting_an_idle_model_ends_its_engine_loop() {
        use crate::engine::Engine;
        use crate::scheduler::SchedulerConfig;
        use crate::server::routes::engine_loop;
        use crate::server::routes::test_support::StubModel;

        let tmp = tempfile::tempdir().unwrap();
        let mgr = build_test_manager(&tmp, Duration::from_secs(10), None);
        let shared: SharedModelManager = Arc::new(tokio::sync::Mutex::new(mgr));

        let (request_tx, request_rx) = tokio_mpsc::channel::<IncomingRequest>(8);
        let shutdown = Arc::new(AtomicBool::new(false));
        let handle = build_dummy_handle();
        let tokenizer = Arc::clone(&handle.tokenizer);

        let (exited_tx, exited_rx) = std::sync::mpsc::channel::<()>();
        let loop_manager = Arc::clone(&shared);
        let loop_shutdown = Arc::clone(&shutdown);
        std::thread::spawn(move || {
            let engine = Engine::new_with_stop_controls(
                Box::new(StubModel::completing(5)),
                SchedulerConfig {
                    max_num_sequences: 4,
                    max_tokens_per_step: 1024,
                },
                &[],
                &[],
            );
            let _slot_guard = EngineSlotGuard {
                manager: loop_manager,
                model_id: "idle".to_string(),
                shutdown: Arc::clone(&loop_shutdown),
            };
            engine_loop(
                engine,
                tokenizer,
                request_rx,
                loop_shutdown,
                "idle".to_string(),
            );
            let _ = exited_tx.send(());
        });

        shared.blocking_lock().insert_aged_slot_for_tests(
            "idle",
            ReadyHandle {
                request_tx,
                tokenizer: handle.tokenizer,
                max_seq_len: handle.max_seq_len,
                kv_capacity_tokens: handle.kv_capacity_tokens,
            },
            Duration::from_secs(60),
            Arc::new(AtomicBool::new(false)),
        );
        shared.blocking_lock().evict_expired();
        assert!(shared.blocking_lock().list_running().is_empty());

        assert!(
            exited_rx.recv_timeout(Duration::from_secs(10)).is_ok(),
            "the evicted engine loop must exit instead of staying parked on its channel"
        );
    }
}
