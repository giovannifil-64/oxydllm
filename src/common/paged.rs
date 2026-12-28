use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::kv_quant::KvQuantizer;
use candle_core::{DType, Device, Result, Tensor};

pub const DEFAULT_BLOCK_SIZE: usize = 16;

pub struct GlobalKvBudget {
    total_bytes: usize,
    allocated_bytes: AtomicUsize,
}

pub type SharedGlobalKvBudget = Arc<GlobalKvBudget>;

impl GlobalKvBudget {
    pub fn new(total_bytes: usize) -> Self {
        Self {
            total_bytes,
            allocated_bytes: AtomicUsize::new(0),
        }
    }

    pub fn acquire(&self, desired_bytes: usize) -> usize {
        loop {
            let current = self.allocated_bytes.load(Ordering::Relaxed);
            let available = self.total_bytes.saturating_sub(current);
            let granted = desired_bytes.min(available);
            match self.allocated_bytes.compare_exchange_weak(
                current,
                current + granted,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return granted,
                Err(_) => continue,
            }
        }
    }

    pub fn release(&self, bytes: usize) {
        self.allocated_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            })
            .ok();
    }

    pub fn available_bytes(&self) -> usize {
        self.total_bytes
            .saturating_sub(self.allocated_bytes.load(Ordering::Relaxed))
    }
}

/// Server-wide ceiling on KV bytes across every loaded model.
///
/// With an explicit `--memory-budget` the figure is that budget; otherwise it
/// is a fraction of *physical* memory. Sizing it from free memory instead,
/// as this used to, made the pool depend on whatever else the machine happened
/// to be doing at startup: measured on a 24 GB M5 the same
/// Phi-3-mini-4k-instruct-Q4 got anywhere from 4.6 GB to 10 GB of KV across
/// runs, and the 10 GB grant pushed the machine into swap, costing an eightfold
/// throughput drop (45.8 to 5.9 tok/s) and corrupt output. Physical memory does
/// not move, so the same machine now sizes the same way every time and
/// benchmarks are comparable across runs.
///
/// This is only the cross-model ceiling. A single model's share is additionally
/// capped against its own weights by [`safe_model_kv_ceiling`], since the
/// weights and the KV pool come out of the same memory.
///
/// A CUDA build asks the card whatever `is_cpu` says: the server derives the
/// flag from `--devices`, which is empty when the card is picked by default.
pub fn detect_system_kv_budget(memory_budget_bytes: Option<usize>, is_cpu: bool) -> usize {
    if (!is_cpu || cfg!(feature = "cuda"))
        && let Some(budget) = device_working_set_bytes()
    {
        let room = match available_memory_bytes() {
            Some(free) => budget.min(free),
            None => budget,
        };
        return match memory_budget_bytes {
            Some(b) => b.min(room),
            None => room,
        };
    }
    let physical = detect_system_memory_bytes().unwrap_or(8 * 1024 * 1024 * 1024);
    let base = match memory_budget_bytes {
        Some(b) => b.min(physical),
        None => physical,
    };
    let kv_fraction: f64 = if is_cpu { 0.65 } else { 0.55 };
    let headroom: usize = 512 * 1024 * 1024;
    ((base as f64 * kv_fraction) as usize).saturating_sub(headroom)
}

/// Where a model's first attempt at a KV pool starts, as a share of physical
/// memory.
///
/// This is a starting point, not a guarantee. Correctness comes from the
/// loader checking that the weights survived the allocation and halving the
/// pool until they do, so a value that is too generous costs one extra load
/// attempt rather than the silent output corruption it used to. It is kept
/// near the measured-good band anyway, since paying for a retry on every
/// startup would be its own kind of wrong.
///
/// Largest share of physical memory one model's KV pool may occupy on its own.
///
/// Bounds the pool for models light enough that [`KV_TOTAL_FRACTION`] leaves
/// them room: on a 24 GB M5, Phi-3-mini-4k-instruct-Q4 decodes at 41 to
/// 46 tok/s with a 3 to 6 GB pool and degenerates to 5 tok/s with byte-ramp
/// output at 9 GB, so the pool alone needs a ceiling even when the weights are
/// small. The sequence count is not the variable: eight sequences over a 2048
/// context share the good 6 GB pool and stay correct.
///
/// Merely allocating an oversized pool is enough to corrupt a request that
/// never reads it, and nothing is logged. That is the same observable as the
/// streamed-expert oversubscription, and the same two upstream candidates
/// apply: candle's Metal allocator hands back buffers without asking the GPU
/// whether earlier work on them finished. Until that is settled upstream,
/// staying inside the measured-good band is the defence, not the explanation.
const KV_POOL_FRACTION: f64 = 0.25;

/// Where the first attempt starts for weights and pool together, as a share of
/// physical memory. A starting point like [`KV_POOL_FRACTION`], with the same
/// caveat: the loader's verification is what makes the result correct.
///
/// Largest share of physical memory weights and KV pool may occupy together.
///
/// Measured on a 24 GB M5. Phi-3-mini-4k-instruct-Q4 is correct at 8.2 GB
/// committed (2.2 weights, 6.0 pool) and corrupt at 11.2 GB (2.2 + 9.0);
/// Qwen3-4B-Instruct-2507-FP8 is correct at 10.5 GB (8.2 + 2.3) and corrupt at
/// 10.8 GB (8.2 + 2.6). Neither figure alone predicts the flip, their sum comes
/// closest, and the FP8 band is narrow enough (15% between the last good and
/// first bad pool) that this is a fitted safety margin, not an explanation:
/// see the roadmap for the unresolved mechanism.
const KV_TOTAL_FRACTION: f64 = 0.42;

/// Pool floor for models whose weights alone pass [`KV_TOTAL_FRACTION`].
///
/// gpt-oss-20b holds 12.8 GB of weights next to a 1.5 GB pool, over the total
/// share, and decodes correctly: a model that large cannot be served at all
/// without breaking the rule, so it keeps a workable pool instead of being
/// refused. Large-weight models also run few concurrent sequences in practice,
/// which is what this floor buys them.
const MIN_USEFUL_KV: usize = 1 << 30;

/// Takes the free-memory reading now, while nothing is loaded.
///
/// Called at startup so the figure every later decision rests on describes an
/// idle machine rather than one halfway through reading a checkpoint.
///
/// Only where the reading is the host's: a card's free memory is read when the
/// first budget is computed, after [`set_cuda_ordinal`] has named the card.
pub fn prime_memory_reading() {
    #[cfg(target_os = "macos")]
    let _ = available_memory_bytes();
}

/// What the device itself says this process may hold.
///
/// Apple's driver answers the question directly through
/// `recommendedMaxWorkingSetSize`, which already accounts for the machine, its
/// memory and what the system needs to keep for itself: on a 24 GB M5 it
/// reports 17.76 GB. Asking it beats any share of physical memory we could
/// fit, because a fitted share is right for the machine it was fitted on and
/// wrong everywhere else.
///
/// On CUDA the figure is the card's total memory, which is the only memory
/// the weights and the pool can sit in: the host's RAM says nothing about it,
/// and sizing from it gave a 20 GB RTX 4000 Ada in a 251 GB host a 163 GB
/// budget and a 30.9 GB pool per model.
///
/// `None` when there is no such device to ask, the CPU backend or a CUDA
/// build on a machine without a card; callers then fall back to a share of
/// physical memory.
#[cfg(feature = "metal")]
fn device_working_set_bytes() -> Option<usize> {
    use std::sync::OnceLock;
    static BUDGET: OnceLock<Option<usize>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let device = Device::new_metal(0).ok()?;
        let Device::Metal(metal) = &device else {
            return None;
        };
        use objc2_metal::MTLDevice;
        let bytes = metal.device().as_ref().recommendedMaxWorkingSetSize() as usize;
        (bytes > 0).then_some(bytes)
    })
}

#[cfg(all(feature = "cuda", not(feature = "metal")))]
fn device_working_set_bytes() -> Option<usize> {
    cuda_memory().map(|(_, total)| total)
}

#[cfg(not(any(feature = "metal", feature = "cuda")))]
fn device_working_set_bytes() -> Option<usize> {
    None
}

/// The CUDA card the memory figures describe, the first of `--devices`.
#[cfg(feature = "cuda")]
static CUDA_ORDINAL: AtomicUsize = AtomicUsize::new(0);

/// Names the CUDA card whose memory sizes the pools.
///
/// Called before the first budget is computed; the reading is taken once, so
/// a later call changes nothing.
pub fn set_cuda_ordinal(_ordinal: usize) {
    #[cfg(feature = "cuda")]
    CUDA_ORDINAL.store(_ordinal, Ordering::Relaxed);
}

/// Free and total memory of the card, as the driver reports them, read once
/// and kept for the reason [`available_memory_bytes`] gives.
#[cfg(feature = "cuda")]
fn cuda_memory() -> Option<(usize, usize)> {
    use std::sync::OnceLock;
    static MEMORY: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *MEMORY.get_or_init(|| {
        let ordinal = CUDA_ORDINAL.load(Ordering::Relaxed);
        let context = candle_core::cuda_backend::cudarc::driver::CudaContext::new(ordinal).ok()?;
        let (free, total) = context.mem_get_info().ok()?;
        (total > 0).then_some((free, total))
    })
}

/// Memory the system could hand out: free pages plus the ones it can reclaim
/// without touching disk, read once and kept.
///
/// Read once because the answer moves while a model loads, and a pool sized
/// from a reading taken mid-load would be sized against the very weights it is
/// meant to sit beside. [`prime_memory_reading`] takes it before anything is
/// loaded; the cache is what makes that the reading everyone sees.
///
/// The device's recommended working set is the ceiling for a machine with
/// nothing else on it; this is the other half of the answer, what is actually
/// going spare while a browser and an editor are open. `None` where the figure
/// cannot be read, which leaves the caller with the ceiling alone.
#[cfg(target_os = "macos")]
fn available_memory_bytes() -> Option<usize> {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<Option<usize>> = OnceLock::new();
    *AVAILABLE.get_or_init(read_available_memory_bytes)
}

/// Reads the figure once; [`available_memory_bytes`] caches it so a pool sized
/// twice in one run comes out the same size both times.
#[cfg(target_os = "macos")]
fn read_available_memory_bytes() -> Option<usize> {
    let out = std::process::Command::new("vm_stat").output().ok()?;
    available_bytes_in(std::str::from_utf8(&out.stdout).ok()?)
}

/// The memory a `vm_stat` report says the system could hand out: the free,
/// speculative and purgeable pages, plus the larger of the inactive pages
/// and the file cache.
///
/// The inactive pages are what the system reclaims first, idle memory of
/// other processes and the older part of the cache alike; the file cache,
/// read from `File-backed pages` where the report has it, is dropped without
/// touching disk whether it is old or not. Counting only the inactive pages
/// missed the cache pages touched lately: a checkpoint just downloaded sits
/// active in the cache, so it read as memory in use, and Qwen3.6-35B was
/// refused for a 10.9 GB envelope right after its own 36 GB download. The
/// two overlap in the inactive cache pages, so the larger counts rather than
/// the sum.
#[cfg(target_os = "macos")]
fn available_bytes_in(report: &str) -> Option<usize> {
    let mut page_size = 4096usize;
    let mut free = 0usize;
    let mut inactive = 0usize;
    let mut file_backed = None;
    for line in report.lines() {
        if let Some(rest) = line.strip_prefix("Mach Virtual Memory Statistics:")
            && let Some(p) = rest.split("page size of ").nth(1)
        {
            page_size = p.split_whitespace().next()?.parse().ok()?;
        }
        let count = |rest: &str| rest.trim().trim_end_matches('.').parse::<usize>().ok();
        if let Some(rest) = line.strip_prefix("Pages free:") {
            free += count(rest)?;
        } else if let Some(rest) = line.strip_prefix("Pages speculative:") {
            free += count(rest)?;
        } else if let Some(rest) = line.strip_prefix("Pages purgeable:") {
            free += count(rest)?;
        } else if let Some(rest) = line.strip_prefix("Pages inactive:") {
            inactive = count(rest)?;
        } else if let Some(rest) = line.strip_prefix("File-backed pages:") {
            file_backed = Some(count(rest)?);
        }
    }
    let pages = free + inactive.max(file_backed.unwrap_or(0));
    (pages > 0).then(|| pages * page_size)
}

/// Off macOS the only reading that matters is the card's own free memory:
/// another process on the same card has already taken its share.
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
fn available_memory_bytes() -> Option<usize> {
    cuda_memory().map(|(free, _)| free)
}

#[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
fn available_memory_bytes() -> Option<usize> {
    None
}

/// How much memory all loaded models together may occupy before the manager
/// starts evicting to make room.
///
/// This is the implicit default behind LRU eviction when no `--memory-budget`
/// is given. Without it eviction never ran unprompted: models accumulated
/// until their keep-alive expired, and a new one that did not fit was refused
/// while older idle models kept their memory. Making room is what an operator
/// expects, and it is the same share of physical memory the per-model ceiling
/// is measured against, so the two agree by construction.
/// Memory the forward pass needs beside the weights and the KV: activations,
/// the F32 logits, and the buffers the Metal allocator keeps between the
/// shapes a prefill runs through. Twelve percent of the device's working set,
/// a gigabyte at least: Qwen3.8-27B Q4_K_M at 15.3 GB of weights ran out of
/// device memory on a 2.3k-token prefill with a gigabyte to spare, while
/// Mistral-Small-24B at 13.3 GB served the whole battery with 2.7.
pub fn forward_headroom_bytes() -> usize {
    let floor = 1usize << 30;
    match device_working_set_bytes() {
        Some(working_set) => floor.max(working_set / 100 * 12),
        None => floor,
    }
}

pub fn safe_total_commitment_bytes() -> usize {
    if let Some(budget) = device_working_set_bytes() {
        return budget;
    }
    match detect_system_memory_bytes() {
        Some(p) => (p as f64 * KV_TOTAL_FRACTION) as usize,
        None => usize::MAX,
    }
}

/// The most KV a model with `weights_bytes` of weights should pool.
///
/// Whatever the device says it can hold, less the weights that will sit next to
/// the pool in the same memory. There is no safety fraction on top: the shares
/// this used to apply were fitted against forwards that allocated gigabytes of
/// transient buffers, and with those gone the loader's own check, that the
/// weights survived the allocation, is what makes an over-generous answer cost
/// a retry rather than corrupt an output.
///
/// The weights come off the device's budget, which does not know about them
/// yet, and not off the free-memory reading, which already does: by the time a
/// pool is sized the weights are being read, so subtracting them from both
/// counts them twice and leaves nothing for a model of any size.
pub fn safe_model_kv_ceiling(weights_bytes: usize) -> usize {
    if let Some(budget) = device_working_set_bytes() {
        // The weights come off the device's budget, which does not know about
        // them yet, but not off the free-memory reading, which already does:
        // by the time a pool is sized the weights are being read, so
        // subtracting them from both counts them twice and, for a model of any
        // size, leaves nothing.
        let by_device = budget.saturating_sub(weights_bytes);
        return match available_memory_bytes() {
            Some(free) => by_device.min(free),
            None => by_device,
        };
    }
    let physical = match detect_system_memory_bytes() {
        Some(p) => p,
        None => return usize::MAX,
    };
    let by_pool = (physical as f64 * KV_POOL_FRACTION) as usize;
    let by_total = ((physical as f64 * KV_TOTAL_FRACTION) as usize)
        .saturating_sub(weights_bytes)
        .max(MIN_USEFUL_KV);
    by_pool.min(by_total)
}

#[cfg(target_os = "macos")]
fn detect_system_memory_bytes() -> Option<usize> {
    let output = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse()
        .ok()
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kb(key: &str) -> Option<usize> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<usize>().ok())
        .map(|kb| kb * 1024)
}

#[cfg(target_os = "linux")]
fn detect_system_memory_bytes() -> Option<usize> {
    parse_meminfo_kb("MemTotal:")
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn detect_system_memory_bytes() -> Option<usize> {
    None
}

/// A zeroed tensor in a device buffer of exactly its own size.
///
/// On Metal `Tensor::zeros` draws from candle's buffer pool, which rounds
/// every size up to a power of two, and the KV segments and the contiguous
/// buffers are the largest things a model holds beside its weights. At a
/// context of 8192 Phi-3.5-mini held 64 MiB for each 48 MiB segment and 64
/// MiB for each 35 MiB buffer of a 4770-token prompt, gigabytes the ceiling
/// its pool was granted never counted, and that prompt ran the device out of
/// memory when earlier ones had grown the pool. A tensor moved from the CPU
/// gets a buffer of its own length.
fn zeros_exact<S: Into<candle_core::Shape>>(
    shape: S,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    if device.is_metal() {
        Tensor::zeros(shape, dtype, &Device::Cpu)?.to_device(device)
    } else {
        Tensor::zeros(shape, dtype, device)
    }
}

enum KvPool {
    Full {
        segments_k: Vec<Tensor>,
        segments_v: Vec<Tensor>,
    },
    Quantized {
        packed_k: Vec<u8>,
        packed_v: Vec<u8>,
        norms_k: Vec<f32>,
        residual_norms_k: Option<Vec<f32>>,
        norms_v: Vec<f32>,
        quantizer: Arc<KvQuantizer>,
    },
}

struct ContigBuffer {
    k: Tensor,
    v: Tensor,
    cap: usize,
}

/// The bytes the contiguous buffers retired by every layer of a model may
/// hold together, shared by the layers' pools. Unbounded, each layer kept its
/// four largest buffers for the life of the model, which on Phi-3-mini at
/// 4096 tokens came to about 8 GB held at rest, more than its KV pool.
pub struct ContigBudget {
    limit: usize,
    held: AtomicUsize,
}

impl ContigBudget {
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            held: AtomicUsize::new(0),
        })
    }

    /// Reserves `bytes` if they fit under the limit.
    fn try_add(&self, bytes: usize) -> bool {
        let mut held = self.held.load(Ordering::Relaxed);
        loop {
            if held.saturating_add(bytes) > self.limit {
                return false;
            }
            match self.held.compare_exchange_weak(
                held,
                held + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(now) => held = now,
            }
        }
    }

    fn sub(&self, bytes: usize) {
        self.held.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn limit_bytes(&self) -> usize {
        self.limit
    }

    #[cfg(test)]
    pub fn held_bytes(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }
}

/// Invariant: `buffers` is sorted ascending by `cap` (smallest-fit via forward scan,
/// insertion via `partition_point`). Past the count the smallest is evicted
/// because large buffers cost more to rebuild; past the byte budget the
/// largest go, because they free the most, and a buffer that would not fit
/// an emptied pool is not kept.
struct ContigBufferPool {
    buffers: Vec<ContigBuffer>,
    max_buffers: usize,
    bytes_per_token: usize,
    budget: Arc<ContigBudget>,
}

const MAX_POOL_BUFFERS: usize = 4;

impl ContigBufferPool {
    fn new(max_buffers: usize, bytes_per_token: usize) -> Self {
        Self {
            buffers: Vec::with_capacity(max_buffers),
            max_buffers,
            bytes_per_token,
            budget: ContigBudget::new(usize::MAX),
        }
    }

    fn take(&mut self, needed: usize) -> Option<ContigBuffer> {
        let idx = self.buffers.iter().position(|b| b.cap >= needed)?;
        let buf = self.buffers.remove(idx);
        self.budget.sub(buf.cap * self.bytes_per_token);
        Some(buf)
    }

    fn put(&mut self, buf: ContigBuffer) {
        if self.max_buffers == 0 {
            return;
        }
        let bytes = buf.cap * self.bytes_per_token;
        while !self.budget.try_add(bytes) {
            match self.buffers.pop() {
                Some(largest) => self.budget.sub(largest.cap * self.bytes_per_token),
                None => return,
            }
        }
        let pos = self.buffers.partition_point(|b| b.cap < buf.cap);
        self.buffers.insert(pos, buf);
        if self.buffers.len() > self.max_buffers {
            let smallest = self.buffers.remove(0);
            self.budget.sub(smallest.cap * self.bytes_per_token);
        }
    }

    /// Moves the pool, and what it holds, under `budget`.
    fn set_budget(&mut self, budget: Arc<ContigBudget>) {
        let held: usize = self
            .buffers
            .iter()
            .map(|b| b.cap * self.bytes_per_token)
            .sum();
        self.budget.sub(held);
        budget.held.fetch_add(held, Ordering::Relaxed);
        self.budget = budget;
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.buffers.len()
    }

    #[cfg(test)]
    fn capacities(&self) -> Vec<usize> {
        self.buffers.iter().map(|b| b.cap).collect()
    }
}

/// The KV blocks of one layer, materialised as they are taken.
///
/// The pool is granted a ceiling of blocks when the model loads and holds only
/// what has been handed out, in segments of `segment_blocks`: a new segment is
/// allocated the first time a block is asked for beyond the ones that exist,
/// and nothing is ever copied, so memory follows the tokens actually in use
/// rather than the worst case the ceiling allows. A ceiling of eight sequences
/// at four thousand tokens used to be paid up front on a twelve-billion
/// checkpoint, ten gigabytes beside seven of weights, and the prefill that
/// followed found no room for its own buffers. Whoever schedules against this
/// pool sees the ceiling, since a block not yet materialised is as free as one
/// that is; the bytes resident are a separate figure.
pub struct BlockAllocator {
    pool: KvPool,
    free_list: Vec<usize>,
    ref_counts: Vec<u32>,
    num_blocks: usize,
    max_blocks: usize,
    segment_blocks: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
    dtype: DType,
    device: Device,
    contig_pool: ContigBufferPool,
    sliding_window: Option<usize>,
}

pub struct StagedKvData<'a> {
    pub packed_k: &'a [u8],
    pub norms_k: &'a [f32],
    pub residual_norms_k: &'a [f32],
    pub packed_v: &'a [u8],
    pub norms_v: &'a [f32],
}

/// What sizes and lays out a KV pool: how many blocks it may reach, how many
/// it materialises at a time, the block and head geometry, the dtype and the
/// optional quantizer of its blocks.
#[derive(Clone)]
pub struct PoolSpec {
    pub max_blocks: usize,
    pub segment_blocks: usize,
    pub block_size: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub quantizer: Option<Arc<KvQuantizer>>,
}

impl BlockAllocator {
    /// A pool that may reach `spec.max_blocks`, materialised
    /// `spec.segment_blocks` at a time as blocks are taken; the first segment
    /// is allocated here so a device that cannot hold even that says so at
    /// load.
    ///
    /// ## Errors
    /// Fails when the device cannot hold the first segment.
    pub fn growing(spec: PoolSpec, device: &Device) -> Result<Self> {
        let PoolSpec {
            max_blocks,
            segment_blocks,
            block_size,
            n_kv_heads,
            head_dim,
            dtype,
            quantizer,
        } = spec;
        let segment_blocks = segment_blocks.clamp(1, max_blocks.max(1));
        let pool = if let Some(q) = quantizer {
            KvPool::Quantized {
                packed_k: Vec::new(),
                packed_v: Vec::new(),
                norms_k: Vec::new(),
                residual_norms_k: q.qjl_quantization_enabled().then(Vec::new),
                norms_v: Vec::new(),
                quantizer: q,
            }
        } else {
            KvPool::Full {
                segments_k: Vec::new(),
                segments_v: Vec::new(),
            }
        };
        let mut this = Self {
            pool,
            free_list: Vec::new(),
            ref_counts: Vec::new(),
            num_blocks: 0,
            max_blocks,
            segment_blocks,
            block_size,
            n_kv_heads,
            head_dim,
            dtype,
            device: device.clone(),
            contig_pool: ContigBufferPool::new(
                MAX_POOL_BUFFERS,
                2 * n_kv_heads * head_dim * dtype.size_in_bytes(),
            ),
            sliding_window: None,
        };
        if max_blocks > 0 {
            this.grow()?;
        }
        Ok(this)
    }

    /// Materialises the next segment, or what is left below the ceiling.
    ///
    /// ## Errors
    /// Fails when the device cannot hold the segment; the pool is unchanged.
    fn grow(&mut self) -> Result<()> {
        let n = self.segment_blocks.min(self.max_blocks - self.num_blocks);
        if n == 0 {
            candle_core::bail!(
                "KV cache memory exhausted: all {} blocks allocated",
                self.max_blocks
            );
        }
        let slots = n * self.block_size;
        match &mut self.pool {
            KvPool::Full {
                segments_k,
                segments_v,
            } => {
                let shape = (slots, self.n_kv_heads, self.head_dim);
                let k = zeros_exact(shape, self.dtype, &self.device)?;
                let v = zeros_exact(shape, self.dtype, &self.device)?;
                segments_k.push(k);
                segments_v.push(v);
            }
            KvPool::Quantized {
                packed_k,
                packed_v,
                norms_k,
                residual_norms_k,
                norms_v,
                quantizer,
            } => {
                let heads = slots * self.n_kv_heads;
                packed_k.resize(packed_k.len() + heads * quantizer.key_packed_bytes(), 0);
                packed_v.resize(packed_v.len() + heads * quantizer.value_packed_bytes(), 0);
                norms_k.resize(norms_k.len() + heads, 0.0);
                if let Some(r) = residual_norms_k.as_mut() {
                    r.resize(r.len() + heads, 0.0);
                }
                norms_v.resize(norms_v.len() + heads, 0.0);
            }
        }
        let first = self.num_blocks;
        self.num_blocks += n;
        self.ref_counts.resize(self.num_blocks, 0);
        self.free_list.extend((first..self.num_blocks).rev());
        tracing::trace!(
            blocks = self.num_blocks,
            ceiling = self.max_blocks,
            resident_mb = self.pool_bytes() / (1024 * 1024),
            "KV pool grew by a segment"
        );
        Ok(())
    }

    /// Records the sliding window this layer attends over, so the caches built
    /// on this allocator keep only what the layer can still read.
    ///
    /// The window belongs to the layer, and the allocator is already the
    /// per-layer object that carries its geometry, so the caches pick it up
    /// without every construction site having to know about it.
    pub fn with_sliding_window(mut self, window: Option<usize>) -> Self {
        self.sliding_window = window;
        self
    }

    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// Hands out a block, materialising the next segment when every block
    /// that exists is taken and the ceiling allows more.
    ///
    /// ## Errors
    /// Fails when the ceiling is reached, or when the device cannot hold the
    /// segment the block would come from.
    pub fn allocate(&mut self) -> Result<usize> {
        if self.free_list.is_empty() {
            self.grow()?;
        }
        let id = self.free_list.pop().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "KV cache memory exhausted: all {} blocks allocated",
                self.max_blocks,
            ))
        })?;
        self.ref_counts[id] = 1;
        Ok(id)
    }

    pub fn share(&mut self, block_id: usize) {
        debug_assert!(block_id < self.num_blocks, "invalid block_id {block_id}");
        debug_assert!(
            self.ref_counts[block_id] > 0,
            "share on un-allocated block {block_id}"
        );
        self.ref_counts[block_id] += 1;
    }

    pub fn free(&mut self, block_id: usize) {
        debug_assert!(block_id < self.num_blocks, "invalid block_id {block_id}");
        debug_assert!(
            self.ref_counts[block_id] > 0,
            "double-free of block {block_id}"
        );
        self.ref_counts[block_id] -= 1;
        if self.ref_counts[block_id] == 0 {
            self.free_list.push(block_id);
        }
    }

    /// Blocks that can still be taken: the free ones that exist plus every
    /// one below the ceiling that does not yet.
    pub fn num_free(&self) -> usize {
        self.free_list.len() + (self.max_blocks - self.num_blocks)
    }

    /// The ceiling, which is what the pool can serve.
    pub fn num_total(&self) -> usize {
        self.max_blocks
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.n_kv_heads, self.head_dim)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn get_quantizer(&self) -> Option<Arc<KvQuantizer>> {
        match &self.pool {
            KvPool::Quantized { quantizer, .. } => Some(Arc::clone(quantizer)),
            _ => None,
        }
    }

    pub fn take_contig_buffer(&mut self, needed: usize) -> Option<(Tensor, Tensor, usize)> {
        self.contig_pool.take(needed).map(|b| (b.k, b.v, b.cap))
    }

    pub fn release_contig_buffer(&mut self, k: Tensor, v: Tensor, cap: usize) {
        self.contig_pool.put(ContigBuffer { k, v, cap });
    }

    /// Puts this layer's retired contiguous buffers under a budget shared with
    /// the other layers of the model.
    pub fn set_contig_budget(&mut self, budget: Arc<ContigBudget>) {
        self.contig_pool.set_budget(budget);
    }

    #[cfg(test)]
    pub fn contig_pool_len(&self) -> usize {
        self.contig_pool.len()
    }

    #[cfg(test)]
    pub fn contig_budget_limit_for_tests(&self) -> usize {
        self.contig_pool.budget.limit_bytes()
    }

    #[cfg(test)]
    pub fn contig_pool_capacities(&self) -> Vec<usize> {
        self.contig_pool.capacities()
    }

    /// Pure-memcpy write of pre-quantized staged data; quantization happens at the caller.
    pub fn write_staged(
        &mut self,
        block_id: usize,
        offset: usize,
        n_tokens: usize,
        staged: StagedKvData<'_>,
    ) {
        let KvPool::Quantized {
            packed_k,
            norms_k,
            residual_norms_k,
            packed_v,
            norms_v,
            quantizer,
        } = &mut self.pool
        else {
            return;
        };
        let key_bph = quantizer.key_packed_bytes();
        let value_bph = quantizer.value_packed_bytes();
        let nkv = self.n_kv_heads;
        let start = block_id * self.block_size + offset;
        for t in 0..n_tokens {
            let slot = start + t;
            let sbk = t * nkv * key_bph;
            let sbv = t * nkv * value_bph;
            let sn = t * nkv;
            let dbk = slot * nkv * key_bph;
            let dbv = slot * nkv * value_bph;
            let dn = slot * nkv;
            packed_k[dbk..dbk + nkv * key_bph]
                .copy_from_slice(&staged.packed_k[sbk..sbk + nkv * key_bph]);
            norms_k[dn..dn + nkv].copy_from_slice(&staged.norms_k[sn..sn + nkv]);
            if let Some(residual_norms_k) = residual_norms_k.as_mut() {
                residual_norms_k[dn..dn + nkv]
                    .copy_from_slice(&staged.residual_norms_k[sn..sn + nkv]);
            }
            packed_v[dbv..dbv + nkv * value_bph]
                .copy_from_slice(&staged.packed_v[sbv..sbv + nkv * value_bph]);
            norms_v[dn..dn + nkv].copy_from_slice(&staged.norms_v[sn..sn + nkv]);
        }
    }

    /// Bytes one block costs on this pool.
    fn bytes_per_block(&self) -> usize {
        let heads = self.block_size * self.n_kv_heads;
        match &self.pool {
            KvPool::Full { .. } => 2 * heads * self.head_dim * self.dtype.size_in_bytes(),
            KvPool::Quantized {
                quantizer,
                residual_norms_k,
                ..
            } => {
                let norms = if residual_norms_k.is_some() { 3 } else { 2 };
                heads
                    * (quantizer.key_packed_bytes()
                        + quantizer.value_packed_bytes()
                        + norms * std::mem::size_of::<f32>())
            }
        }
    }

    /// Bytes resident now, for the blocks that exist.
    pub fn pool_bytes(&self) -> usize {
        self.num_blocks * self.bytes_per_block()
    }

    /// Bytes the pool may come to hold, which is what was reserved for it.
    pub fn reserved_bytes(&self) -> usize {
        self.max_blocks * self.bytes_per_block()
    }

    /// Writes `n_tokens` of K/V, shaped `[n_tokens, n_kv_heads, head_dim]`,
    /// into the pool from `offset` of `block_id` on; a run that continues
    /// into the next segment is split at the boundary.
    pub fn write(
        &mut self,
        block_id: usize,
        offset: usize,
        data_k: &Tensor,
        data_v: &Tensor,
    ) -> Result<()> {
        let start = block_id * self.block_size + offset;
        match &mut self.pool {
            KvPool::Full {
                segments_k,
                segments_v,
            } => {
                let n_tokens = data_k.dim(0)?;
                let segment_slots = self.segment_blocks * self.block_size;
                let mut done = 0;
                while done < n_tokens {
                    let slot = start + done;
                    let (segment, local) = (slot / segment_slots, slot % segment_slots);
                    let n = (n_tokens - done).min(segment_slots - local);
                    segments_k[segment].slice_set(&data_k.narrow(0, done, n)?, 0, local)?;
                    segments_v[segment].slice_set(&data_v.narrow(0, done, n)?, 0, local)?;
                    done += n;
                }
            }
            KvPool::Quantized {
                packed_k,
                packed_v,
                norms_k,
                residual_norms_k,
                norms_v,
                quantizer,
            } => {
                let n_tokens = data_k.dim(0)?;
                let k_cpu = data_k.to_device(&Device::Cpu)?;
                let v_cpu = data_v.to_device(&Device::Cpu)?;
                let k_f32 = if k_cpu.dtype() == DType::F32 {
                    k_cpu
                } else {
                    k_cpu.to_dtype(DType::F32)?
                };
                let v_f32 = if v_cpu.dtype() == DType::F32 {
                    v_cpu
                } else {
                    v_cpu.to_dtype(DType::F32)?
                };
                let k_vec: Vec<f32> = k_f32.flatten_all()?.to_vec1()?;
                let v_vec: Vec<f32> = v_f32.flatten_all()?.to_vec1()?;

                let key_bph = quantizer.key_packed_bytes();
                let value_bph = quantizer.value_packed_bytes();
                let hd = self.head_dim;
                let nkv = self.n_kv_heads;

                for t in 0..n_tokens {
                    let slot = start + t;
                    for h in 0..nkv {
                        let src = (t * nkv + h) * hd;
                        let key_byte_dst = slot * nkv * key_bph + h * key_bph;
                        let value_byte_dst = slot * nkv * value_bph + h * value_bph;
                        let norm_dst = slot * nkv + h;

                        let (pk, nk, rk) = quantizer.quantize_key(&k_vec[src..src + hd]);
                        packed_k[key_byte_dst..key_byte_dst + key_bph].copy_from_slice(&pk);
                        norms_k[norm_dst] = nk;
                        if let Some(residual_norms_k) = residual_norms_k.as_mut() {
                            residual_norms_k[norm_dst] = rk;
                        }

                        let (pv, nv) = quantizer.quantize(&v_vec[src..src + hd]);
                        packed_v[value_byte_dst..value_byte_dst + value_bph].copy_from_slice(&pv);
                        norms_v[norm_dst] = nv;
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns (K, V) with shape [1, n_kv_heads, num_tokens, head_dim].
    pub fn gather(&self, slot_indices: &Tensor) -> Result<(Tensor, Tensor)> {
        match &self.pool {
            KvPool::Full {
                segments_k,
                segments_v,
            } => {
                let (k, v) = if segments_k.len() == 1 {
                    (
                        segments_k[0].index_select(slot_indices, 0)?,
                        segments_v[0].index_select(slot_indices, 0)?,
                    )
                } else {
                    // The tokens asked for sit in whichever segments their
                    // blocks were taken from: read each segment's share in one
                    // go, then put the rows back in the order they were asked.
                    let slots: Vec<u32> = slot_indices.to_device(&Device::Cpu)?.to_vec1()?;
                    let per_segment = (self.segment_blocks * self.block_size) as u32;
                    let mut order: Vec<u32> = Vec::with_capacity(slots.len());
                    let mut ks = Vec::new();
                    let mut vs = Vec::new();
                    for (segment, (sk, sv)) in segments_k.iter().zip(segments_v).enumerate() {
                        let mut local = Vec::new();
                        for (position, &slot) in slots.iter().enumerate() {
                            if (slot / per_segment) as usize == segment {
                                local.push(slot % per_segment);
                                order.push(position as u32);
                            }
                        }
                        if local.is_empty() {
                            continue;
                        }
                        let idx = Tensor::from_vec(local.clone(), (local.len(),), &self.device)?;
                        ks.push(sk.index_select(&idx, 0)?);
                        vs.push(sv.index_select(&idx, 0)?);
                    }
                    let mut inverse = vec![0u32; order.len()];
                    for (j, &position) in order.iter().enumerate() {
                        inverse[position as usize] = j as u32;
                    }
                    let inverse = Tensor::from_vec(inverse, (order.len(),), &self.device)?;
                    (
                        Tensor::cat(&ks, 0)?.index_select(&inverse, 0)?,
                        Tensor::cat(&vs, 0)?.index_select(&inverse, 0)?,
                    )
                };
                let k = k.transpose(0, 1)?.unsqueeze(0)?;
                let v = v.transpose(0, 1)?.unsqueeze(0)?;
                Ok((k, v))
            }
            KvPool::Quantized {
                packed_k,
                packed_v,
                norms_k,
                residual_norms_k,
                norms_v,
                quantizer,
            } => {
                let indices: Vec<u32> = slot_indices.to_device(&Device::Cpu)?.to_vec1()?;
                let num_tokens = indices.len();
                let key_bph = quantizer.key_packed_bytes();
                let value_bph = quantizer.value_packed_bytes();
                let hd = self.head_dim;
                let nkv = self.n_kv_heads;

                let mut k_data = vec![0f32; num_tokens * nkv * hd];
                let mut v_data = vec![0f32; num_tokens * nkv * hd];

                for (t, &slot) in indices.iter().enumerate() {
                    let slot = slot as usize;
                    for h in 0..nkv {
                        let key_byte_src = slot * nkv * key_bph + h * key_bph;
                        let value_byte_src = slot * nkv * value_bph + h * value_bph;
                        let norm_src = slot * nkv + h;
                        let dst = (t * nkv + h) * hd;

                        let dk = quantizer.dequantize_key(
                            &packed_k[key_byte_src..key_byte_src + key_bph],
                            norms_k[norm_src],
                            residual_norms_k
                                .as_ref()
                                .map_or(0.0, |residual_norms_k| residual_norms_k[norm_src]),
                        );
                        k_data[dst..dst + hd].copy_from_slice(&dk);

                        let dv = quantizer.dequantize(
                            &packed_v[value_byte_src..value_byte_src + value_bph],
                            norms_v[norm_src],
                        );
                        v_data[dst..dst + hd].copy_from_slice(&dv);
                    }
                }

                let k = Tensor::from_vec(k_data, (num_tokens, nkv, hd), &Device::Cpu)?
                    .to_dtype(self.dtype)?
                    .to_device(&self.device)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?;
                let v = Tensor::from_vec(v_data, (num_tokens, nkv, hd), &Device::Cpu)?
                    .to_dtype(self.dtype)?
                    .to_device(&self.device)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?;
                Ok((k, v))
            }
        }
    }
}

pub type SharedBlockAllocator = Arc<Mutex<BlockAllocator>>;

pub struct BlockTable {
    pub block_ids: Vec<usize>,
    pub num_tokens: usize,
    cached_slots: Vec<u32>,
}

impl BlockTable {
    pub fn new() -> Self {
        Self {
            block_ids: Vec::new(),
            num_tokens: 0,
            cached_slots: Vec::new(),
        }
    }
}

/// Tokens the key tiles of every prefill attention kernel divide (the widest
/// is the 128 keys of the 512-wide head's): a windowed layer hands its kernel
/// keys that start on a multiple of this in the sequence, so the tiles fall on
/// the same tokens whatever the cache held.
pub(crate) const WINDOW_GRID: usize = 128;

/// Tokens a windowed cache keeps beyond its window: the handful a speculative
/// verify can roll back, so the whole window stays materialised, and one
/// [`WINDOW_GRID`], so a start on the grid is always among them.
const WINDOW_KEEP_MARGIN: usize = 16 + WINDOW_GRID;

fn contig_buf_capacity(total_needed: usize) -> usize {
    let cap = if total_needed < 1024 {
        total_needed * 2
    } else {
        total_needed + (total_needed / 4).min(4096)
    };
    cap.max(64)
}

/// One contiguous run of a staged append: the `n_tokens` rows starting at
/// `src_offset` in the batch's source tensors belong at pool slot `dst_slot`.
struct PendingRun {
    dst_slot: usize,
    src_offset: usize,
    n_tokens: usize,
}

/// One append's deferred pool writes, keeping the source tensors whole.
///
/// Slicing the source per block would stage two GPU buffers for every sixteen
/// tokens of every layer, so a prefill of a few thousand tokens keeps tens of
/// thousands of buffers alive until the flush. The Metal allocator does not
/// survive that: it starts failing allocations without reporting an error and
/// the forward silently computes garbage, which measured as coherent output
/// below roughly twenty thousand staged buffers and nonsense above it.
struct PendingBatch {
    k_src: Tensor,
    v_src: Tensor,
    runs: Vec<PendingRun>,
}

struct BgFlushItem {
    block_id: usize,
    offset: usize,
    n_tokens: usize,
}

/// Per-sequence state of a recurrent (linear-attention) layer: the causal-conv
/// input window and the DeltaNet memory matrix. Lives in the same per-(seq,
/// layer) slot as paged KV so sequence lifecycle (retire / preempt / abort)
/// manages both uniformly.
pub struct RecurrentState {
    /// Last `conv_kernel - 1` raw conv inputs, shape [1, kernel-1, conv_dim].
    pub conv: Tensor,
    /// DeltaNet memory, shape [num_v_heads, head_k_dim, head_v_dim], F32.
    pub s: Tensor,
}

/// Per-sequence, per-layer KV cache backed by a shared paged block pool.
///
/// Keys and values live in fixed-size blocks allocated on demand from the shared
/// [`SharedBlockAllocator`], optionally KV-quantized (`quantizer`, cached at
/// construction so the hot path never relocks the allocator). Writes are staged
/// in `pending_writes` and flushed before reads. On the linear-attention layers
/// of hybrid models the layer instead keeps a [`RecurrentState`] in `recurrent`
/// and never touches the paged pool.
pub struct PagedKvCache {
    allocator: SharedBlockAllocator,
    quantizer: Option<Arc<KvQuantizer>>,
    table: BlockTable,
    block_size: usize,
    n_kv: usize,
    head_dim: usize,
    dtype: DType,
    device: Device,
    contig_k: Option<Tensor>,
    contig_v: Option<Tensor>,
    contig_len: usize,
    contig_start: usize,
    window: Option<usize>,
    pending_writes: Vec<PendingBatch>,
    recurrent: Option<RecurrentState>,
    pool_writes: bool,
    expected: usize,
}

impl PagedKvCache {
    pub fn new(allocator: SharedBlockAllocator) -> Self {
        let alloc = allocator.lock().unwrap();
        let block_size = alloc.block_size();
        let quantizer = alloc.get_quantizer();
        let (n_kv, head_dim) = alloc.dims();
        let dtype = alloc.dtype();
        let device = alloc.device().clone();
        let window = alloc.sliding_window();
        drop(alloc);
        Self {
            allocator,
            quantizer,
            table: BlockTable::new(),
            block_size,
            n_kv,
            head_dim,
            dtype,
            device,
            contig_k: None,
            contig_v: None,
            contig_len: 0,
            contig_start: 0,
            window,
            pending_writes: Vec::new(),
            recurrent: None,
            pool_writes: true,
            expected: 0,
        }
    }

    /// Tells the cache that `n` more tokens are about to be appended, in one
    /// forward or in several, so the buffer the first of them takes holds them
    /// all.
    ///
    /// A prompt prefilled in chunks otherwise outgrew its buffer chunk after
    /// chunk, and each time every layer took a larger one, copied the tokens
    /// across and gave the old one up, none of which the device got back
    /// before the chunk ended: a prompt near 8000 tokens on Phi-3.5-mini held
    /// ten gigabytes of buffers of which three were its keys and values.
    pub fn expect_tokens(&mut self, n: usize) {
        self.expected = self.table.num_tokens + n;
    }

    /// The tokens a new buffer is sized for: what the append needs or, on a
    /// layer that keeps the whole sequence, what the prefill announced.
    fn room_for(&self, keep: usize) -> usize {
        match self.window {
            Some(_) => keep,
            None => keep.max(self.expected),
        }
    }

    /// Sets whether appended tokens are also written to the block pool.
    ///
    /// Only the pool is shared through the prefix cache, and only whole
    /// prompt blocks are ever registered there, so the engine turns writes on
    /// for a sequence's prefill and off for its decode steps. The decision
    /// belongs to the engine, which knows the phase: deciding it from the
    /// shape of an append mistook a one-token prefill tail for a decode step
    /// and left the block it completed, already registered, with one stale
    /// position.
    pub fn set_pool_writes(&mut self, on: bool) {
        self.pool_writes = on;
    }

    /// Mutable access to the recurrent-state slot (linear-attention layers).
    pub fn recurrent_mut(&mut self) -> &mut Option<RecurrentState> {
        &mut self.recurrent
    }

    /// Lock is released before the buffers are made so GPU alloc doesn't serialize with other layers.
    fn acquire_contig(&self, needed: usize) -> Result<(Tensor, Tensor, usize)> {
        if let Some(t) = self.allocator.lock().unwrap().take_contig_buffer(needed) {
            debug_assert!(t.2 >= needed);
            return Ok(t);
        }
        let cap = contig_buf_capacity(needed);
        let dims = (1, self.n_kv, cap, self.head_dim);
        let k = zeros_exact(dims, self.dtype, &self.device)?;
        let v = zeros_exact(dims, self.dtype, &self.device)?;
        Ok((k, v, cap))
    }

    fn release_contig(&self, k: Tensor, v: Tensor, cap: usize) {
        self.allocator
            .lock()
            .unwrap()
            .release_contig_buffer(k, v, cap);
    }

    /// Appends `new_k`/`new_v` to this layer's cache and returns the keys and
    /// values the next forward should read.
    ///
    /// Two structures are kept. The block pool holds whole blocks for the prefix
    /// cache to share, written only while [`set_pool_writes`](Self::set_pool_writes)
    /// is on, since only full blocks filled during prefill are ever reused. The
    /// contiguous per-sequence buffer is what the attention kernels read, and
    /// what this returns a view of.
    ///
    /// For a layer with a sliding window that buffer holds the window rather
    /// than the sequence, which is what bounds the memory a long context costs.
    /// It holds `window + new_seq - 1` tokens plus a margin, not `window`: a
    /// forward over `new_seq` queries reaches back that far, because its oldest
    /// query still sees a whole window, and the margin is what leaves the window
    /// whole after a speculative verify rolls a few tokens back. Tokens leave
    /// only when the live region reaches the end of the buffer, and folding it
    /// back to the front then costs one copy every few hundred tokens instead of
    /// one per token.
    ///
    /// A buffer the sequence has outgrown is retired and the device drained
    /// at once. candle frees a buffer nothing uses only at a wait, and without
    /// one the old buffer of every layer and the copy that moved its tokens
    /// stayed until the step ended, beside the new ones: three times the keys
    /// and values of a sequence at the step it grew.
    ///
    /// ## Errors
    /// Fails when the pool has no free block, or on a tensor operation.
    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (_, _, new_seq, _) = new_k.dims4()?;
        let new_k = &super::materialize(new_k)?;
        let new_v = &super::materialize(new_v)?;
        let k_flat = new_k.squeeze(0)?.transpose(0, 1)?;
        let v_flat = new_v.squeeze(0)?.transpose(0, 1)?;
        let block_size = self.block_size;

        let skip_pool_write = !self.pool_writes;

        let prev_tokens = self.table.num_tokens;
        debug_assert!(
            self.contig_len <= prev_tokens
                && (self.contig_len == 0
                    || self.contig_len >= self.window.map_or(prev_tokens, |w| prev_tokens.min(w))),
            "the buffer holds {} tokens of a sequence of {}, and this layer reads {:?} back",
            self.contig_len,
            prev_tokens,
            self.window
        );
        let mut written = 0;

        let mut runs: Vec<PendingRun> = Vec::new();

        while written < new_seq {
            let current_offset = self.table.num_tokens % block_size;
            let n = (new_seq - written).min(block_size - current_offset);

            let block_id = {
                let mut alloc = self.allocator.lock().unwrap();
                if current_offset == 0 {
                    let id = alloc.allocate()?;
                    self.table.block_ids.push(id);
                }
                *self.table.block_ids.last().unwrap()
            };

            if !skip_pool_write {
                let dst_slot = block_id * block_size + current_offset;
                match runs.last_mut() {
                    Some(prev)
                        if prev.dst_slot + prev.n_tokens == dst_slot
                            && prev.src_offset + prev.n_tokens == written =>
                    {
                        prev.n_tokens += n;
                    }
                    _ => runs.push(PendingRun {
                        dst_slot,
                        src_offset: written,
                        n_tokens: n,
                    }),
                }
            }

            let base = u32::try_from(block_id * block_size)
                .expect("slot index overflow: block_id * block_size exceeds u32::MAX");
            for off in current_offset as u32..(current_offset + n) as u32 {
                self.table.cached_slots.push(base + off);
            }

            self.table.num_tokens += n;
            written += n;
        }

        if !runs.is_empty() {
            self.pending_writes.push(PendingBatch {
                k_src: super::materialize(&k_flat)?,
                v_src: super::materialize(&v_flat)?,
                runs,
            });
        }

        let span = |w: usize| w + new_seq - 1 + WINDOW_KEEP_MARGIN;
        let live_prev = if self.contig_k.is_some() {
            self.contig_len
        } else {
            self.window
                .map_or(prev_tokens, |w| prev_tokens.min(span(w)))
        };
        let keep = self
            .window
            .map_or(live_prev + new_seq, |w| (live_prev + new_seq).min(span(w)));
        let from_new = new_seq.min(keep);
        let from_old = keep - from_new;
        let new_src_k = new_k.narrow(2, new_seq - from_new, from_new)?;
        let new_src_v = new_v.narrow(2, new_seq - from_new, from_new)?;

        match (self.contig_k.take(), self.contig_v.take()) {
            (Some(k_buf), Some(v_buf)) => {
                let cap = k_buf.dim(2)?;
                if self.contig_start + self.contig_len + new_seq <= cap {
                    let at = self.contig_start + self.contig_len;
                    k_buf.slice_set(new_k, 2, at)?;
                    v_buf.slice_set(new_v, 2, at)?;
                    self.contig_len += new_seq;
                    self.contig_k = Some(k_buf);
                    self.contig_v = Some(v_buf);
                    return self.current();
                }
                {
                    let start = self.contig_start + (self.contig_len - from_old);
                    let onto_itself = start < from_old && self.n_kv == 1;
                    let (dst_k, dst_v, dst_cap, retired) = if keep <= cap && !onto_itself {
                        (k_buf.clone(), v_buf.clone(), cap, None)
                    } else {
                        let (nk, nv, ncap) = self.acquire_contig(self.room_for(keep))?;
                        (nk, nv, ncap, Some((k_buf, v_buf, cap)))
                    };
                    let (src_k, src_v) = retired
                        .as_ref()
                        .map_or((&dst_k, &dst_v), |(k, v, _)| (k, v));
                    if from_old > 0 {
                        // The live tokens move to the front of a buffer that,
                        // when the window still fits the one it has, is the
                        // buffer they are read from. `contiguous` alone does
                        // not detach them: a narrow of a single-KV-head buffer
                        // already satisfies candle's contiguity rule, so it
                        // hands back a view of the very storage about to be
                        // written, and candle refuses the write. `copy` gets
                        // past that refusal but on Metal shares the buffer, so
                        // with one KV head the move is a blit within one
                        // buffer: defined while source and destination are
                        // apart, and when they overlap (`onto_itself`) the
                        // tokens go to another buffer instead.
                        let detach = |t: &Tensor| -> Result<Tensor> {
                            if t.is_contiguous() {
                                t.copy()
                            } else {
                                t.contiguous()
                            }
                        };
                        let old_k = detach(&src_k.narrow(2, start, from_old)?)?;
                        let old_v = detach(&src_v.narrow(2, start, from_old)?)?;
                        dst_k.slice_set(&old_k, 2, 0)?;
                        dst_v.slice_set(&old_v, 2, 0)?;
                    }
                    dst_k.slice_set(&new_src_k, 2, from_old)?;
                    dst_v.slice_set(&new_src_v, 2, from_old)?;
                    if let Some((k, v, c)) = retired {
                        self.release_contig(k, v, c);
                        self.device.synchronize()?;
                    }
                    let _ = dst_cap;
                    self.contig_start = 0;
                    self.contig_len = keep;
                    self.contig_k = Some(dst_k);
                    self.contig_v = Some(dst_v);
                }
            }
            (None, None) => {
                let (k_buf, v_buf, _cap) = self.acquire_contig(self.room_for(keep))?;

                if from_old > 0 {
                    let from_old = from_old.min(prev_tokens);
                    let slots = &self.table.cached_slots[prev_tokens - from_old..prev_tokens];
                    let idx = Tensor::from_slice(slots, (from_old,), &self.device)?;
                    let (pk, pv) = self.allocator.lock().unwrap().gather(&idx)?;
                    k_buf.slice_set(&pk.contiguous()?, 2, 0)?;
                    v_buf.slice_set(&pv.contiguous()?, 2, 0)?;
                }
                k_buf.slice_set(&new_src_k, 2, from_old)?;
                v_buf.slice_set(&new_src_v, 2, from_old)?;
                self.contig_start = 0;
                self.contig_len = keep;
                self.contig_k = Some(k_buf);
                self.contig_v = Some(v_buf);
            }
            _ => unreachable!("contig_k and contig_v must always be in sync"),
        };

        self.current()
    }

    /// The keys and values this layer currently holds, as a view.
    ///
    /// Everything the buffer still has: for a windowed layer that is the window
    /// plus whatever a rollback or a wider forward may still need, and the
    /// caller trims to the exact span its forward reads.
    ///
    /// ## Errors
    /// Fails when the cache is empty.
    pub fn current(&self) -> Result<(Tensor, Tensor)> {
        let (start, len) = (self.contig_start, self.contig_len);
        match (&self.contig_k, &self.contig_v) {
            (Some(k), Some(v)) if len > 0 => {
                Ok((k.narrow(2, start, len)?, v.narrow(2, start, len)?))
            }
            _ => Err(candle_core::Error::Msg("KV cache is empty".to_string())),
        }
    }

    /// Synchronous on completion: prefix-cache blocks must point to fully
    /// materialized data before reuse.
    pub fn flush_pending(&mut self) -> Result<()> {
        if self.pending_writes.is_empty() {
            return Ok(());
        }

        let block_size = self.block_size;
        if self.quantizer.is_none() {
            let batches = std::mem::take(&mut self.pending_writes);
            let mut alloc = self.allocator.lock().unwrap();
            for batch in &batches {
                for run in &batch.runs {
                    alloc.write(
                        run.dst_slot / block_size,
                        run.dst_slot % block_size,
                        &batch.k_src.narrow(0, run.src_offset, run.n_tokens)?,
                        &batch.v_src.narrow(0, run.src_offset, run.n_tokens)?,
                    )?;
                }
            }
            return Ok(());
        }

        // Batch every staged run into one GPU-to-CPU transfer each.
        let batches = std::mem::take(&mut self.pending_writes);

        let mut k_parts: Vec<Tensor> = Vec::new();
        let mut v_parts: Vec<Tensor> = Vec::new();
        let mut items: Vec<BgFlushItem> = Vec::new();
        for batch in &batches {
            for run in &batch.runs {
                k_parts.push(batch.k_src.narrow(0, run.src_offset, run.n_tokens)?);
                v_parts.push(batch.v_src.narrow(0, run.src_offset, run.n_tokens)?);
                items.push(BgFlushItem {
                    block_id: run.dst_slot / block_size,
                    offset: run.dst_slot % block_size,
                    n_tokens: run.n_tokens,
                });
            }
        }

        let k_cat = if k_parts.len() == 1 {
            k_parts[0].clone()
        } else {
            Tensor::cat(&k_parts, 0)?
        };
        let v_cat = if v_parts.len() == 1 {
            v_parts[0].clone()
        } else {
            Tensor::cat(&v_parts, 0)?
        };

        let k_vec: Vec<f32> = k_cat
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let v_vec: Vec<f32> = v_cat
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        let quantizer = Arc::clone(self.quantizer.as_ref().unwrap());
        let (nkv, hd) = self.allocator.lock().unwrap().dims();
        let qjl_enabled = quantizer.qjl_quantization_enabled();
        let key_bph = quantizer.key_packed_bytes();
        let value_bph = quantizer.value_packed_bytes();
        let total_tokens: usize = items.iter().map(|it| it.n_tokens).sum();

        let mut pk_staged = vec![0u8; total_tokens * nkv * key_bph];
        let mut nk_staged = vec![0f32; total_tokens * nkv];
        let mut rk_staged = if qjl_enabled {
            vec![0f32; total_tokens * nkv]
        } else {
            Vec::new()
        };
        let mut pv_staged = vec![0u8; total_tokens * nkv * value_bph];
        let mut nv_staged = vec![0f32; total_tokens * nkv];

        for t in 0..total_tokens {
            for h in 0..nkv {
                let src = (t * nkv + h) * hd;
                let dbk = (t * nkv + h) * key_bph;
                let dbv = (t * nkv + h) * value_bph;
                let dn = t * nkv + h;

                let (pk, nk, rk) = quantizer.quantize_key(&k_vec[src..src + hd]);
                pk_staged[dbk..dbk + key_bph].copy_from_slice(&pk);
                nk_staged[dn] = nk;
                if qjl_enabled {
                    rk_staged[dn] = rk;
                }

                let (pv, nv) = quantizer.quantize(&v_vec[src..src + hd]);
                pv_staged[dbv..dbv + value_bph].copy_from_slice(&pv);
                nv_staged[dn] = nv;
            }
        }

        let mut alloc = self.allocator.lock().unwrap();
        let mut t_off = 0usize;
        for item in &items {
            let t_end = t_off + item.n_tokens;
            let rk_slice: &[f32] = if qjl_enabled {
                &rk_staged[t_off * nkv..t_end * nkv]
            } else {
                &[]
            };
            alloc.write_staged(
                item.block_id,
                item.offset,
                item.n_tokens,
                StagedKvData {
                    packed_k: &pk_staged[t_off * nkv * key_bph..t_end * nkv * key_bph],
                    norms_k: &nk_staged[t_off * nkv..t_end * nkv],
                    residual_norms_k: rk_slice,
                    packed_v: &pv_staged[t_off * nkv * value_bph..t_end * nkv * value_bph],
                    norms_v: &nv_staged[t_off * nkv..t_end * nkv],
                },
            );
            t_off += item.n_tokens;
        }

        Ok(())
    }

    pub fn clear(&mut self) {
        // Preempted sequences re-run prefill from position 0, so the recurrent
        // state must restart from zero alongside the freed KV blocks.
        self.recurrent = None;
        self.pending_writes.clear();
        let retired_contig = match (self.contig_k.take(), self.contig_v.take()) {
            (Some(k), Some(v)) => k.dim(2).ok().filter(|&c| c > 0).map(|cap| (k, v, cap)),
            _ => None,
        };
        if !self.table.block_ids.is_empty() || retired_contig.is_some() {
            let mut alloc = self.allocator.lock().unwrap();
            for &bid in &self.table.block_ids {
                alloc.free(bid);
            }
            if let Some((k, v, cap)) = retired_contig {
                alloc.release_contig_buffer(k, v, cap);
            }
        }
        self.table.block_ids.clear();
        self.table.num_tokens = 0;
        self.table.cached_slots.clear();
        self.contig_len = 0;
        self.contig_start = 0;
        self.expected = 0;
    }

    pub fn prepopulate_block(&mut self, block_id: usize) {
        self.allocator.lock().unwrap().share(block_id);
        self.table.block_ids.push(block_id);
        let base = u32::try_from(block_id * self.block_size)
            .expect("slot index overflow: block_id * block_size exceeds u32::MAX");
        for off in 0..self.block_size as u32 {
            self.table.cached_slots.push(base + off);
        }
    }

    /// Drops the sequence back to `n` tokens.
    ///
    /// What the buffer holds is a suffix of the sequence, so dropping the tail
    /// drops exactly as many of its tokens. Without a window that suffix is the
    /// whole sequence and this leaves `n`, as it always did.
    pub fn set_num_tokens(&mut self, n: usize) {
        let removed = self.table.num_tokens.saturating_sub(n);
        self.table.cached_slots.truncate(n);
        self.table.num_tokens = n;
        self.contig_len = self.contig_len.saturating_sub(removed);
    }

    /// Drop buffered pool writes without materializing them. Speculative verify
    /// forwards (M>1) queue pool writes for what are really decode tokens; those
    /// never belong in the block pool (the normal M=1 decode path skips them too),
    /// so discard them before rollback to avoid writing to soon-freed blocks.
    pub fn discard_pending(&mut self) {
        self.pending_writes.clear();
    }

    /// Roll the cache back to `n` tokens, freeing blocks that now hold only
    /// dropped tokens. Used to discard rejected speculative tokens. Pending
    /// writes are flushed first so kept blocks stay materialized; dropped tokens
    /// either land in freed blocks (overwritten on realloc) or in the tail of the
    /// last kept block (overwritten by confirmed tokens before it ever fills).
    pub fn truncate_to(&mut self, n: usize) -> Result<()> {
        if n >= self.table.num_tokens {
            return Ok(());
        }
        self.flush_pending()?;
        let blocks_needed = n.div_ceil(self.block_size);
        if blocks_needed < self.table.block_ids.len() {
            let mut alloc = self.allocator.lock().unwrap();
            for &bid in &self.table.block_ids[blocks_needed..] {
                alloc.free(bid);
            }
            drop(alloc);
            self.table.block_ids.truncate(blocks_needed);
        }
        self.set_num_tokens(n);
        Ok(())
    }

    pub fn block_id_at(&self, idx: usize) -> Option<usize> {
        self.table.block_ids.get(idx).copied()
    }

    /// Number of tokens currently cached (the sequence length this cache holds).
    pub fn num_tokens(&self) -> usize {
        self.table.num_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    /// Contract: the KV budget depends only on the machine, never on what the
    /// machine happens to be doing. It used to be a fraction of free memory,
    /// which made the same model get 4.6 GB on one run and 10 GB on the next,
    /// the latter swapping and dropping throughput eightfold.
    #[test]
    fn kv_budget_is_deterministic_across_calls() {
        let a = detect_system_kv_budget(None, false);
        let b = detect_system_kv_budget(None, false);
        assert_eq!(a, b, "budget must not vary with free memory");
        assert!(a > 0, "a machine with memory must get a budget");
    }

    /// Contract: an explicit budget is honoured and never exceeds physical
    /// memory, so `--memory-budget` stays the escape hatch it claims to be.
    #[test]
    fn explicit_budget_is_honoured_and_bounded() {
        let small = detect_system_kv_budget(Some(4 << 30), false);
        let large = detect_system_kv_budget(Some(64 << 30), false);
        assert!(
            small < large || large == small,
            "larger budget cannot shrink KV"
        );
        let physical = detect_system_memory_bytes().unwrap_or(0);
        if physical > 0 {
            assert!(large <= physical, "budget cannot exceed physical memory");
        }
    }

    /// Contract: the pool ceiling bounds every model, the total ceiling takes
    /// over as weights grow, and a model too large for either still receives a
    /// Contract: a model is never told it may pool more than the device says it
    /// can hold, and heavier weights leave less room for the pool.
    ///
    /// This replaces a rule that fixed the pool at a quarter of physical memory
    /// and the weights-plus-pool total at 42% of it. Those shares were fitted
    /// against forwards that allocated gigabytes of transient buffers, on one
    /// 24 GB machine; with that allocation gone they only left capacity unused,
    /// and on any other machine they were a guess.
    #[test]
    fn the_ceiling_follows_the_device_and_the_weights() {
        let light = safe_model_kv_ceiling(1 << 30);
        let heavy = safe_model_kv_ceiling(12 << 30);
        assert!(heavy <= light, "light {light}, heavy {heavy}");

        if let Some(budget) = device_working_set_bytes() {
            assert!(
                light <= budget,
                "ceiling {light} exceeds what the device reported, {budget}"
            );
        }
    }

    /// Contract: on a CUDA card the budget and every model's ceiling fit in
    /// the card's memory, whatever the host's RAM.
    ///
    /// 0.1.2 on a 20 GB RTX 4000 Ada inside a 251 GB host announced a 163 GB
    /// budget and granted each model a 30.9 GB pool, which only short prompts
    /// and the lazy pool kept from running the card out of memory. Skipped
    /// where there is no card to ask.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_budget_fits_in_the_card_not_in_the_host() {
        let Some((free, total)) = cuda_memory() else {
            return;
        };
        assert!(free <= total);
        for is_cpu in [false, true] {
            let budget = detect_system_kv_budget(None, is_cpu);
            assert!(
                budget <= free,
                "budget {budget} over the card's free {free}"
            );
        }
        let weights = total / 4;
        let ceiling = safe_model_kv_ceiling(weights);
        assert!(
            ceiling + weights <= total,
            "ceiling {ceiling} beside {weights} of weights over the card's {total}"
        );
        assert_eq!(safe_total_commitment_bytes(), total);
    }

    /// Contract: on a CUDA card every append hands back exactly the tokens the
    /// sequence was given, in order, through buffer growth and through a
    /// buffer recycled from the sequence before. Skipped where there is no
    /// card.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_recycled_buffer_shows_each_sequence_its_own_tokens_on_cuda() {
        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        const HEADS: usize = 2;
        const DIM: usize = 128;
        const LAYERS: usize = 4;
        let token = |seed: usize, next: usize, n: usize| -> Tensor {
            let vals: Vec<f32> = (0..HEADS)
                .flat_map(|h| {
                    (next..next + n).flat_map(move |t| {
                        (0..DIM).map(move |c| ((seed * 131 + h * 17 + t * 7 + c) % 251) as f32)
                    })
                })
                .collect();
            Tensor::from_vec(vals, (1, HEADS, n, DIM), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let allocs: Vec<SharedBlockAllocator> = (0..LAYERS)
            .map(|_| {
                Arc::new(Mutex::new(
                    BlockAllocator::growing(
                        PoolSpec {
                            max_blocks: 512,
                            segment_blocks: 64,
                            block_size: 16,
                            n_kv_heads: HEADS,
                            head_dim: DIM,
                            dtype: DType::BF16,
                            quantizer: None,
                        },
                        &dev,
                    )
                    .unwrap(),
                ))
            })
            .collect();
        for (seed, (prefill, decode)) in [
            (40usize, 96usize),
            (48, 200),
            (48, 200),
            (300, 40),
            (20, 400),
        ]
        .into_iter()
        .enumerate()
        {
            let mut caches: Vec<PagedKvCache> = allocs
                .iter()
                .map(|a| PagedKvCache::new(Arc::clone(a)))
                .collect();
            let mut next = 0usize;
            let steps = std::iter::once(prefill).chain(std::iter::repeat_n(1, decode));
            for (step, n) in steps.enumerate() {
                let t = token(seed, next, n);
                next += n;
                for (layer, cache) in caches.iter_mut().enumerate() {
                    let (k, v) = cache.append(&t, &t).unwrap();
                    let want = token(seed, 0, next)
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    for (name, got) in [("k", &k), ("v", &v)] {
                        assert_eq!(got.dims(), &[1, HEADS, next, DIM]);
                        let got: Vec<f32> = got
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1()
                            .unwrap();
                        let bad = (0..HEADS * next)
                            .find(|&j| got[j * DIM..(j + 1) * DIM] != want[j * DIM..(j + 1) * DIM]);
                        assert!(
                            bad.is_none(),
                            "sequence {seed}, step {step}, layer {layer}, {name}: row {} of {next} tokens is wrong",
                            bad.unwrap() % next
                        );
                    }
                }
            }
            for cache in &mut caches {
                cache.clear();
            }
        }
    }

    /// Contract: sizing the same model twice in one run gives the same pool.
    ///
    /// The figure the ceiling rests on is read once and cached for exactly this
    /// reason: two loads of one model must not differ because a page freed
    /// between them.
    #[test]
    fn the_ceiling_is_stable_within_a_run() {
        let a = safe_model_kv_ceiling(2 << 30);
        let b = safe_model_kv_ceiling(2 << 30);
        assert_eq!(a, b);
    }

    /// Contract: a pool holds only the blocks that have been taken, in whole
    /// segments, and never more than its ceiling.
    ///
    /// Reserving the ceiling up front is what put ten gigabytes of cache
    /// beside seven of weights for a single conversation and left the prefill
    /// no room. Whoever schedules against the pool still sees the ceiling,
    /// because a block not yet materialised is as free as one that is.
    #[test]
    fn a_pool_materialises_a_segment_at_a_time_up_to_its_ceiling() {
        let dev = Device::Cpu;
        let mut pool = BlockAllocator::growing(
            PoolSpec {
                max_blocks: 10,
                segment_blocks: 4,
                block_size: 2,
                n_kv_heads: 1,
                head_dim: 8,
                dtype: DType::F32,
                quantizer: None,
            },
            &dev,
        )
        .unwrap();
        let per_block = BlockAllocator::growing(
            PoolSpec {
                max_blocks: 1,
                segment_blocks: 1,
                block_size: 2,
                n_kv_heads: 1,
                head_dim: 8,
                dtype: DType::F32,
                quantizer: None,
            },
            &dev,
        )
        .unwrap()
        .reserved_bytes();
        assert_eq!(pool.num_total(), 10, "the scheduler sees the ceiling");
        assert_eq!(pool.num_free(), 10, "every block below the ceiling is free");
        assert_eq!(
            pool.pool_bytes(),
            4 * per_block,
            "one segment resident at load"
        );
        assert_eq!(
            pool.reserved_bytes(),
            10 * per_block,
            "the budget is charged the ceiling"
        );

        let mut taken = Vec::new();
        for expected_resident in [4, 4, 4, 4, 8, 8, 8, 8, 10, 10] {
            taken.push(pool.allocate().unwrap());
            assert_eq!(
                pool.pool_bytes() / per_block,
                expected_resident,
                "after {} blocks taken",
                taken.len()
            );
        }
        assert_eq!(pool.num_free(), 0);
        assert!(pool.allocate().is_err(), "the ceiling holds");
        for id in taken {
            pool.free(id);
        }
        assert_eq!(pool.num_free(), 10);
        assert_eq!(pool.pool_bytes(), 10 * per_block, "what grew stays");
    }

    /// Contract: what was written into one segment reads back after another
    /// has been added, and a gather that spans segments returns the tokens in
    /// the order they were asked, whatever segment each lives in.
    #[test]
    fn a_gather_across_segments_returns_the_tokens_in_the_order_asked() {
        let dev = Device::Cpu;
        const BS: usize = 2;
        const DIM: usize = 4;
        let mut pool = BlockAllocator::growing(
            PoolSpec {
                max_blocks: 6,
                segment_blocks: 2,
                block_size: BS,
                n_kv_heads: 1,
                head_dim: DIM,
                dtype: DType::F32,
                quantizer: None,
            },
            &dev,
        )
        .unwrap();
        let mut blocks = Vec::new();
        for _ in 0..6 {
            blocks.push(pool.allocate().unwrap());
        }
        assert_eq!(pool.pool_bytes() / (2 * BS * DIM * 4), 6, "three segments");
        for (b, &id) in blocks.iter().enumerate() {
            let data: Vec<f32> = (0..BS)
                .flat_map(|t| vec![(b * BS + t) as f32; DIM])
                .collect();
            let t = Tensor::from_vec(data, (BS, 1, DIM), &dev).unwrap();
            pool.write(id, 0, &t, &t).unwrap();
        }
        let asked: Vec<u32> = vec![11, 0, 5, 4, 10, 7, 2];
        let idx = Tensor::from_vec(asked.clone(), (asked.len(),), &dev).unwrap();
        let (k, _v) = pool.gather(&idx).unwrap();
        let got: Vec<f32> = k
            .squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .narrow(1, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let expected: Vec<f32> = asked.iter().map(|&s| s as f32).collect();
        assert_eq!(got, expected, "rows must come back in the order asked");
    }

    /// Contract: a windowed cache with a single KV head serves a second request
    /// on the same sequence.
    ///
    /// When the window still fits the buffer it has, the compaction that slides
    /// the live tokens to the front reads and writes that one buffer. With a
    /// single KV head a narrow of it satisfies candle's contiguity rule, so
    /// asking for a contiguous copy returned a view of the storage about to be
    /// written and candle refused the write. Three checkpoints answered the
    /// first request and failed the second: Gemma 4 E2B, Phi-3.5 mini and every
    /// windowed model whose global layers keep one KV head.
    #[test]
    fn a_windowed_cache_with_one_kv_head_survives_a_second_request() {
        const W: usize = 12;
        const DIM: usize = 4;
        let alloc = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 256,
                    segment_blocks: 256,
                    block_size: 4,
                    n_kv_heads: 1,
                    head_dim: DIM,
                    dtype: DType::F32,
                    quantizer: None,
                },
                &Device::Cpu,
            )
            .unwrap()
            .with_sliding_window(Some(W)),
        ));
        let mut cache = PagedKvCache::new(alloc);
        let dev = Device::Cpu;
        let mut atteso: Vec<f32> = Vec::new();
        let mut next = 0f32;
        // A prompt, its decode, then a second prompt on the same sequence: the
        // shape that made the compaction read and write one buffer.
        for n in [10usize, 1, 1, 1, 9, 1, 14, 1] {
            let vals: Vec<f32> = (0..n).flat_map(|i| vec![next + i as f32; DIM]).collect();
            next += n as f32;
            let t = Tensor::from_vec(vals.clone(), (1, 1, n, DIM), &dev).unwrap();
            cache.append(&t, &t).unwrap();
            atteso.extend(vals);
            let (k, _v) = cache.current().unwrap();
            let visti: Vec<f32> = k.flatten_all().unwrap().to_vec1().unwrap();
            assert!(
                visti.len() >= W.min(atteso.len() / DIM) * DIM,
                "after {n}: shorter than the window"
            );
            let coda = &atteso[atteso.len() - visti.len()..];
            assert_eq!(
                visti,
                coda.to_vec(),
                "after appending {n} the cache must show the most recent tokens"
            );
        }
    }

    /// A KV segment and a contiguous buffer take from the device the bytes the
    /// allocator counts for them.
    ///
    /// The slot here is 576 bytes, so no buffer of it is a power of two long:
    /// drawn from candle's pool, which rounds every size up to one, a segment
    /// of 46080 bytes held 65536 and the ceiling the pool was granted counted
    /// only the first figure.
    #[cfg(feature = "metal")]
    #[test]
    fn the_kv_buffers_take_the_bytes_the_allocator_counts() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let held = |t: &Tensor| -> usize {
            let (storage, _) = t.storage_and_layout();
            match &*storage {
                candle_core::Storage::Metal(m) => m.buffer().length(),
                _ => unreachable!("the tensor is on Metal"),
            }
        };
        const SLOT: usize = 3 * 96 * 2;
        let alloc = BlockAllocator::growing(
            PoolSpec {
                max_blocks: 8,
                segment_blocks: 5,
                block_size: 16,
                n_kv_heads: 3,
                head_dim: 96,
                dtype: DType::BF16,
                quantizer: None,
            },
            &dev,
        )?;
        let KvPool::Full {
            segments_k,
            segments_v,
        } = &alloc.pool
        else {
            unreachable!("no quantizer was asked for");
        };
        for segment in segments_k.iter().chain(segments_v) {
            assert_eq!(held(segment), 5 * 16 * SLOT);
        }
        assert_eq!(alloc.pool_bytes(), 2 * 5 * 16 * SLOT);

        let cache = PagedKvCache::new(Arc::new(Mutex::new(alloc)));
        let (k, v, cap) = cache.acquire_contig(100)?;
        assert_eq!(held(&k), cap * SLOT);
        assert_eq!(held(&v), cap * SLOT);
        Ok(())
    }

    /// Contract: on Metal, a single-KV-head windowed cache that folds its live
    /// tokens back over themselves still shows the tokens it was given.
    ///
    /// candle's Metal `copy` shares the buffer it is asked to copy, so the fold
    /// was a blit whose source and destination overlapped in one buffer, and
    /// what it left there depended on the GPU. With the 16-token margin the
    /// overlap fell on tokens no window read; with the grid's margin it reached
    /// the window, and Gemma 4 E2B gave the same 1262-token prompt five
    /// different first logprobs in ten requests.
    #[cfg(feature = "metal")]
    #[test]
    fn a_fold_over_itself_keeps_the_tokens_on_metal() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        const W: usize = 512;
        const DIM: usize = 256;
        const LAYERS: usize = 28;
        let token = |next: usize, n: usize| -> Tensor {
            let vals: Vec<f32> = (next..next + n)
                .flat_map(|t| (0..DIM).map(move |c| ((t * 7 + c) % 4093) as f32))
                .collect();
            Tensor::from_vec(vals, (1, 1, n, DIM), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        for round in 0..24 {
            let mut caches: Vec<PagedKvCache> = (0..LAYERS)
                .map(|_| {
                    PagedKvCache::new(Arc::new(Mutex::new(
                        BlockAllocator::growing(
                            PoolSpec {
                                max_blocks: 256,
                                segment_blocks: 256,
                                block_size: 16,
                                n_kv_heads: 1,
                                head_dim: DIM,
                                dtype: DType::BF16,
                                quantizer: None,
                            },
                            &dev,
                        )
                        .unwrap()
                        .with_sliding_window(Some(W)),
                    )))
                })
                .collect();
            let mut next = 0usize;
            let mut seen = Vec::new();
            for n in [512usize, 512, 238] {
                let t = token(next, n);
                next += n;
                seen = caches
                    .iter_mut()
                    .map(|c| c.append(&t, &t).unwrap())
                    .collect();
            }
            for (layer, (k, v)) in seen.iter().enumerate() {
                let held = k.dim(2).unwrap();
                assert!(held >= W, "round {round}: shorter than the window");
                let want = token(next - held, held)
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for (nome, got) in [("k", k), ("v", v)] {
                    let got: Vec<f32> = got
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let bad = (0..held)
                        .find(|&j| got[j * DIM..(j + 1) * DIM] != want[j * DIM..(j + 1) * DIM]);
                    assert_eq!(
                        bad, None,
                        "round {round}, layer {layer}, {nome}: a slot of the {held} held shows another token"
                    );
                }
            }
        }
    }

    /// Contract: a windowed cache always shows the last `window` tokens, exactly
    /// those and exactly their values, however the tokens arrived.
    ///
    /// A layer with a sliding window can never read further back than the
    /// window, so its buffer holds the window instead of the whole sequence:
    /// bounded memory whatever the context, where before it grew with every
    /// token and, on a 12B checkpoint at a few thousand tokens, took gigabytes
    /// of a device that had none to spare. The buffer that backs it is larger
    /// than the window and the live tokens walk along it, so this drives the
    /// sequence far enough to fold back to the front many times over, in chunks
    /// of every shape a prompt and a decode produce.
    #[test]
    fn a_windowed_cache_shows_exactly_the_last_window_tokens() {
        const W: usize = 12;
        const HEADS: usize = 2;
        const DIM: usize = 4;

        for seed in 0u64..24 {
            let mut rng = Rng::new(seed ^ 0xF1_0E_57);
            let alloc = Arc::new(Mutex::new(
                BlockAllocator::growing(
                    PoolSpec {
                        max_blocks: 256,
                        segment_blocks: 256,
                        block_size: 4,
                        n_kv_heads: HEADS,
                        head_dim: DIM,
                        dtype: DType::F32,
                        quantizer: None,
                    },
                    &Device::Cpu,
                )
                .unwrap()
                .with_sliding_window(Some(W)),
            ));
            let mut cache = PagedKvCache::new(alloc);
            let dev = Device::Cpu;
            let mut appended: Vec<f32> = Vec::new();

            let mut next_token = 0f32;
            let mut n_max = 1usize;
            while appended.len() < 200 {
                let n = match rng.between(0, 3) {
                    0 => 1,
                    1 => rng.between(1, 5),
                    2 => rng.between(5, 20),
                    _ => rng.between(1, 3),
                };
                n_max = n_max.max(n);
                let vals: Vec<f32> = (0..n)
                    .flat_map(|i| vec![next_token + i as f32; HEADS * DIM])
                    .collect();
                let mut laid = vec![0f32; HEADS * n * DIM];
                for t in 0..n {
                    for h in 0..HEADS {
                        for d in 0..DIM {
                            laid[h * n * DIM + t * DIM + d] = vals[t * HEADS * DIM];
                        }
                    }
                }
                let k = Tensor::from_vec(laid.clone(), (1, HEADS, n, DIM), &dev).unwrap();
                let v = Tensor::from_vec(laid, (1, HEADS, n, DIM), &dev).unwrap();
                let (kk, vv) = cache.append(&k, &v).unwrap();
                for i in 0..n {
                    appended.push(next_token + i as f32);
                }
                next_token += n as f32;

                let dovuti = (W + n - 1).min(appended.len());
                for (nome, t) in [("K", &kk), ("V", &vv)] {
                    let shown = t.dim(2).unwrap();
                    assert!(
                        shown >= dovuti && shown <= appended.len(),
                        "seed {seed}: {nome} shows {shown} tokens, needs at least {dovuti} of {}",
                        appended.len()
                    );
                    let atteso: Vec<f32> =
                        appended.iter().rev().take(shown).rev().copied().collect();
                    let got: Vec<f32> = t
                        .narrow(1, 1, 1)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    for (j, want) in atteso.iter().enumerate() {
                        for d in 0..DIM {
                            assert_eq!(
                                got[j * DIM + d],
                                *want,
                                "seed {seed}: {nome} token {j} of the window is {} not {want}",
                                got[j * DIM + d]
                            );
                        }
                    }
                }
                let (ck, _) = cache.current().unwrap();
                assert_eq!(ck.dim(2).unwrap(), kk.dim(2).unwrap());
                assert!(
                    kk.dim(2).unwrap() <= contig_buf_capacity(W + n_max - 1 + WINDOW_KEEP_MARGIN),
                    "seed {seed}: the cache kept {} tokens after {} in the sequence, which is not \
                     bounded by the window",
                    kk.dim(2).unwrap(),
                    appended.len()
                );
            }

            let before = cache.num_tokens();
            cache.truncate_to(before - 3).unwrap();
            appended.truncate(before - 3);
            let (kk, _) = cache.current().unwrap();
            assert!(
                kk.dim(2).unwrap() >= W.min(appended.len()),
                "seed {seed}: the window came up short after a rollback: {} tokens",
                kk.dim(2).unwrap()
            );
            let got: Vec<f32> = kk
                .narrow(1, 0, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let atteso: Vec<f32> = appended
                .iter()
                .rev()
                .take(kk.dim(2).unwrap())
                .rev()
                .copied()
                .collect();
            for (j, want) in atteso.iter().enumerate() {
                assert_eq!(
                    got[j * DIM],
                    *want,
                    "seed {seed}: after the rollback token {j} of the window is wrong"
                );
            }
        }
    }

    fn make_allocator(num_blocks: usize, block_size: usize) -> SharedBlockAllocator {
        Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: num_blocks,
                    segment_blocks: num_blocks,
                    block_size,
                    n_kv_heads: 2,
                    head_dim: 4,
                    dtype: DType::F32,
                    quantizer: None,
                },
                &Device::Cpu,
            )
            .unwrap(),
        ))
    }

    /// A pseudo-random source with the seed in hand, so a failure reproduces by
    /// rerunning the same seed.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
        }

        fn between(&mut self, lo: usize, hi: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((self.0 >> 33) as usize) % (hi - lo + 1)
        }
    }

    /// Contract: blocks are conserved. Whatever sequence of allocations, shares
    /// and frees it is put through, the allocator's free count plus the blocks
    /// callers hold equals its capacity, and a block is never handed out twice
    /// while someone still holds it.
    ///
    /// Both halves matter to correctness rather than tidiness: a leaked block
    /// shrinks the pool until the server stops admitting work, and a block
    /// handed to two sequences at once mixes one sequence's attention into
    /// another's, which reads as a model that has lost its mind rather than as
    /// a bug.
    #[test]
    fn fuzz_blocks_are_conserved() {
        for seed in 0u64..64 {
            let mut rng = Rng::new(seed);
            let capacity = rng.between(4, 64);
            let alloc = make_allocator(capacity, DEFAULT_BLOCK_SIZE);
            let mut a = alloc.lock().unwrap();

            // How many outstanding references each block id has.
            let mut held: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::new();

            for step in 0..256 {
                let outstanding: usize = held.len();
                assert_eq!(
                    a.num_free() + outstanding,
                    capacity,
                    "seed {seed} step {step}: {} free plus {outstanding} held is not {capacity}",
                    a.num_free()
                );

                match rng.between(0, 3) {
                    0 | 1 => {
                        if let Ok(id) = a.allocate() {
                            assert!(
                                !held.contains_key(&id),
                                "seed {seed} step {step}: block {id} handed out while still held"
                            );
                            held.insert(id, 1);
                        } else {
                            assert_eq!(
                                a.num_free(),
                                0,
                                "seed {seed} step {step}: allocation refused with blocks free"
                            );
                        }
                    }
                    2 => {
                        let ids: Vec<usize> = held.keys().copied().collect();
                        if let Some(&id) = ids.get(rng.between(0, ids.len().max(1) - 1)) {
                            a.share(id);
                            *held.get_mut(&id).unwrap() += 1;
                        }
                    }
                    _ => {
                        let ids: Vec<usize> = held.keys().copied().collect();
                        if let Some(&id) = ids.get(rng.between(0, ids.len().max(1) - 1)) {
                            a.free(id);
                            let refs = held.get_mut(&id).unwrap();
                            *refs -= 1;
                            if *refs == 0 {
                                held.remove(&id);
                            }
                        }
                    }
                }
            }

            for (id, refs) in held {
                for _ in 0..refs {
                    a.free(id);
                }
            }
            assert_eq!(
                a.num_free(),
                capacity,
                "seed {seed}: pool did not come back"
            );
        }
    }

    #[test]
    fn allocator_alloc_free() {
        let alloc = make_allocator(4, 2);
        assert_eq!(alloc.lock().unwrap().num_free(), 4);

        let b0 = alloc.lock().unwrap().allocate().unwrap();
        let b1 = alloc.lock().unwrap().allocate().unwrap();
        let b2 = alloc.lock().unwrap().allocate().unwrap();
        let b3 = alloc.lock().unwrap().allocate().unwrap();
        assert_eq!(alloc.lock().unwrap().num_free(), 0);
        assert!(alloc.lock().unwrap().allocate().is_err());

        alloc.lock().unwrap().free(b1);
        assert_eq!(alloc.lock().unwrap().num_free(), 1);
        let b1_again = alloc.lock().unwrap().allocate().unwrap();
        assert_eq!(b1_again, b1);

        alloc.lock().unwrap().free(b0);
        alloc.lock().unwrap().free(b1_again);
        alloc.lock().unwrap().free(b2);
        alloc.lock().unwrap().free(b3);
        assert_eq!(alloc.lock().unwrap().num_free(), 4);
    }

    #[test]
    fn truncate_to_frees_blocks_and_preserves_prefix() {
        let alloc = make_allocator(8, 2); // block_size = 2
        let mut cache = PagedKvCache::new(Arc::clone(&alloc));
        let dev = Device::Cpu;

        // 6 tokens => 3 blocks.
        let k = Tensor::randn(0f32, 1., (1, 2, 6, 4), &dev).unwrap();
        let v = Tensor::randn(0f32, 1., (1, 2, 6, 4), &dev).unwrap();
        let (k_full, _) = cache.append(&k, &v).unwrap();
        assert_eq!(cache.table.num_tokens, 6);
        let free_before = alloc.lock().unwrap().num_free();

        // Roll back to 3 tokens => needs 2 blocks => frees exactly 1.
        cache.truncate_to(3).unwrap();
        assert_eq!(cache.table.num_tokens, 3);
        assert_eq!(alloc.lock().unwrap().num_free(), free_before + 1);

        let (k_trunc, _) = cache.current().unwrap();
        assert_eq!(k_trunc.dim(2).unwrap(), 3);
        let orig3 = k_full.narrow(2, 0, 3).unwrap();
        let diff = (&k_trunc - &orig3)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-6,
            "kept K must match original prefix: diff={diff}"
        );

        // Re-append after truncation continues correctly.
        let k2 = Tensor::randn(0f32, 1., (1, 2, 2, 4), &dev).unwrap();
        let v2 = Tensor::randn(0f32, 1., (1, 2, 2, 4), &dev).unwrap();
        let (k5, _) = cache.append(&k2, &v2).unwrap();
        assert_eq!(k5.dim(2).unwrap(), 5);
        assert_eq!(cache.table.num_tokens, 5);

        // truncate_to a no-op when n >= current length.
        cache.truncate_to(99).unwrap();
        assert_eq!(cache.table.num_tokens, 5);
    }

    #[test]
    fn paged_cache_matches_naive_cat() {
        let alloc = make_allocator(8, 2);
        let mut cache = PagedKvCache::new(alloc);
        let dev = Device::Cpu;

        let k1 = Tensor::randn(0f32, 1., (1, 2, 5, 4), &dev).unwrap();
        let v1 = Tensor::randn(0f32, 1., (1, 2, 5, 4), &dev).unwrap();
        let (k_out, v_out) = cache.append(&k1, &v1).unwrap();
        assert_eq!(k_out.dims(), &[1, 2, 5, 4]);
        assert_eq!(v_out.dims(), &[1, 2, 5, 4]);

        let k1_gathered = k_out.squeeze(0).unwrap().transpose(0, 1).unwrap();
        let k1_flat = k1.squeeze(0).unwrap().transpose(0, 1).unwrap();
        let diff = (k1_gathered - k1_flat)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-6, "prefill K mismatch: diff={diff}");

        let mut naive_k = k1.clone();
        let mut naive_v = v1.clone();
        for _ in 0..3 {
            let k_new = Tensor::randn(0f32, 1., (1, 2, 1, 4), &dev).unwrap();
            let v_new = Tensor::randn(0f32, 1., (1, 2, 1, 4), &dev).unwrap();
            let (k_paged, v_paged) = cache.append(&k_new, &v_new).unwrap();

            naive_k = Tensor::cat(&[&naive_k, &k_new], 2).unwrap();
            naive_v = Tensor::cat(&[&naive_v, &v_new], 2).unwrap();

            let dk = (&k_paged - &naive_k)
                .unwrap()
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let dv = (&v_paged - &naive_v)
                .unwrap()
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(dk < 1e-6, "decode K mismatch: diff={dk}");
            assert!(dv < 1e-6, "decode V mismatch: diff={dv}");
        }
        assert_eq!(k_out.device().location(), dev.location());
    }

    #[test]
    fn prepopulated_prefix_is_preserved_on_first_append() {
        let alloc = make_allocator(8, 2);
        let dev = Device::Cpu;

        let mut source = PagedKvCache::new(Arc::clone(&alloc));
        let prefix_k =
            Tensor::from_vec((0..16).map(|x| x as f32).collect(), (1, 2, 2, 4), &dev).unwrap();
        let prefix_v =
            Tensor::from_vec((100..116).map(|x| x as f32).collect(), (1, 2, 2, 4), &dev).unwrap();
        let _ = source.append(&prefix_k, &prefix_v).unwrap();
        source.flush_pending().unwrap();
        let prefix_block_id = source.block_id_at(0).unwrap();

        let mut cache = PagedKvCache::new(Arc::clone(&alloc));
        cache.prepopulate_block(prefix_block_id);
        cache.set_num_tokens(2);

        let new_k =
            Tensor::from_vec((200..208).map(|x| x as f32).collect(), (1, 2, 1, 4), &dev).unwrap();
        let new_v =
            Tensor::from_vec((300..308).map(|x| x as f32).collect(), (1, 2, 1, 4), &dev).unwrap();

        let (k_out, v_out) = cache.append(&new_k, &new_v).unwrap();
        assert_eq!(k_out.dims(), &[1, 2, 3, 4]);
        assert_eq!(v_out.dims(), &[1, 2, 3, 4]);

        let expected_k = Tensor::cat(&[&prefix_k, &new_k], 2).unwrap();
        let expected_v = Tensor::cat(&[&prefix_v, &new_v], 2).unwrap();

        let dk = (&k_out - &expected_k)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let dv = (&v_out - &expected_v)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();

        assert!(dk < 1e-4, "prefix K corrupted after append: {dk}");
        assert!(dv < 1e-4, "prefix V corrupted after append: {dv}");
    }

    /// Contract: a prompt whose blocks run across a segment boundary is
    /// written whole and reads back whole.
    ///
    /// Consecutive blocks are written as one run, and the pool is held in
    /// segments; a run that crossed from the last block of one segment into
    /// the first of the next was written into the first segment alone and
    /// failed there, which aborted every request in the batch. The free list
    /// hands out consecutive ascending ids after a sequence retires, so every
    /// model hit this once a few prompts had come and gone.
    #[test]
    fn a_run_across_a_segment_boundary_is_written_whole() {
        let alloc = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 8,
                    segment_blocks: 4,
                    block_size: 4,
                    n_kv_heads: 1,
                    head_dim: 4,
                    dtype: DType::F32,
                    quantizer: None,
                },
                &Device::Cpu,
            )
            .unwrap(),
        ));
        {
            let mut a = alloc.lock().unwrap();
            for _ in 0..8 {
                a.allocate().unwrap();
            }
            for id in [0usize, 1, 6, 7, 5, 4, 3, 2] {
                a.free(id);
            }
        }
        let mut cache = PagedKvCache::new(Arc::clone(&alloc));
        let values: Vec<f32> = (0..16 * 4).map(|i| (i / 4) as f32).collect();
        let k = Tensor::from_vec(values.clone(), (1, 1, 16, 4), &Device::Cpu).unwrap();
        cache.append(&k, &k).unwrap();
        assert_eq!(
            (0..4)
                .map(|i| cache.block_id_at(i).unwrap())
                .collect::<Vec<_>>(),
            vec![2, 3, 4, 5],
            "the blocks straddle the two segments of four blocks"
        );
        cache.flush_pending().unwrap();

        let slots = Tensor::from_vec((8u32..24).collect::<Vec<_>>(), (16,), &Device::Cpu).unwrap();
        let (back, _) = alloc.lock().unwrap().gather(&slots).unwrap();
        let back: Vec<f32> = back.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(back, values, "every token of the run is in the pool");
    }

    /// A prefill that announced its length takes one buffer at its first
    /// chunk and keeps it; one that did not outgrows a buffer at each chunk
    /// and retires it.
    #[test]
    fn a_prefill_announced_keeps_one_buffer_for_all_its_chunks() -> Result<()> {
        let dev = Device::Cpu;
        let chunk = || -> Result<Tensor> { Tensor::zeros((1, 2, 1000, 4), DType::F32, &dev) };
        let caps_of = |announced: bool| -> Result<(usize, usize)> {
            let alloc = make_allocator(256, 16);
            let mut cache = PagedKvCache::new(Arc::clone(&alloc));
            if announced {
                cache.expect_tokens(3000);
            }
            for _ in 0..3 {
                cache.append(&chunk()?, &chunk()?)?;
            }
            let cap = cache.contig_k.as_ref().expect("three chunks in").dim(2)?;
            Ok((cap, alloc.lock().unwrap().contig_pool_len()))
        };
        assert_eq!(caps_of(true)?, (contig_buf_capacity(3000), 0));
        let (_, retired) = caps_of(false)?;
        assert!(
            retired > 0,
            "the chunks fit the first buffer: nothing tested"
        );
        Ok(())
    }

    #[test]
    fn clear_returns_blocks() {
        let alloc = make_allocator(4, 2);
        let mut cache = PagedKvCache::new(Arc::clone(&alloc));
        let dev = Device::Cpu;

        let k = Tensor::zeros((1, 2, 4, 4), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 2, 4, 4), DType::F32, &dev).unwrap();
        cache.append(&k, &v).unwrap();
        assert_eq!(alloc.lock().unwrap().num_free(), 2);

        cache.clear();
        assert_eq!(alloc.lock().unwrap().num_free(), 4);
    }

    #[test]
    fn exhaustion_error() {
        let alloc = make_allocator(2, 2);
        let mut cache = PagedKvCache::new(alloc);
        let dev = Device::Cpu;

        let k = Tensor::zeros((1, 2, 4, 4), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 2, 4, 4), DType::F32, &dev).unwrap();
        cache.append(&k, &v).unwrap();

        let k1 = Tensor::zeros((1, 2, 1, 4), DType::F32, &dev).unwrap();
        let v1 = Tensor::zeros((1, 2, 1, 4), DType::F32, &dev).unwrap();
        assert!(cache.append(&k1, &v1).is_err());
    }

    #[test]
    fn contig_buffer_is_recycled_across_sequences() {
        let alloc = make_allocator(8, 2);
        let dev = Device::Cpu;

        assert_eq!(alloc.lock().unwrap().contig_pool_len(), 0);

        let mut cache_a = PagedKvCache::new(Arc::clone(&alloc));
        let k = Tensor::zeros((1, 2, 4, 4), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 2, 4, 4), DType::F32, &dev).unwrap();
        cache_a.append(&k, &v).unwrap();
        assert_eq!(alloc.lock().unwrap().contig_pool_len(), 0);

        cache_a.clear();
        assert_eq!(alloc.lock().unwrap().contig_pool_len(), 1);
        let pooled_cap = alloc.lock().unwrap().contig_pool_capacities()[0];
        assert!(pooled_cap >= 4);

        let mut cache_b = PagedKvCache::new(Arc::clone(&alloc));
        let k = Tensor::zeros((1, 2, 3, 4), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 2, 3, 4), DType::F32, &dev).unwrap();
        cache_b.append(&k, &v).unwrap();
        assert_eq!(
            alloc.lock().unwrap().contig_pool_len(),
            0,
            "second sequence should have drained the pool"
        );
    }

    /// Contract: a byte budget shared by the layers bounds what their pools
    /// keep together; past it a pool drops its largest buffers first and a
    /// buffer that would not fit even an emptied pool is not kept, while a
    /// buffer taken back out returns its bytes.
    #[test]
    fn a_shared_byte_budget_bounds_the_pools_across_layers() {
        let per_token = 2 * 2 * 4 * 4;
        let budget = ContigBudget::new(100 * per_token);
        let layer_a = make_allocator(64, 2);
        let layer_b = make_allocator(64, 2);
        layer_a
            .lock()
            .unwrap()
            .set_contig_budget(Arc::clone(&budget));
        layer_b
            .lock()
            .unwrap()
            .set_contig_budget(Arc::clone(&budget));
        let retire = |alloc: &SharedBlockAllocator, cap: usize| {
            let k = Tensor::zeros((1, 2, cap, 4), DType::F32, &Device::Cpu).unwrap();
            let v = Tensor::zeros((1, 2, cap, 4), DType::F32, &Device::Cpu).unwrap();
            alloc.lock().unwrap().release_contig_buffer(k, v, cap);
        };

        retire(&layer_a, 60);
        assert_eq!(budget.held_bytes(), 60 * per_token);
        retire(&layer_b, 60);
        assert_eq!(
            budget.held_bytes(),
            60 * per_token,
            "no room: dropped, not kept"
        );
        assert_eq!(layer_b.lock().unwrap().contig_pool_len(), 0);
        retire(&layer_b, 30);
        assert_eq!(budget.held_bytes(), 90 * per_token);
        retire(&layer_a, 50);
        assert_eq!(
            layer_a.lock().unwrap().contig_pool_capacities(),
            vec![50],
            "the largest of this layer went to make room"
        );
        assert_eq!(budget.held_bytes(), 80 * per_token);

        let taken = layer_b
            .lock()
            .unwrap()
            .take_contig_buffer(10)
            .expect("the 30");
        assert_eq!(taken.2, 30);
        assert_eq!(budget.held_bytes(), 50 * per_token);
    }

    #[test]
    fn contig_pool_evicts_smallest_on_overflow() {
        let alloc = make_allocator(64, 2);
        {
            let mut a = alloc.lock().unwrap();
            for cap in [10usize, 50, 30, 100, 70] {
                let k = Tensor::zeros((1, 2, cap, 4), DType::F32, &Device::Cpu).unwrap();
                let v = Tensor::zeros((1, 2, cap, 4), DType::F32, &Device::Cpu).unwrap();
                a.release_contig_buffer(k, v, cap);
            }
        }
        // MAX_POOL_BUFFERS = 4: smallest (10) evicted, remainder sorted ascending.
        let caps = alloc.lock().unwrap().contig_pool_capacities();
        assert_eq!(caps, vec![30, 50, 70, 100]);
    }

    #[test]
    fn contig_pool_take_picks_smallest_fit() {
        let alloc = make_allocator(64, 2);
        {
            let mut a = alloc.lock().unwrap();
            for cap in [32usize, 64, 256] {
                let k = Tensor::zeros((1, 2, cap, 4), DType::F32, &Device::Cpu).unwrap();
                let v = Tensor::zeros((1, 2, cap, 4), DType::F32, &Device::Cpu).unwrap();
                a.release_contig_buffer(k, v, cap);
            }
        }
        let mut a = alloc.lock().unwrap();
        let (_, _, cap) = a.take_contig_buffer(50).expect("expected hit");
        assert_eq!(cap, 64);
        let (_, _, cap) = a.take_contig_buffer(200).expect("expected hit");
        assert_eq!(cap, 256);
        assert!(a.take_contig_buffer(100).is_none());
        let (_, _, cap) = a.take_contig_buffer(16).expect("expected hit");
        assert_eq!(cap, 32);
    }

    #[test]
    fn contig_buffer_growth_retires_old_to_pool() {
        let alloc = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 256,
                    segment_blocks: 256,
                    block_size: 4,
                    n_kv_heads: 2,
                    head_dim: 4,
                    dtype: DType::F32,
                    quantizer: None,
                },
                &Device::Cpu,
            )
            .unwrap(),
        ));
        let dev = Device::Cpu;
        let mut cache = PagedKvCache::new(Arc::clone(&alloc));

        let k = Tensor::zeros((1, 2, 32, 4), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 2, 32, 4), DType::F32, &dev).unwrap();
        cache.append(&k, &v).unwrap();
        let first_cap = contig_buf_capacity(32);
        assert_eq!(alloc.lock().unwrap().contig_pool_len(), 0);

        let big_k = Tensor::zeros((1, 2, 50, 4), DType::F32, &dev).unwrap();
        let big_v = Tensor::zeros((1, 2, 50, 4), DType::F32, &dev).unwrap();
        cache.append(&big_k, &big_v).unwrap();

        let caps = alloc.lock().unwrap().contig_pool_capacities();
        assert_eq!(caps.len(), 1, "growth path must retire the old buffer");
        assert_eq!(caps[0], first_cap);
    }

    /// Contract: what a quantized cache writes into its pool for a prompt is
    /// what the pool hands back for that prompt's slots, to the last
    /// quantized value.
    ///
    /// The first request never reads the pool, it reads the buffer the tokens
    /// were appended to; the second request, hitting the prefix cache, is
    /// built from the pool alone. Every model whose cache was quantized
    /// answered the first request and garbage to the second, so the two ends
    /// of this round trip are compared against the quantizer applied directly,
    /// which isolates the plumbing from the loss the quantization itself has.
    #[test]
    fn a_quantized_pool_hands_back_the_prompt_it_was_given() {
        let dev = Device::Cpu;
        const HEADS: usize = 2;
        const DIM: usize = 64;
        const T: usize = 40;
        let q = Arc::new(super::super::kv_quant::KvQuantizer::new_with_qjl(
            4, DIM, true,
        ));
        let alloc = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 64,
                    segment_blocks: 64,
                    block_size: 4,
                    n_kv_heads: HEADS,
                    head_dim: DIM,
                    dtype: DType::F32,
                    quantizer: Some(q.clone()),
                },
                &dev,
            )
            .unwrap(),
        ));
        let mut cache = PagedKvCache::new(alloc.clone());
        let value =
            |t: usize, h: usize, d: usize| -> f32 { ((t * 7 + h * 3 + d) % 23) as f32 * 0.1 - 1.1 };
        let mut laid = vec![0f32; HEADS * T * DIM];
        for h in 0..HEADS {
            for t in 0..T {
                for d in 0..DIM {
                    laid[(h * T + t) * DIM + d] = value(t, h, d);
                }
            }
        }
        let k = Tensor::from_vec(laid.clone(), (1, HEADS, T, DIM), &dev).unwrap();
        let v = (&k * 0.5).unwrap();
        cache.append(&k, &v).unwrap();
        cache.flush_pending().unwrap();

        let slots: Vec<u32> = cache.table.cached_slots[..T].to_vec();
        let idx = Tensor::from_vec(slots, (T,), &dev).unwrap();
        let (gk, gv) = alloc.lock().unwrap().gather(&idx).unwrap();
        let gk: Vec<f32> = gk.flatten_all().unwrap().to_vec1().unwrap();
        let gv: Vec<f32> = gv.flatten_all().unwrap().to_vec1().unwrap();

        for h in 0..HEADS {
            for t in 0..T {
                let row: Vec<f32> = (0..DIM).map(|d| value(t, h, d)).collect();
                let (pk, nk, rk) = q.quantize_key(&row);
                let expected_k = q.dequantize_key(&pk, nk, rk);
                let row_v: Vec<f32> = row.iter().map(|x| x * 0.5).collect();
                let (pv, nv) = q.quantize(&row_v);
                let expected_v = q.dequantize(&pv, nv);
                let at = (h * T + t) * DIM;
                assert_eq!(
                    &gk[at..at + DIM],
                    &expected_k[..],
                    "key of token {t} head {h}"
                );
                assert_eq!(
                    &gv[at..at + DIM],
                    &expected_v[..],
                    "value of token {t} head {h}"
                );
            }
        }
    }

    /// Contract: a sequence that starts from blocks another sequence filled
    /// reads them back the way the pool stored them, quantized pool included,
    /// on the device and in the dtype the engine uses.
    #[test]
    fn a_quantized_prefix_is_read_back_by_the_sequence_that_reuses_it() {
        quantized_prefix_round_trip(Device::Cpu, DType::F32);
        if let Ok(metal) = Device::new_metal(0) {
            quantized_prefix_round_trip(metal, DType::BF16);
        }
    }

    fn quantized_prefix_round_trip(dev: Device, dtype: DType) {
        const HEADS: usize = 2;
        const DIM: usize = 64;
        const BS: usize = 4;
        const T: usize = 12;
        let q = Arc::new(super::super::kv_quant::KvQuantizer::new_with_qjl(
            4, DIM, true,
        ));
        let alloc = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 16,
                    segment_blocks: 16,
                    block_size: BS,
                    n_kv_heads: HEADS,
                    head_dim: DIM,
                    dtype,
                    quantizer: Some(q.clone()),
                },
                &dev,
            )
            .unwrap(),
        ));
        let value =
            |t: usize, h: usize, d: usize| -> f32 { ((t * 7 + h * 3 + d) % 23) as f32 * 0.1 - 1.1 };
        let mut laid = vec![0f32; HEADS * T * DIM];
        for h in 0..HEADS {
            for t in 0..T {
                for d in 0..DIM {
                    laid[(h * T + t) * DIM + d] = value(t, h, d);
                }
            }
        }
        let k = Tensor::from_vec(laid, (1, HEADS, T, DIM), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let v = (&k * 0.5).unwrap();
        let mut source = PagedKvCache::new(Arc::clone(&alloc));
        source.append(&k, &v).unwrap();
        source.flush_pending().unwrap();

        let mut cache = PagedKvCache::new(Arc::clone(&alloc));
        for b in 0..T / BS {
            cache.prepopulate_block(source.block_id_at(b).unwrap());
        }
        cache.set_num_tokens(T);
        let new_k = Tensor::ones((1, HEADS, 1, DIM), dtype, &dev).unwrap();
        let (k_out, _v_out) = cache.append(&new_k, &new_k).unwrap();
        assert_eq!(k_out.dims(), &[1, HEADS, T + 1, DIM]);
        let got: Vec<f32> = k_out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        for h in 0..HEADS {
            for t in 0..T {
                let row: Vec<f32> = (0..DIM).map(|d| value(t, h, d)).collect();
                let rounded: Vec<f32> = Tensor::from_vec(row.clone(), DIM, &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                let (pk, nk, rk) = q.quantize_key(&rounded);
                let expected = q.dequantize_key(&pk, nk, rk);
                let at = (h * (T + 1) + t) * DIM;
                let worst = got[at..at + DIM]
                    .iter()
                    .zip(&expected)
                    .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                assert!(
                    worst < 2e-2,
                    "{dtype:?} on {:?}: token {t} head {h}: worst difference {worst}",
                    dev.location()
                );
            }
        }
    }

    /// Contract: the second sequence a quantized pool serves reads its own
    /// tokens, not the first sequence's.
    #[test]
    fn a_second_sequence_on_a_quantized_pool_reads_its_own_tokens() {
        for (dev, dtype) in [
            (Device::Cpu, DType::F32),
            (Device::new_metal(0).unwrap_or(Device::Cpu), DType::BF16),
        ] {
            const HEADS: usize = 2;
            const DIM: usize = 64;
            const T: usize = 20;
            let q = Arc::new(super::super::kv_quant::KvQuantizer::new_with_qjl(
                4, DIM, false,
            ));
            let alloc = Arc::new(Mutex::new(
                BlockAllocator::growing(
                    PoolSpec {
                        max_blocks: 64,
                        segment_blocks: 64,
                        block_size: 4,
                        n_kv_heads: HEADS,
                        head_dim: DIM,
                        dtype,
                        quantizer: Some(q),
                    },
                    &dev,
                )
                .unwrap(),
            ));
            let prompt = |salt: f32| -> Tensor {
                let v: Vec<f32> = (0..HEADS * T * DIM)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.1 + salt)
                    .collect();
                Tensor::from_vec(v, (1, HEADS, T, DIM), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let a = prompt(0.0);
            let mut first = PagedKvCache::new(Arc::clone(&alloc));
            first.append(&a, &a).unwrap();
            first.flush_pending().unwrap();
            first.clear();

            let b = prompt(3.0);
            let mut second = PagedKvCache::new(Arc::clone(&alloc));
            let (k_out, _) = second.append(&b, &b).unwrap();
            second.flush_pending().unwrap();
            let got: Vec<f32> = k_out
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let want: Vec<f32> = b
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                worst < 1e-3,
                "{dtype:?} on {:?}: the second sequence read something else, worst {worst}",
                dev.location()
            );
            let (k_cur, _) = second.current().unwrap();
            let got: Vec<f32> = k_cur
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                worst < 1e-3,
                "{dtype:?} on {:?}: current() of the second sequence is wrong, worst {worst}",
                dev.location()
            );
        }
    }

    #[test]
    fn quantized_pool_reduces_memory() {
        let q = Arc::new(super::super::kv_quant::KvQuantizer::new_with_qjl(
            4, 64, true,
        ));
        let alloc_q = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 4,
                    segment_blocks: 4,
                    block_size: 2,
                    n_kv_heads: 2,
                    head_dim: 64,
                    dtype: DType::F32,
                    quantizer: Some(q),
                },
                &Device::Cpu,
            )
            .unwrap(),
        ));
        let alloc_f = Arc::new(Mutex::new(
            BlockAllocator::growing(
                PoolSpec {
                    max_blocks: 4,
                    segment_blocks: 4,
                    block_size: 2,
                    n_kv_heads: 2,
                    head_dim: 64,
                    dtype: DType::F32,
                    quantizer: None,
                },
                &Device::Cpu,
            )
            .unwrap(),
        ));
        let q_bytes = alloc_q.lock().unwrap().pool_bytes();
        let f_bytes = alloc_f.lock().unwrap().pool_bytes();
        assert!(
            q_bytes < f_bytes / 3,
            "quantized pool not smaller: q={q_bytes} f={f_bytes}"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod available_memory_tests {
    use super::available_bytes_in;

    /// Contract: the larger of the inactive pages and the file cache counts
    /// as available, so a checkpoint just downloaded, whose cache pages are
    /// still active, does not read as memory in use, and a desktop whose idle
    /// memory outweighs its cache keeps the reading it had; a report without
    /// the cache line falls back to the inactive pages.
    #[test]
    fn the_file_cache_counts_as_available_memory() {
        let report = |file_backed: &str| {
            format!(
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
Pages free:                                   100.\n\
Pages active:                                 2000.\n\
Pages inactive:                               300.\n\
Pages speculative:                            10.\n\
Pages wired down:                             500.\n\
Pages purgeable:                              5.\n\
{file_backed}Anonymous pages:                              800.\n"
            )
        };
        let after_a_download = report("File-backed pages:                            1500.\n");
        assert_eq!(
            available_bytes_in(&after_a_download),
            Some((100 + 10 + 5 + 1500) * 16384)
        );
        let idle_desktop = report("File-backed pages:                            200.\n");
        assert_eq!(
            available_bytes_in(&idle_desktop),
            Some((100 + 10 + 5 + 300) * 16384)
        );
        let older = report("");
        assert_eq!(
            available_bytes_in(&older),
            Some((100 + 10 + 5 + 300) * 16384)
        );
    }
}
