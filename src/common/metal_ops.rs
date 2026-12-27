//! Metal-accelerated kernels behind candle's `CustomOp`/`InplaceOp` traits.
//!
//! Each op stays inside the normal candle tensor graph: the Rust side
//! validates shapes and dtypes, picks a kernel variant, and encodes one
//! dispatch onto the device's shared command encoder. Kernels come either
//! from candle-metal-kernels (SDPA, RMSNorm, softmax, RoPE) or from the
//! project's own sources (`ffn_kernels.metal`, `flash_attn.metal`,
//! `quant_kernels.metal`, `mpp_gemm.metal`), compiled at runtime and cached
//! per device.
//!
//! Op families and entry points:
//! - Attention: [`sdpa`] (vector and full SDPA), the Flash Attention prefill
//!   [`flash_attention_metal_prefill`] (GQA-native, optional softcap and
//!   prefix cache), and [`sdpa_vector_sink`] (decode attention with GPT-OSS
//!   per-head sink logits).
//! - Elementwise fusions: [`rms_norm_fused`], [`softmax_fused`],
//!   [`rope_fused`], [`gated_silu_fused`], [`silu_mul_fused`],
//!   [`gated_gelu_tanh_fused`], [`gelu_tanh_mul_fused`], [`softcap_fused`].
//! - Packed-int quant (AWQ, GPTQ, W8A16): the deterministic decode GEMVs
//!   [`wna16_matmul_to`] and [`gptq_matmul_to`], the staged prefill GEMM
//!   [`maybe_mpp_quant_matmul`], and the dequantizers [`dequantize_w4`],
//!   [`dequantize_w8`], [`dequantize_gptq_packed`].
//! - GGUF block quants: candle's own quantized matmul carries these, and this
//!   module only measures it.
//! - FP8 block-scaled E4M3: [`cast_f8e4m3_to_f32`],
//!   [`f8_block_dequant_bf16`], [`f8_gemv`].
//! - MXFP4 (GPT-OSS experts): [`mxfp4_matmul`].
//! - TensorOps GEMM: [`mpp_matmul`], [`mpp_quant_matmul`] and their
//!   [`maybe_mpp_matmul`]/[`maybe_mpp_quant_matmul`] gates route large-M
//!   BF16 matmuls onto the Metal 4 cooperative-tensor path (M5 neural
//!   accelerator).
//!
//! Every op is Metal-only: the `cpu_fwd` implementations bail, so callers
//! keep their own CPU fallback.

use candle_core::quantized::GgmlDType;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, D, DType, InplaceOp1, Layout, MetalStorage,
    Result, Shape, Tensor,
    backend::{BackendDevice, BackendStorage},
};
use candle_metal_kernels::{
    SdpaDType,
    metal::{ComputeCommandEncoder, ComputePipeline, Library},
};
use objc2_metal::MTLSize;
use objc2_metal::{MTLDevice, MTLGPUFamily};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Scaled dot-product attention via candle-metal-kernels' SDPA suite.
///
/// Dispatch picks a kernel family by query length: decode-style `q_seq <= 8`
/// runs the vector kernel (switching to the two-pass variant from KV length
/// 1024 so long contexts keep the GPU busy), longer prefills run the full
/// kernel, which also accepts an additive `mask` and a `do_causal` flag.
/// `softcapping` other than 1.0 is only supported on the vector path.
///
/// The two paths do not cover the same head widths: the vector kernels carry
/// 32, 64, 96, 128, 256 and 512, the tiled one adds 72 and 80. A single list
/// for both refused 512, which is what a Gemma 4 global layer asks for at every
/// decoded token, and promised widths the vector kernels would have failed to
/// look up.
///
/// Offsets reach the kernels in bytes, which is what Metal binds a buffer with,
/// while a candle layout counts its start offset in elements. Passing one for
/// the other reads the right buffer at the wrong place, and stays invisible for
/// as long as every input is made contiguous first and its start offset is
/// therefore zero. Passing the views straight in, which is what a sliding
/// window produces, is what made the difference visible.
struct Sdpa {
    scale: f32,
    softcapping: f32,
    mask: Option<Tensor>,
    do_causal: bool,
}

impl CustomOp3 for Sdpa {
    fn name(&self) -> &'static str {
        "metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SDPA: Metal-only; use standard attention path on CPU")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        k: &MetalStorage,
        k_l: &Layout,
        v: &MetalStorage,
        v_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let device = q.device();

        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let elem_count: usize = out_dims.iter().product();
        let out_shape = Shape::from_dims(&out_dims);
        let out_layout = Layout::contiguous(out_shape.clone());

        let output = device.new_buffer(elem_count, q.dtype(), "sdpa_o")?;

        if q_l.dim(D::Minus1)? != k_l.dim(D::Minus1)? {
            candle_core::bail!("`q` and `k` last dims must match");
        }
        if v_l.dim(D::Minus(3))? != k_l.dim(D::Minus(3))? {
            candle_core::bail!("`k` and `v` head dims must match");
        }
        if q_l.dim(D::Minus(3))? % k_l.dim(D::Minus(3))? != 0 {
            candle_core::bail!("query `n_heads` must be a multiple of `n_kv_heads`");
        }

        let q_head = q_l.dim(D::Minus1)?;
        let q_seq = q_l.dim(2)?;
        let k_seq = k_l.dim(2)?;

        let esz = q.dtype().size_in_bytes();
        let q_off = q_l.start_offset() * esz;
        let k_off = k_l.start_offset() * esz;
        let v_off = v_l.start_offset() * esz;

        let full_head_dim_ok = matches!(q_head, 32 | 64 | 72 | 80 | 96 | 128 | 256 | 512);
        let vector_head_dim_ok = matches!(q_head, 32 | 64 | 96 | 128 | 256 | 512);

        let supports_sdpa_full_mask = self.mask.is_none() || q_seq <= k_seq;
        let supports_sdpa_full =
            q_seq > 8 && full_head_dim_ok && supports_sdpa_full_mask && self.softcapping == 1.0;
        let supports_sdpa_vector = q_seq <= 8 && vector_head_dim_ok && q_seq <= k_seq;

        if !(supports_sdpa_full || supports_sdpa_vector) {
            candle_core::bail!(
                "Metal SDPA does not support q dims {:?}, k dims {:?}, v dims {:?}",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        for t in [k.dtype(), v.dtype()] {
            if q.dtype() != t {
                candle_core::bail!("all q, k, v dtypes must match for SDPA");
            }
        }

        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => candle_core::bail!("unsupported SDPA dtype {other:?}"),
        };

        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        if supports_sdpa_vector {
            const TWO_PASS_K_THRESHOLD: usize = 1024;

            if k_seq >= TWO_PASS_K_THRESHOLD {
                let mut intermediate_shape = [
                    &out_dims[0..out_dims.len() - 2],
                    &[candle_metal_kernels::SDPA_2PASS_BLOCKS],
                    &[out_dims[out_dims.len() - 1]],
                ]
                .concat();
                let intermediate = device.new_buffer(
                    intermediate_shape.iter().product::<usize>(),
                    DType::F32,
                    "sdpa_2pass_intermediate",
                )?;
                let _ = intermediate_shape.pop().unwrap();
                let sums = device.new_buffer(
                    intermediate_shape.iter().product::<usize>(),
                    DType::F32,
                    "sdpa_2pass_sums",
                )?;
                let maxs = device.new_buffer(
                    intermediate_shape.iter().product::<usize>(),
                    DType::F32,
                    "sdpa_2pass_maxs",
                )?;

                candle_metal_kernels::call_sdpa_vector_2pass(
                    device.device(),
                    encoder,
                    device.kernels(),
                    q_off,
                    q_l.dims(),
                    q.buffer(),
                    k_off,
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_off,
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    &intermediate,
                    &sums,
                    &maxs,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(candle_core::Error::wrap)?;
            } else {
                candle_metal_kernels::call_sdpa_vector(
                    device.device(),
                    encoder,
                    device.kernels(),
                    q_off,
                    q_l.dims(),
                    q.buffer(),
                    k_off,
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_off,
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(candle_core::Error::wrap)?;
            }
        } else {
            let mask_s_l = self.mask.as_ref().map(|m| m.storage_and_layout());

            let (mask_type, mask_buffer, mask_strides) = if let Some(mask) = &self.mask {
                let (mask_s, mask_l) = mask_s_l.as_ref().unwrap();

                let mask_buffer = match &**mask_s {
                    candle_core::Storage::Metal(m) => m.buffer(),
                    _ => candle_core::bail!("Expected Metal device for mask"),
                };

                let mask_type = match mask.dtype() {
                    DType::BF16 => SdpaDType::BF16,
                    DType::F16 => SdpaDType::F16,
                    DType::F32 => SdpaDType::F32,
                    other => candle_core::bail!("unsupported mask dtype {other:?}"),
                };
                if mask_type != itype {
                    candle_core::bail!("Mask dtype {mask_type:?} must match q dtype {itype:?}");
                }

                if mask_l.start_offset() != 0 {
                    candle_core::bail!("SDPA: mask must start at the beginning of its buffer");
                }
                if mask_l.dims() != [q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, k_seq] {
                    candle_core::bail!(
                        "Mask shape must be {:?}, got {:?}",
                        [q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, k_seq],
                        mask_l.dims()
                    );
                }

                (
                    Some(mask_type),
                    Some(mask_buffer),
                    Some(mask_l.stride().to_vec()),
                )
            } else {
                (None, None, None)
            };

            candle_metal_kernels::call_sdpa_full(
                device.device(),
                encoder,
                device.kernels(),
                q_off,
                q_l.dims(),
                q_l.stride(),
                q.buffer(),
                k_off,
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_off,
                v.buffer(),
                v_l.stride(),
                mask_type,
                mask_buffer,
                mask_strides.as_deref(),
                &output,
                out_layout.stride(),
                self.scale,
                self.do_causal,
                itype,
            )
            .map_err(candle_core::Error::wrap)?;
        }

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, q.dtype()),
            out_shape,
        ))
    }
}

/// Single-pass fused RMS norm and weight scale over the last dimension, via
/// candle's `rms_norm` kernels.
struct RmsNormOp {
    eps: f32,
}

impl CustomOp2 for RmsNormOp {
    fn name(&self) -> &'static str {
        "metal-rms-norm"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("RmsNormOp: Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        l_x: &Layout,
        w: &MetalStorage,
        l_w: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let device = x.device();

        let name = match (x.dtype(), w.dtype()) {
            (DType::F32, DType::F32) => "rmsnorm_f32",
            (DType::F16, DType::F16) => "rmsnorm_f16",
            (DType::BF16, DType::BF16) => "rmsnorm_bf16",
            (dt1, dt2) => candle_core::bail!("rms_norm dtype mismatch: x={dt1:?} w={dt2:?}"),
        };

        if !(l_x.is_contiguous() && l_w.is_contiguous()) {
            candle_core::bail!("RmsNormOp: both input and weight must be contiguous");
        }

        let last_dim = l_x.dims()[l_x.shape().rank() - 1];
        let elem_count = l_x.shape().elem_count();
        let output = device.new_buffer(elem_count, x.dtype(), "rms_norm_out")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        candle_metal_kernels::call_rms_norm(
            device.device(),
            encoder,
            device.kernels(),
            name,
            elem_count,
            last_dim,
            self.eps,
            x.buffer(),
            l_x.start_offset() * x.dtype().size_in_bytes(),
            w.buffer(),
            l_w.start_offset() * w.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle_core::Error::wrap)?;

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, x.dtype()),
            l_x.shape().clone(),
        ))
    }
}

/// Fused softmax over the last dimension, via candle's `last_softmax`
/// kernels.
struct SoftmaxOp;

impl CustomOp1 for SoftmaxOp {
    fn name(&self) -> &'static str {
        "metal-softmax"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SoftmaxOp: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let device = x.device();

        let name = match x.dtype() {
            DType::F32 => "softmax_f32",
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            other => candle_core::bail!("softmax not implemented for {other:?}"),
        };

        if !l.is_contiguous() {
            candle_core::bail!("SoftmaxOp: input must be contiguous");
        }

        let last_dim = l.dims()[l.shape().rank() - 1];
        let elem_count = l.shape().elem_count();
        let output = device.new_buffer(elem_count, x.dtype(), "softmax_out")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        candle_metal_kernels::call_last_softmax(
            device.device(),
            encoder,
            device.kernels(),
            name,
            elem_count,
            last_dim,
            x.buffer(),
            l.start_offset() * x.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle_core::Error::wrap)?;

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, x.dtype()),
            l.shape().clone(),
        ))
    }
}

/// Fused rotary embedding (standard non-interleaved layout) over a
/// `[B, H, T, D]` input, via candle's `rope` kernels with 2-D `cos`/`sin`
/// tables shared across the batch.
struct RopeOp;

impl CustomOp3 for RopeOp {
    fn name(&self) -> &'static str {
        "metal-rope"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("RopeOp: Metal-only")
    }

    fn metal_fwd(
        &self,
        src: &MetalStorage,
        l_src: &Layout,
        cos: &MetalStorage,
        l_cos: &Layout,
        sin: &MetalStorage,
        l_sin: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let device = src.device();

        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            candle_core::bail!(
                "RopeOp dtype mismatch: src={:?} cos={:?} sin={:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            );
        }

        let name = match src.dtype() {
            DType::F32 => "rope_f32",
            DType::F16 => "rope_f16",
            DType::BF16 => "rope_bf16",
            other => candle_core::bail!("RopeOp not implemented for {other:?}"),
        };

        if !(l_src.is_contiguous() && l_cos.is_contiguous() && l_sin.is_contiguous()) {
            candle_core::bail!("RopeOp: all inputs must be contiguous");
        }

        let (b, h, t, d) = l_src.shape().dims4()?;
        let el = b * h * t * d;
        let output = device.new_buffer(el, src.dtype(), "rope_out")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        candle_metal_kernels::call_rope(
            device.device(),
            encoder,
            device.kernels(),
            name,
            b * h, // bh
            t * d, // td
            d,     // full head_dim
            0,     // stride_b = 0 (2D cos/sin, no per-batch offset)
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle_core::Error::wrap)?;

        Ok((
            MetalStorage::new(output, device.clone(), el, src.dtype()),
            l_src.shape().clone(),
        ))
    }
}

/// Metal source for the fused FFN elementwise kernels (gated SiLU/GeLU,
/// silu*up, gelu*up, softcap).
const FFN_METAL_SOURCE: &str = include_str!("ffn_kernels.metal");

/// Compiled FFN pipelines, keyed by `(device registry id, kernel name)`.
static FFN_PIPELINES: OnceLock<Mutex<HashMap<(u64, &'static str), ComputePipeline>>> =
    OnceLock::new();

/// Compiles `kernel_name` from [`FFN_METAL_SOURCE`] on first use and caches
/// the pipeline per device.
///
/// ## Errors
/// Fails if the source does not compile, the kernel is missing, the pipeline
/// cannot be built, or the cache mutex is poisoned.
fn get_or_compile_ffn_pipeline(
    device: &candle_metal_kernels::metal::Device,
    kernel_name: &'static str,
) -> Result<ComputePipeline> {
    let cache = FFN_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.registry_id(), kernel_name);

    let mut guard = cache
        .lock()
        .map_err(|e| candle_core::Error::Msg(format!("FFN pipeline cache poisoned: {e}")))?;

    if let Some(p) = guard.get(&key) {
        return Ok(p.clone());
    }

    let lib = device
        .new_library_with_source(FFN_METAL_SOURCE, None)
        .map_err(|e| candle_core::Error::Msg(format!("FFN Metal compile: {e}")))?;

    let func = lib
        .get_function(kernel_name, None)
        .map_err(|e| candle_core::Error::Msg(format!("FFN kernel '{kernel_name}': {e}")))?;

    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| candle_core::Error::Msg(format!("FFN pipeline: {e}")))?;

    guard.insert(key, pipeline.clone());
    Ok(pipeline)
}

/// Dispatches an elementwise FFN kernel: one thread per output element, in
/// threadgroups of the pipeline's maximum width capped at 1024.
fn ffn_dispatch(pipeline: &ComputePipeline, encoder: &ComputeCommandEncoder, elem_count: usize) {
    let tg_size = pipeline.max_total_threads_per_threadgroup().min(1024);
    let tg_count = elem_count.div_ceil(tg_size);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: tg_count,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg_size,
            height: 1,
            depth: 1,
        },
    );
}

/// Fused `silu(gate) * up` where gate and up are the two halves of one
/// packed `[.., 2*intermediate_size]` tensor (fused gate_up projection).
struct GatedSiluOp {
    intermediate_size: usize,
}

impl CustomOp1 for GatedSiluOp {
    fn name(&self) -> &'static str {
        "metal-gated-silu"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("GatedSiluOp: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, lx: &Layout) -> Result<(MetalStorage, Shape)> {
        if !lx.is_contiguous() {
            candle_core::bail!("GatedSiluOp: input must be contiguous");
        }
        let rank = lx.shape().rank();
        let last_dim = lx.dims()[rank - 1];
        if last_dim != 2 * self.intermediate_size {
            candle_core::bail!(
                "GatedSiluOp: last dim {last_dim} != 2*intermediate_size={}",
                2 * self.intermediate_size
            );
        }

        let out_elems = lx.shape().elem_count() / 2;
        let mut out_dims = lx.dims().to_vec();
        *out_dims.last_mut().unwrap() = self.intermediate_size;
        let out_shape = Shape::from_dims(&out_dims);

        let kernel_name: &'static str = match x.dtype() {
            DType::F32 => "gated_silu_f32",
            DType::F16 => "gated_silu_f16",
            DType::BF16 => "gated_silu_bf16",
            other => candle_core::bail!("GatedSiluOp: unsupported dtype {other:?}"),
        };

        let device = x.device();
        let output = device.new_buffer(out_elems, x.dtype(), "gated_silu_out")?;
        let pipeline = get_or_compile_ffn_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(x.buffer()),
            lx.start_offset() * x.dtype().size_in_bytes(),
        );
        encoder.set_output_buffer(1, Some(&*output), 0);
        encoder.set_bytes(2, &(out_elems as u32));
        encoder.set_bytes(3, &(self.intermediate_size as u32));
        ffn_dispatch(&pipeline, encoder, out_elems);

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, x.dtype()),
            out_shape,
        ))
    }
}

/// Fused elementwise `silu(gate) * up` over two same-shape tensors.
struct SiluMulOp;

impl CustomOp2 for SiluMulOp {
    fn name(&self) -> &'static str {
        "metal-silu-mul"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SiluMulOp: Metal-only")
    }

    fn metal_fwd(
        &self,
        gate: &MetalStorage,
        lg: &Layout,
        up: &MetalStorage,
        lu: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if !lg.is_contiguous() || !lu.is_contiguous() {
            candle_core::bail!("SiluMulOp: both inputs must be contiguous");
        }
        if gate.dtype() != up.dtype() {
            candle_core::bail!(
                "SiluMulOp: dtype mismatch {:?} vs {:?}",
                gate.dtype(),
                up.dtype()
            );
        }
        let elem_count = lg.shape().elem_count();
        if elem_count != lu.shape().elem_count() {
            candle_core::bail!("SiluMulOp: shape mismatch");
        }

        let kernel_name: &'static str = match gate.dtype() {
            DType::F32 => "silu_mul_f32",
            DType::F16 => "silu_mul_f16",
            DType::BF16 => "silu_mul_bf16",
            other => candle_core::bail!("SiluMulOp: unsupported dtype {other:?}"),
        };

        let device = gate.device();
        let output = device.new_buffer(elem_count, gate.dtype(), "silu_mul_out")?;
        let pipeline = get_or_compile_ffn_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(gate.buffer()),
            lg.start_offset() * gate.dtype().size_in_bytes(),
        );
        encoder.set_input_buffer(
            1,
            Some(up.buffer()),
            lu.start_offset() * up.dtype().size_in_bytes(),
        );
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(3, &(elem_count as u32));
        ffn_dispatch(&pipeline, encoder, elem_count);

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, gate.dtype()),
            lg.shape().clone(),
        ))
    }
}

/// Fused `gelu_tanh(gate) * up` over the two halves of one packed
/// `[.., 2*intermediate_size]` tensor.
struct GatedGeluTanhOp {
    intermediate_size: usize,
}

impl CustomOp1 for GatedGeluTanhOp {
    fn name(&self) -> &'static str {
        "metal-gated-gelu-tanh"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("GatedGeluTanhOp: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, lx: &Layout) -> Result<(MetalStorage, Shape)> {
        if !lx.is_contiguous() {
            candle_core::bail!("GatedGeluTanhOp: input must be contiguous");
        }
        let rank = lx.shape().rank();
        let last_dim = lx.dims()[rank - 1];
        if last_dim != 2 * self.intermediate_size {
            candle_core::bail!(
                "GatedGeluTanhOp: last dim {last_dim} != 2*intermediate_size={}",
                2 * self.intermediate_size
            );
        }

        let out_elems = lx.shape().elem_count() / 2;
        let mut out_dims = lx.dims().to_vec();
        *out_dims.last_mut().unwrap() = self.intermediate_size;
        let out_shape = Shape::from_dims(&out_dims);

        let kernel_name: &'static str = match x.dtype() {
            DType::F32 => "gated_gelu_tanh_f32",
            DType::F16 => "gated_gelu_tanh_f16",
            DType::BF16 => "gated_gelu_tanh_bf16",
            other => candle_core::bail!("GatedGeluTanhOp: unsupported dtype {other:?}"),
        };

        let device = x.device();
        let output = device.new_buffer(out_elems, x.dtype(), "gated_gelu_tanh_out")?;
        let pipeline = get_or_compile_ffn_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(x.buffer()),
            lx.start_offset() * x.dtype().size_in_bytes(),
        );
        encoder.set_output_buffer(1, Some(&*output), 0);
        encoder.set_bytes(2, &(out_elems as u32));
        encoder.set_bytes(3, &(self.intermediate_size as u32));
        ffn_dispatch(&pipeline, encoder, out_elems);

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, x.dtype()),
            out_shape,
        ))
    }
}

/// Fused elementwise `gelu_tanh(gate) * up` over two same-shape tensors.
struct GeluTanhMulOp;

impl CustomOp2 for GeluTanhMulOp {
    fn name(&self) -> &'static str {
        "metal-gelu-tanh-mul"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("GeluTanhMulOp: Metal-only")
    }

    fn metal_fwd(
        &self,
        gate: &MetalStorage,
        lg: &Layout,
        up: &MetalStorage,
        lu: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if !lg.is_contiguous() || !lu.is_contiguous() {
            candle_core::bail!("GeluTanhMulOp: both inputs must be contiguous");
        }
        if gate.dtype() != up.dtype() {
            candle_core::bail!(
                "GeluTanhMulOp: dtype mismatch {:?} vs {:?}",
                gate.dtype(),
                up.dtype()
            );
        }
        let elem_count = lg.shape().elem_count();
        if elem_count != lu.shape().elem_count() {
            candle_core::bail!("GeluTanhMulOp: shape mismatch");
        }

        let kernel_name: &'static str = match gate.dtype() {
            DType::F32 => "gelu_tanh_mul_f32",
            DType::F16 => "gelu_tanh_mul_f16",
            DType::BF16 => "gelu_tanh_mul_bf16",
            other => candle_core::bail!("GeluTanhMulOp: unsupported dtype {other:?}"),
        };

        let device = gate.device();
        let output = device.new_buffer(elem_count, gate.dtype(), "gelu_tanh_mul_out")?;
        let pipeline = get_or_compile_ffn_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(gate.buffer()),
            lg.start_offset() * gate.dtype().size_in_bytes(),
        );
        encoder.set_input_buffer(
            1,
            Some(up.buffer()),
            lu.start_offset() * up.dtype().size_in_bytes(),
        );
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(3, &(elem_count as u32));
        ffn_dispatch(&pipeline, encoder, elem_count);

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, gate.dtype()),
            lg.shape().clone(),
        ))
    }
}

/// Fused logit softcap `softcap * tanh(x / softcap)` (Gemma2-style).
struct SoftcapOp {
    softcap: f32,
}

impl CustomOp1 for SoftcapOp {
    fn name(&self) -> &'static str {
        "metal-softcap"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SoftcapOp: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        if !l.is_contiguous() {
            candle_core::bail!("SoftcapOp: input must be contiguous");
        }
        let kernel_name: &'static str = match x.dtype() {
            DType::F32 => "softcap_f32",
            DType::F16 => "softcap_f16",
            DType::BF16 => "softcap_bf16",
            other => candle_core::bail!("SoftcapOp: unsupported dtype {other:?}"),
        };

        let elem_count = l.shape().elem_count();
        let device = x.device();
        let output = device.new_buffer(elem_count, x.dtype(), "softcap_out")?;
        let pipeline = get_or_compile_ffn_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(x.buffer()),
            l.start_offset() * x.dtype().size_in_bytes(),
        );
        encoder.set_output_buffer(1, Some(&*output), 0);
        encoder.set_bytes(2, &(elem_count as u32));
        encoder.set_bytes(3, &self.softcap);
        ffn_dispatch(&pipeline, encoder, elem_count);

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, x.dtype()),
            l.shape().clone(),
        ))
    }
}

/// Copy of a view that swaps the two leading axes of a contiguous block.
struct SwapAxesCopyOp;

/// Reads a layout as `(outer, inner, width)` when it is the two leading axes
/// of a contiguous `[inner, outer, width]` block swapped, leading unit
/// dimensions aside.
fn swapped_axes(l: &Layout) -> Option<(usize, usize, usize)> {
    let lead = l.dims().iter().take_while(|&&d| d == 1).count();
    let (dims, stride) = (&l.dims()[lead..], &l.stride()[lead..]);
    let &[outer, inner, width] = dims else {
        return None;
    };
    (outer > 1 && inner > 1 && stride == [width, outer * width, 1]).then_some((outer, inner, width))
}

impl CustomOp1 for SwapAxesCopyOp {
    fn name(&self) -> &'static str {
        "metal-swap-axes-copy"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SwapAxesCopyOp: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let Some((outer, inner, width)) = swapped_axes(l) else {
            candle_core::bail!("SwapAxesCopyOp: not a swap of two leading axes");
        };
        let kernel_name: &'static str = match x.dtype().size_in_bytes() {
            2 => "swap_axes_copy_16",
            4 => "swap_axes_copy_32",
            other => candle_core::bail!("SwapAxesCopyOp: unsupported element size {other}"),
        };
        let elem_count = l.shape().elem_count();
        let device = x.device();
        let output = device.new_buffer(elem_count, x.dtype(), "swap_axes_out")?;
        let pipeline = get_or_compile_ffn_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();

        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(x.buffer()),
            l.start_offset() * x.dtype().size_in_bytes(),
        );
        encoder.set_output_buffer(1, Some(&*output), 0);
        encoder.set_bytes(2, &(outer as u32));
        encoder.set_bytes(3, &(inner as u32));
        encoder.set_bytes(4, &(width as u32));
        ffn_dispatch(&pipeline, encoder, outer * inner);

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, x.dtype()),
            l.shape().clone(),
        ))
    }
}

/// Flash Attention prefill kernel source (Dao et al., BSD-3-Clause).
const FA_METAL_SOURCE: &str = include_str!("flash_attn.metal");

/// Compiled Flash Attention pipelines, keyed by
/// `(device registry id, kernel name)`.
static FA_PIPELINES: OnceLock<Mutex<HashMap<(u64, &'static str), ComputePipeline>>> =
    OnceLock::new();

/// Compiles `kernel_name` from [`FA_METAL_SOURCE`] on first use and caches
/// the pipeline per device.
///
/// ## Errors
/// Fails if the source does not compile, the kernel is missing, the pipeline
/// cannot be built, or the cache mutex is poisoned.
fn get_or_compile_fa_pipeline(
    device: &candle_metal_kernels::metal::Device,
    kernel_name: &'static str,
) -> Result<ComputePipeline> {
    let cache = FA_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.registry_id(), kernel_name);

    let mut guard = cache
        .lock()
        .map_err(|e| candle_core::Error::Msg(format!("FA pipeline cache poisoned: {e}")))?;

    if let Some(p) = guard.get(&key) {
        return Ok(p.clone());
    }

    let lib = device
        .new_library_with_source(FA_METAL_SOURCE, None)
        .map_err(|e| candle_core::Error::Msg(format!("FA Metal compile: {e}")))?;

    let func = lib
        .get_function(kernel_name, None)
        .map_err(|e| candle_core::Error::Msg(format!("FA kernel '{kernel_name}': {e}")))?;

    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| candle_core::Error::Msg(format!("FA pipeline: {e}")))?;

    guard.insert(key, pipeline.clone());
    Ok(pipeline)
}

/// The threadgroup memory this GPU allows, asked once.
fn device_threadgroup_limit() -> usize {
    use std::sync::OnceLock;
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let Ok(device) = candle_core::Device::new_metal(0) else {
            return 32 * 1024;
        };
        let candle_core::Device::Metal(metal) = &device else {
            return 32 * 1024;
        };
        use objc2_metal::MTLDevice;
        let bytes = metal.device().as_ref().maxThreadgroupMemoryLength();
        if bytes == 0 { 32 * 1024 } else { bytes }
    })
}

/// Query/KV tile heights `(Br, Bc)`, or `None` when no tiling of this head
/// width fits the GPU's threadgroup memory.
///
/// The three widths listed are measured rather than derived, and stay listed
/// for that reason: replacing a tuned value with a computed one that merely
/// fits would be a change nobody measured. Every other width is computed, and
/// that is the part that matters, because the list used to double as the
/// answer to "can this kernel run at all" and so refused head widths the
/// kernel handles perfectly well. Gemma 4's global layers are 512 wide.
///
/// Whole multiples of eight come first, because the MMA kernel walks the tiles
/// as `Br / 8` by `Bc / 8` simdgroup matrices of eight rows each and computes
/// nothing outside them: a height of 21, which is what 2048 divided by a head
/// width of 96 gives, left the last five query rows of every block untouched,
/// and Phi-3, whose heads are 96 wide, answered garbage past a short prompt
/// while every power-of-two width stayed correct. A height that is not a
/// multiple of eight is still offered when nothing else fits, and the caller
/// sends it to the portable kernel, which handles any height.
fn fa_tile_sizes(head_dim: usize, dtype_bytes: usize) -> Option<(usize, usize)> {
    match head_dim {
        64 => return Some((32, 32)),
        128 => return Some((16, 32)),
        256 => return Some((8, 16)),
        _ => {}
    }
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return None;
    }
    let limit = device_threadgroup_limit();
    let br0 = (2048 / head_dim).max(1);
    let whole = br0 / 8 * 8;
    for br in [whole, whole / 2, 8, br0, br0 / 2, br0 / 4, 1] {
        if br == 0 {
            continue;
        }
        for bc in [32usize, 16, 8, 4] {
            if fa_threadgroup_bytes(br, bc, head_dim, dtype_bytes, true) <= limit {
                return Some((br, bc));
            }
        }
    }
    None
}

/// Whether the GPU has hardware simdgroup-matrix MMA: Apple family 8+
/// (M3/M4) does, family 7 (M1/M2) emulates it. Cached per device registry
/// id.
fn metal_supports_mma(device: &candle_metal_kernels::metal::Device) -> bool {
    static CACHE: OnceLock<Mutex<HashMap<u64, bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = device.registry_id();
    if let Ok(map) = cache.lock()
        && let Some(&v) = map.get(&key)
    {
        return v;
    }
    let supported = device.as_ref().supportsFamily(MTLGPUFamily::Apple8);
    if let Ok(mut map) = cache.lock() {
        map.insert(key, supported);
    }
    supported
}

/// Threadgroup scratch bytes for one Flash Attention threadgroup; the layout
/// must match the kernel side in `flash_attn.metal`.
///
/// The F32 region holds the `[Br, D]` output accumulator, the per-row
/// running max and sum-of-exp, and the `[Br, Bc]` score tile; the
/// dtype-width region holds the Q tile plus a KV tile whose rows carry a
/// 4-byte pad, and the MMA variants stage an extra `[Br, Bc]` P tile.
fn fa_threadgroup_bytes(
    br: usize,
    bc: usize,
    d: usize,
    dtype_bytes: usize,
    with_p_tile: bool,
) -> usize {
    let kv_pad = 4 / dtype_bytes;
    let kv_stride = d + kv_pad;
    let fp32_bytes = (br * d + 2 * br + br * bc) * 4;
    let p_tile_bytes = if with_p_tile {
        br * bc * dtype_bytes
    } else {
        0
    };
    let tile_bytes = (br * d + bc * kv_stride) * dtype_bytes + p_tile_bytes;
    fp32_bytes + tile_bytes
}

/// Kernel argument block for the Flash Attention prefill kernels; field
/// order and types must match `FlashAttnParams` in `flash_attn.metal`.
#[repr(C)]
struct FlashAttnParams {
    t_q: u32,
    t_kv: u32,
    h: u32,
    h_kv: u32,
    d: u32,
    br: u32,
    bc: u32,
    scale: f32,
    softcap: f32,
    prefix_len: u32,
    window: u32,
    kv_head_stride: u32,
    has_sink: u32,
}

/// Flash Attention prefill over `[B, H, T, D]` q/k/v with causal masking
/// shifted by `prefix_len` cached tokens (`prefix_len + T_q == T_kv`).
///
/// GQA is handled in-kernel (`H` must be a multiple of `H_kv`), softcap is
/// optional, and `sinks`, one F32 logit per head, joins every row's softmax
/// with no value (gpt-oss attention sinks), so a sink model's prefill takes
/// this kernel rather than a GEMM whose reduction depends on the row count.
/// `br`/`bc` are the tile heights from [`fa_tile_sizes`]; each 128-thread
/// threadgroup owns one `[br, D]` query block, and Apple family 8+ devices
/// run the MMA kernel variants.
struct FlashAttnPrefill {
    scale: f32,
    softcap: f32,
    prefix_len: usize,
    /// Sliding window in tokens, or 0 for none.
    window: usize,
    br: usize,
    bc: usize,
    sinks: Option<Tensor>,
}

impl CustomOp3 for FlashAttnPrefill {
    fn name(&self) -> &'static str {
        "metal-flash-attn-prefill"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("FlashAttnPrefill: Metal-only; use standard attention path on CPU")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        k: &MetalStorage,
        k_l: &Layout,
        v: &MetalStorage,
        v_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if !q_l.is_contiguous() {
            candle_core::bail!("FlashAttnPrefill: q must be contiguous");
        }
        if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
            candle_core::bail!("FlashAttnPrefill: q, k, v dtypes must match");
        }

        let q_dims = q_l.dims();
        let k_dims = k_l.dims();
        let v_dims = v_l.dims();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            candle_core::bail!("FlashAttnPrefill: q, k, v must be 4-D [B, H, T, D]");
        }
        let (b, h, t_q, d) = (q_dims[0], q_dims[1], q_dims[2], q_dims[3]);
        let h_kv = k_dims[1];
        let t_kv = k_dims[2];
        if k_dims[0] != b || v_dims[0] != b {
            candle_core::bail!("FlashAttnPrefill: batch dim mismatch");
        }
        if v_dims[1] != h_kv || v_dims[2] != t_kv {
            candle_core::bail!("FlashAttnPrefill: k and v must share head and seq dims");
        }
        if k_dims[3] != d || v_dims[3] != d {
            candle_core::bail!("FlashAttnPrefill: head_dim must match across q, k, v");
        }
        if h % h_kv != 0 {
            candle_core::bail!("FlashAttnPrefill: n_heads must be divisible by n_kv_heads");
        }
        if self.prefix_len + t_q != t_kv {
            candle_core::bail!(
                "FlashAttnPrefill: prefix_len ({}) + T_q ({t_q}) != T_kv ({t_kv})",
                self.prefix_len
            );
        }

        let kv_stride = match (kv_head_stride(k_l), kv_head_stride(v_l)) {
            (Some(ks), Some(vs)) if ks == vs => ks,
            _ => candle_core::bail!("FlashAttnPrefill: k and v must be rows a head width apart"),
        };
        let dtype_bytes = q.dtype().size_in_bytes();
        let elem_count = b * h * t_q * d;
        let device = q.device();
        let use_mma = metal_supports_mma(device.device())
            && self.br.is_multiple_of(8)
            && self.bc.is_multiple_of(8)
            && d.is_multiple_of(8);
        let kernel_name: &'static str = match (q.dtype(), use_mma) {
            (DType::F32, true) => "flash_attention_prefill_mma_f32",
            (DType::F16, true) => "flash_attention_prefill_mma_f16",
            (DType::BF16, true) => "flash_attention_prefill_mma_bf16",
            (DType::F32, false) => "flash_attention_prefill_f32",
            (DType::F16, false) => "flash_attention_prefill_f16",
            (DType::BF16, false) => "flash_attention_prefill_bf16",
            (other, _) => candle_core::bail!("FlashAttnPrefill: unsupported dtype {other:?}"),
        };
        let output = device.new_buffer(elem_count, q.dtype(), "flash_attn_out")?;

        let params = FlashAttnParams {
            t_q: t_q as u32,
            t_kv: t_kv as u32,
            h: h as u32,
            h_kv: h_kv as u32,
            d: d as u32,
            br: self.br as u32,
            bc: self.bc as u32,
            scale: self.scale,
            softcap: self.softcap,
            prefix_len: self.prefix_len as u32,
            window: self.window as u32,
            kv_head_stride: kv_stride as u32,
            has_sink: u32::from(self.sinks.is_some()),
        };

        let tg_bytes = fa_threadgroup_bytes(self.br, self.bc, d, dtype_bytes, use_mma);
        let n_q_blocks = t_q.div_ceil(self.br);
        let grid_x = b * h * n_q_blocks;
        let threads_per_group: usize = 128;

        let pipeline = get_or_compile_fa_pipeline(device.device(), kernel_name)?;
        let max_threads = pipeline.max_total_threads_per_threadgroup();
        let tg_size = threads_per_group.min(max_threads);

        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(q.buffer()), q_l.start_offset() * dtype_bytes);
        encoder.set_input_buffer(1, Some(k.buffer()), k_l.start_offset() * dtype_bytes);
        encoder.set_input_buffer(2, Some(v.buffer()), v_l.start_offset() * dtype_bytes);
        encoder.set_output_buffer(3, Some(&*output), 0);
        encoder.set_bytes(4, &params);
        let sinks_sl = self.sinks.as_ref().map(|s| s.storage_and_layout());
        let (sink_buf, sink_off) = match &sinks_sl {
            Some(sl) => {
                if sl.1.dims() != [h] || !sl.1.is_contiguous() {
                    candle_core::bail!("FlashAttnPrefill: sinks must be a contiguous [{h}] tensor");
                }
                match &*sl.0 {
                    candle_core::Storage::Metal(ms) if ms.dtype() == DType::F32 => {
                        (ms.buffer(), sl.1.start_offset() * 4)
                    }
                    _ => candle_core::bail!("FlashAttnPrefill: sinks must be F32 on Metal"),
                }
            }
            None => (q.buffer(), 0),
        };
        encoder.set_input_buffer(5, Some(sink_buf), sink_off);
        encoder.set_threadgroup_memory_length(0, tg_bytes);

        encoder.dispatch_thread_groups(
            MTLSize {
                width: grid_x,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_size,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, q.dtype()),
            Shape::from_dims(&[b, h, t_q, d]),
        ))
    }
}

/// Fused scaled dot-product attention on Metal, with optional additive mask,
/// causal flag, and softcapping.
///
/// See [`Sdpa`] for how queries are routed between the vector and full
/// kernels.
///
/// ## Errors
/// Fails when any tensor (or the mask) is off-Metal, on dtype or shape
/// mismatches, or when no kernel covers the geometry (unsupported head dim,
/// masked `q_seq > k_seq`, softcapping on the full path).
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    if !q.device().is_metal() || !k.device().is_metal() || !v.device().is_metal() {
        candle_core::bail!(
            "metal_ops::sdpa requires all of q, k, v on a Metal device (got q={:?}, k={:?}, v={:?})",
            q.device().location(),
            k.device().location(),
            v.device().location(),
        );
    }
    if let Some(m) = mask
        && !m.device().is_metal()
    {
        candle_core::bail!(
            "metal_ops::sdpa requires `mask` on a Metal device (got {:?})",
            m.device().location(),
        );
    }
    q.apply_op3_no_bwd(
        k,
        v,
        &Sdpa {
            scale,
            softcapping,
            mask: mask.cloned(),
            do_causal,
        },
    )
}

/// Fused RMS norm of `x` with `weight` over the last dimension.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous inputs, or a dtype mismatch between
/// `x` and `weight`.
pub fn rms_norm_fused(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    x.apply_op2_no_bwd(weight, &RmsNormOp { eps })
}

/// Fused softmax over the last dimension of `x`.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous input, or an unsupported dtype.
pub fn softmax_fused(x: &Tensor) -> Result<Tensor> {
    x.apply_op1_no_bwd(&SoftmaxOp)
}

/// Fused rotary embedding of `x` `[B, H, T, D]` with precomputed `cos`/`sin`
/// tables.
///
/// ## Errors
/// Fails on CPU tensors, non-4D or non-contiguous inputs, or dtype
/// mismatches.
pub fn rope_fused(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(cos, sin, &RopeOp)
}

/// Whether [`sdpa`] can serve this tensor's dtype and head width on this GPU.
///
/// The width has to be one the vector kernels carry, and the kernel has to
/// agree with plain attention when it runs here. The second half is not
/// paranoia: the 512-wide kernel answers correctly on the GPU this was written
/// against and returns zeros on the one continuous integration runs, so a list
/// of widths alone promises something it cannot know. The check runs once per
/// dtype and width per device, on tensors small enough to cost microseconds,
/// and covers both the single-pass kernel and the two-pass one a long cache
/// reaches.
pub fn sdpa_available(tensor: &Tensor, head_dim: usize) -> bool {
    if !tensor.device().is_metal()
        || !matches!(tensor.dtype(), DType::F16 | DType::BF16 | DType::F32)
        || !matches!(head_dim, 32 | 64 | 96 | 128 | 256 | 512)
    {
        return false;
    }
    sdpa_agrees_with_plain_attention(tensor.device(), tensor.dtype(), head_dim)
}

/// Runs the fused attention against plain attention once, and remembers the
/// answer for this device, dtype and head width.
/// `(device registry id, dtype, head width)`.
type SdpaProbeKey = (usize, u8, usize);

fn sdpa_agrees_with_plain_attention(
    device: &candle_core::Device,
    dtype: DType,
    head_dim: usize,
) -> bool {
    static CACHE: OnceLock<Mutex<HashMap<SdpaProbeKey, bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (
        match device {
            candle_core::Device::Metal(md) => md.device().registry_id() as usize,
            _ => 0,
        },
        dtype as u8,
        head_dim,
    );
    if let Ok(map) = cache.lock()
        && let Some(&sound) = map.get(&key)
    {
        return sound;
    }
    let sound = sdpa_probe(device, dtype, head_dim).unwrap_or(false);
    if !sound {
        tracing::warn!(
            ?dtype,
            head_dim,
            "fused attention disagrees with plain attention here; using the other paths"
        );
    }
    if let Ok(mut map) = cache.lock() {
        map.insert(key, sound);
    }
    sound
}

fn sdpa_probe(device: &candle_core::Device, dtype: DType, head_dim: usize) -> Result<bool> {
    let (h, h_kv) = (2usize, 1usize);
    let make = |n: usize, salt: usize, shape: (usize, usize, usize, usize)| -> Result<Tensor> {
        let v: Vec<f32> = (0..n)
            .map(|i| (((i + salt) % 17) as f32 - 8.0) * 0.05)
            .collect();
        Tensor::from_vec(v, shape, device)?.to_dtype(dtype)
    };
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Either side of the length where the kernel splits the keys into two passes.
    for kv in [8usize, 1088] {
        let q = make(h * head_dim, 1, (1, h, 1, head_dim))?;
        let k = make(h_kv * kv * head_dim, 7, (1, h_kv, kv, head_dim))?;
        let v = make(h_kv * kv * head_dim, 13, (1, h_kv, kv, head_dim))?;
        let fused = sdpa(&q, &k, &v, None, false, scale, 1.0)?;

        let k_rep = k.broadcast_as((1, h, kv, head_dim))?.contiguous()?;
        let v_rep = v.broadcast_as((1, h, kv, head_dim))?.contiguous()?;
        let scores = (q
            .to_dtype(DType::F32)?
            .matmul(&k_rep.to_dtype(DType::F32)?.t()?)?
            * f64::from(scale))?;
        let plain = crate::common::linear::softmax_last_dim(&scores)?
            .matmul(&v_rep.to_dtype(DType::F32)?)?;

        let a: Vec<f32> = fused
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let b: Vec<f32> = plain.flatten_all()?.to_vec1::<f32>()?;
        if a.len() != b.len() {
            return Ok(false);
        }
        let peak = b
            .iter()
            .fold(0f32, |m: f32, &x: &f32| m.max(x.abs()))
            .max(1e-6);
        let worst = a
            .iter()
            .zip(b.iter())
            .fold(0f32, |m: f32, (&x, &y): (&f32, &f32)| m.max((x - y).abs()));
        if !worst.is_finite() || worst / peak > 0.05 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Fused `silu(gate) * up` over a packed `[.., 2*intermediate_size]` tensor;
/// returns `[.., intermediate_size]`.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous input, an unsupported dtype, or a
/// last dim that is not `2 * intermediate_size`.
pub fn gated_silu_fused(x: &Tensor, intermediate_size: usize) -> Result<Tensor> {
    x.apply_op1_no_bwd(&GatedSiluOp { intermediate_size })
}

/// Fused elementwise `silu(gate) * up`.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous inputs, or a dtype or shape mismatch
/// between `gate` and `up`.
pub fn silu_mul_fused(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gate.apply_op2_no_bwd(up, &SiluMulOp)
}

/// Fused `gelu_tanh(gate) * up` over a packed `[.., 2*intermediate_size]`
/// tensor; returns `[.., intermediate_size]`.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous input, an unsupported dtype, or a
/// last dim that is not `2 * intermediate_size`.
pub fn gated_gelu_tanh_fused(x: &Tensor, intermediate_size: usize) -> Result<Tensor> {
    x.apply_op1_no_bwd(&GatedGeluTanhOp { intermediate_size })
}

/// Fused elementwise `gelu_tanh(gate) * up`.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous inputs, or a dtype or shape mismatch
/// between `gate` and `up`.
pub fn gelu_tanh_mul_fused(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    gate.apply_op2_no_bwd(up, &GeluTanhMulOp)
}

/// Fused logit softcap `softcap * tanh(x / softcap)`.
///
/// ## Errors
/// Fails on CPU tensors, non-contiguous input, or an unsupported dtype.
pub fn softcap_fused(x: &Tensor, softcap: f32) -> Result<Tensor> {
    x.apply_op1_no_bwd(&SoftcapOp { softcap })
}

/// Copies `t` into contiguous storage, the same bytes [`Tensor::contiguous`]
/// gives.
///
/// A view that swaps the two leading axes of a contiguous block, which is
/// what every head/sequence transpose in attention produces, goes through a
/// kernel that moves whole rows. candle's strided copy resolves each element's
/// index with a division and a remainder per dimension, and on a 612-token
/// prompt took about a millisecond per call, five or six times per layer.
/// Anything else is left to candle.
///
/// ## Errors
/// Propagates the copy's failure.
pub fn materialize(t: &Tensor) -> Result<Tensor> {
    if t.device().is_metal()
        && matches!(t.dtype().size_in_bytes(), 2 | 4)
        && swapped_axes(t.layout()).is_some()
    {
        return t.apply_op1_no_bwd(&SwapAxesCopyOp);
    }
    t.contiguous()
}

/// What a prefill attention call needs besides q, k and v.
#[derive(Clone, Copy)]
pub struct FlashAttnCall<'a> {
    pub scale: f32,
    /// Softcap, or `None`.
    pub softcap: Option<f32>,
    /// KV-cache tokens ahead of the queries (`prefix_len + T_q == T_kv`).
    pub prefix_len: usize,
    /// Sliding window in tokens, 0 for the whole prefix.
    pub window: usize,
    /// One sink logit per head (gpt-oss), or `None`.
    pub sinks: Option<&'a Tensor>,
}

/// Flash Attention prefill; prefers the TensorOps kernel when eligible.
///
/// BF16 inputs with no softcap and head dim 64/128/256 first try
/// [`MppFlashAttn`]; if the TensorOps runtime is unavailable or breaks
/// mid-flight, the call falls back to [`FlashAttnPrefill`] with tile sizes from
/// [`fa_tile_sizes`]. `prefix_len` is the number of KV-cache tokens ahead of the
/// queries (`prefix_len + T_q == T_kv`), `window` bounds how far back a query
/// may attend, 0 for the whole prefix, and `sinks`, one logit per head, is the
/// attention sink of gpt-oss, which only the tiled kernel takes.
///
/// ## Errors
/// Fails when q/k/v are off-Metal, on shape or dtype mismatches, or when
/// `prefix_len + T_q != T_kv`.
pub fn flash_attention_metal_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    call: FlashAttnCall<'_>,
) -> Result<Tensor> {
    let FlashAttnCall {
        scale,
        softcap,
        prefix_len,
        window,
        sinks,
    } = call;
    if !q.device().is_metal() || !k.device().is_metal() || !v.device().is_metal() {
        candle_core::bail!("flash_attention_metal_prefill: q, k, v must all be on a Metal device");
    }
    let head_dim = q.dim(D::Minus1)?;
    if q.dtype() == DType::BF16
        && sinks.is_none()
        && softcap.unwrap_or(0.0) == 0.0
        && matches!(head_dim, 64 | 128 | 256 | 512)
        && let candle_core::Device::Metal(md) = q.device()
        && mpp_gemm_available(md.device())
    {
        match q.apply_op3_no_bwd(
            k,
            v,
            &MppFlashAttn {
                scale,
                prefix_len,
                window,
            },
        ) {
            Ok(y) => return Ok(y),
            Err(_) if mpp_runtime_broken() => {}
            Err(e) => return Err(e),
        }
    }
    let (br, bc) = fa_tile_sizes(head_dim, q.dtype().size_in_bytes()).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "flash_attention_metal_prefill: no tiling of head_dim {head_dim} fits this GPU"
        ))
    })?;
    q.apply_op3_no_bwd(
        k,
        v,
        &FlashAttnPrefill {
            scale,
            softcap: softcap.unwrap_or(0.0),
            prefix_len,
            window,
            br,
            bc,
            sinks: sinks
                .map(|s| s.flatten_all()?.to_dtype(DType::F32)?.contiguous())
                .transpose()?,
        },
    )
}

/// Whether the Flash Attention prefill kernels cover `head_dim`, windowed or not.
pub fn flash_attention_metal_available(head_dim: usize, dtype: DType, _window: usize) -> bool {
    fa_tile_sizes(head_dim, dtype.size_in_bytes()).is_some()
}

/// Whether this head width reaches a hardware matrix path on `device`: the
/// tensor-unit kernels where the device has them and the width is one they
/// serve, else the simdgroup kernel where its query tile stays whole.
///
/// A width wide enough to force a query tile shorter than eight rows falls back
/// to the portable kernel inside, and the two are not interchangeable: measured
/// on an M5 at a 512-token prompt, 512-wide heads take 37 ms through the
/// portable kernel against 10 ms through the naive path, while the same width
/// at one token takes 2 ms against 9 ms. So the portable kernel is worth having
/// for decode and worth avoiding for prefill, and callers need to know which
/// one they would get. The tensor-unit path is asked first because it is what
/// [`flash_attention_metal_prefill`] tries first: a 512-wide head reaches it in
/// BF16 on an M5, and asking the simdgroup kernel alone said no and kept Gemma
/// 4's global layers on the naive path while a kernel built for them sat idle.
pub fn flash_attention_uses_hardware_path(
    head_dim: usize,
    dtype: DType,
    device: &candle_core::Device,
) -> bool {
    if dtype == DType::BF16
        && matches!(head_dim, 64 | 128 | 256 | 512)
        && let candle_core::Device::Metal(md) = device
        && mpp_gemm_available(md.device())
    {
        return true;
    }
    matches!(fa_tile_sizes(head_dim, dtype.size_in_bytes()), Some((br, bc)) if br >= 8 && bc >= 8)
}

/// Metal source for the quantized kernel suite: AWQ/GPTQ GEMV and dequant,
/// GGUF block quants, FP8, MXFP4, and the sink-SDPA decode kernel.
const QUANT_METAL_SOURCE: &str = include_str!("quant_kernels.metal");

/// Selects the retired atomic split-K epilogue in the AWQ/GPTQ GEMV kernels,
/// so the deterministic replacement can be measured against it in one process.
/// Production never sets this: the atomic epilogue's scheduling-dependent float
/// addition order made temp-0 decode flip borderline tokens run to run.
#[doc(hidden)]
pub static QUANT_GEMV_ATOMIC: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Reads the benchmark-only [`QUANT_GEMV_ATOMIC`] toggle.
fn quant_gemv_atomic() -> bool {
    QUANT_GEMV_ATOMIC.load(std::sync::atomic::Ordering::Relaxed)
}

/// Threadgroup geometry shared by the deterministic GEMV kernels; must match
/// the `QDET_*` constants in `quant_kernels.metal`.
const QDET_TGW: usize = 32;
const QDET_S: usize = 16;
const QDET_S_BATCH: usize = 16;
const QDET_A_TGW: usize = 32;
const QDET_A_S: usize = 32;
const QDET_AB_TGW: usize = 16;

/// Compiled quant pipelines, keyed by `(device registry id, kernel name)`.
static QUANT_PIPELINES: OnceLock<Mutex<HashMap<(u64, &'static str), ComputePipeline>>> =
    OnceLock::new();

/// Compiles `kernel_name` from [`QUANT_METAL_SOURCE`] on first use and
/// caches the pipeline per device.
///
/// ## Errors
/// Fails if the source does not compile, the kernel is missing, the pipeline
/// cannot be built, or the cache mutex is poisoned.
fn get_or_compile_quant_pipeline(
    device: &candle_metal_kernels::metal::Device,
    kernel_name: &'static str,
) -> Result<ComputePipeline> {
    let cache = QUANT_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.registry_id(), kernel_name);

    let mut guard = cache
        .lock()
        .map_err(|e| candle_core::Error::Msg(format!("quant pipeline cache poisoned: {e}")))?;

    if let Some(p) = guard.get(&key) {
        return Ok(p.clone());
    }

    let lib = device
        .new_library_with_source(QUANT_METAL_SOURCE, Some(&exact_math()))
        .map_err(|e| candle_core::Error::Msg(format!("quant Metal compile: {e}")))?;
    let func = lib
        .get_function(kernel_name, None)
        .map_err(|e| candle_core::Error::Msg(format!("quant kernel '{kernel_name}': {e}")))?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| candle_core::Error::Msg(format!("quant pipeline: {e}")))?;

    guard.insert(key, pipeline.clone());
    Ok(pipeline)
}

/// Compile options for the libraries whose kernels come in a single-row and
/// a batch instantiation of one source. Fast math stays on for speed, and
/// the sources forbid reassociation with `#pragma clang fp reassociate(off)`:
/// with it allowed, the same source compiled twice differed in a few outputs
/// of every ten thousand, enough to move a layer of a real model by a unit in
/// the last place, and without it the two instantiations give a row the same
/// bits, so a token decoded in a batch gets the logits it gets alone. Turning
/// fast math off altogether did the same at eight percent of decode speed.
fn exact_math() -> impl std::ops::Deref<Target = objc2_metal::MTLCompileOptions> {
    let opts = objc2_metal::MTLCompileOptions::new();
    opts.setMathMode(objc2_metal::MTLMathMode::Fast);
    opts
}

/// Kernel argument block for the AWQ-layout GEMV/dequant kernels; field
/// order and types must match `W4A16Params` in `quant_kernels.metal`.
#[repr(C)]
struct W4A16Params {
    in_features: u32,
    out_features: u32,
    packed_out: u32,
    group_size: u32,
    group_shift: u32,
    k_splits: u32,
    chunk: u32,
    m: u32,
    out_f32: u32,
}

/// Validated geometry of an AWQ-layout weight: output-packed `qweight`
/// `[in, out/pack_factor]` with `scales` `[groups, out]`.
struct AwqShape {
    in_features: usize,
    out_features: usize,
    group_size: usize,
    packed_out: usize,
}

impl AwqShape {
    /// Checks the packing arithmetic for a `bits`-wide AWQ layout.
    ///
    /// ## Errors
    /// Fails when `packed_out` times the pack factor is not `out_features`,
    /// or `in_features` is not divisible by `groups`.
    fn new_bits(
        in_features: usize,
        packed_out: usize,
        groups: usize,
        out_features: usize,
        bits: u32,
    ) -> Result<Self> {
        let pack_factor = (32 / bits) as usize;
        if packed_out * pack_factor != out_features {
            candle_core::bail!(
                "W{bits}A16: qweight packed_out {packed_out} (×{pack_factor}) != scales out {out_features}"
            );
        }
        if groups == 0 || !in_features.is_multiple_of(groups) {
            candle_core::bail!(
                "W{bits}A16: in_features {in_features} not divisible by groups {groups}"
            );
        }
        Ok(Self {
            in_features,
            out_features,
            group_size: in_features / groups,
            packed_out,
        })
    }

    /// Fills the kernel argument block for one dispatch.
    fn params(
        &self,
        group_shift: usize,
        k_splits: usize,
        chunk: usize,
        m: usize,
        out_f32: bool,
    ) -> W4A16Params {
        W4A16Params {
            in_features: self.in_features as u32,
            out_features: self.out_features as u32,
            packed_out: self.packed_out as u32,
            group_size: self.group_size as u32,
            group_shift: group_shift as u32,
            k_splits: k_splits as u32,
            chunk: chunk as u32,
            m: m as u32,
            out_f32: u32::from(out_f32),
        }
    }
}

/// AWQ/W8A16 decode GEMV: `x [m, in]` (m in 1..=8) against the packed
/// `qweight`/`qzeros`/`scales` triplet, accumulated in F32 and stored once
/// in `out_dtype`, so nothing zeroes or casts an accumulator around the
/// kernel.
///
/// A [`CustomOp1`] on `x` with the weight triplet in the op, since the op
/// needs four tensors and `CustomOp3` tops out at three. The default
/// deterministic kernels reduce their k-splits inside one threadgroup in
/// fixed order, keeping temp-0 decode bitwise stable; the retired atomic
/// variants, selectable via [`QUANT_GEMV_ATOMIC`], accumulate into a zeroed
/// F32 buffer that the caller casts.
struct W4A16Matmul {
    qweight: Tensor,
    qzeros: Tensor,
    scales: Tensor,
    bits: u32,
    out_dtype: DType,
}

impl CustomOp1 for W4A16Matmul {
    fn name(&self) -> &'static str {
        match self.bits {
            8 => "w8a16-matmul",
            _ => "w4a16-matmul",
        }
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!(
            "W{}A16Matmul: Metal-only; use the CPU dequantize_awq path",
            self.bits
        )
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() {
            candle_core::bail!("W4A16Matmul: x must be contiguous");
        }
        let x_dims = x_l.dims();
        if x_dims.len() != 2 || !(1..=8).contains(&x_dims[0]) {
            candle_core::bail!(
                "W4A16Matmul: x must be [m, in] with m in 1..=8 (decode GEMV path), got {x_dims:?}"
            );
        }
        let m = x_dims[0];
        let in_features = x_dims[1];

        let (qw_in, packed_out) = self.qweight.dims2()?;
        let (groups, out_features) = self.scales.dims2()?;
        if self.qzeros.dims() != [groups, packed_out] {
            candle_core::bail!(
                "W4A16Matmul: qzeros shape {:?} != [{groups}, {packed_out}]",
                self.qzeros.dims()
            );
        }
        let shape = AwqShape::new_bits(qw_in, packed_out, groups, out_features, self.bits)?;
        if in_features != shape.in_features {
            candle_core::bail!(
                "W{}A16Matmul: x in_features {in_features} != weight in_features {}",
                self.bits,
                shape.in_features
            );
        }
        if self.scales.dtype() != x.dtype() {
            candle_core::bail!(
                "W{}A16Matmul: scales dtype {:?} must match x dtype {:?}",
                self.bits,
                self.scales.dtype(),
                x.dtype()
            );
        }
        if !shape.group_size.is_power_of_two() {
            candle_core::bail!(
                "W{}A16Matmul: group_size {} must be a power of two",
                self.bits,
                shape.group_size
            );
        }

        let atomic = quant_gemv_atomic();
        let kernel_name = if atomic {
            match (self.bits, x.dtype(), m) {
                (4, DType::F16, 1) => "w4a16_gemv_f16_atomic",
                (4, DType::BF16, 1) => "w4a16_gemv_bf16_atomic",
                (8, DType::F16, 1) => "w8a16_gemv_f16_atomic",
                (8, DType::BF16, 1) => "w8a16_gemv_bf16_atomic",
                (4, DType::F16, _) => "w4a16_gemv_batch_f16_atomic",
                (4, DType::BF16, _) => "w4a16_gemv_batch_bf16_atomic",
                (8, DType::F16, _) => "w8a16_gemv_batch_f16_atomic",
                (8, DType::BF16, _) => "w8a16_gemv_batch_bf16_atomic",
                (bits, other, _) => candle_core::bail!(
                    "W{bits}A16Matmul: unsupported (bits, dtype) combo ({bits}, {other:?})"
                ),
            }
        } else {
            // M=1 geometry class by output width: narrow outputs need a deep
            // split to keep the GPU busy, mid ones a narrow tile for
            // threadgroup balance, wide ones are fine at S=16. The batch
            // kernel of a wide output splits K as the wide M=1 kernel does,
            // since the split is the order of the sums and a row must get
            // the same bits in a batch and alone.
            let wide = shape.packed_out >= 1024;
            let class = if m > 1 {
                if wide { 4 } else { 2 }
            } else if shape.packed_out < 512 {
                0
            } else if !wide {
                1
            } else {
                3
            };
            match (self.bits, x.dtype(), class) {
                (4, DType::F16, 0) => "w4a16_gemv_f16",
                (4, DType::BF16, 0) => "w4a16_gemv_bf16",
                (8, DType::F16, 0) => "w8a16_gemv_f16",
                (8, DType::BF16, 0) => "w8a16_gemv_bf16",
                (4, DType::F16, 1) => "w4a16_gemv_t16_f16",
                (4, DType::BF16, 1) => "w4a16_gemv_t16_bf16",
                (8, DType::F16, 1) => "w8a16_gemv_t16_f16",
                (8, DType::BF16, 1) => "w8a16_gemv_t16_bf16",
                (4, DType::F16, 3) => "w4a16_gemv_s16_f16",
                (4, DType::BF16, 3) => "w4a16_gemv_s16_bf16",
                (8, DType::F16, 3) => "w8a16_gemv_s16_f16",
                (8, DType::BF16, 3) => "w8a16_gemv_s16_bf16",
                (4, DType::F16, 4) => "w4a16_gemv_batch_s16_f16",
                (4, DType::BF16, 4) => "w4a16_gemv_batch_s16_bf16",
                (8, DType::F16, 4) => "w8a16_gemv_batch_s16_f16",
                (8, DType::BF16, 4) => "w8a16_gemv_batch_s16_bf16",
                (4, DType::F16, _) => "w4a16_gemv_batch_f16",
                (4, DType::BF16, _) => "w4a16_gemv_batch_bf16",
                (8, DType::F16, _) => "w8a16_gemv_batch_f16",
                (8, DType::BF16, _) => "w8a16_gemv_batch_bf16",
                (bits, other, _) => candle_core::bail!(
                    "W{bits}A16Matmul: unsupported (bits, dtype) combo ({bits}, {other:?})"
                ),
            }
        };

        // Deterministic kernels reduce their k-splits inside one threadgroup,
        // so the split count is the kernel's threadgroup height; the atomic
        // kernels size the grid for occupancy instead. Geometry must mirror
        // the kernel-name classes above.
        let s_rows = if shape.packed_out >= 1024 {
            QDET_S
        } else {
            QDET_A_S
        };
        let det_tgw = if m > 1 || (512..1024).contains(&shape.packed_out) {
            QDET_AB_TGW
        } else {
            QDET_A_TGW
        };
        let (k_splits, chunk) = if atomic {
            const TARGET_THREADS: usize = 32768;
            let k_splits = (TARGET_THREADS / shape.packed_out.max(1))
                .clamp(1, 256)
                .min(shape.in_features.max(1));
            let chunk = shape.in_features.div_ceil(k_splits);
            (shape.in_features.div_ceil(chunk), chunk)
        } else {
            let chunk = shape.in_features.div_ceil(s_rows);
            (shape.in_features.div_ceil(chunk), chunk)
        };
        let group_shift = shape.group_size.trailing_zeros() as usize;
        let device = x.device();
        let out_elems = m * shape.out_features;
        let output = if atomic {
            device.zeros_impl(&Shape::from_dims(&[m, shape.out_features]), DType::F32)?
        } else {
            let buffer = device.new_buffer(out_elems, self.out_dtype, "w4a16_matmul")?;
            MetalStorage::new(buffer, device.clone(), out_elems, self.out_dtype)
        };
        let params = shape.params(
            group_shift,
            k_splits,
            chunk,
            m,
            output.dtype() == DType::F32,
        );
        let dtype_bytes = x.dtype().size_in_bytes();

        let qw_sl = self.qweight.storage_and_layout();
        let qz_sl = self.qzeros.storage_and_layout();
        let sc_sl = self.scales.storage_and_layout();
        let qweight_buf = match &*qw_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("W4A16Matmul: qweight must be Metal-resident"),
        };
        let qzeros_buf = match &*qz_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("W4A16Matmul: qzeros must be Metal-resident"),
        };
        let scales_buf = match &*sc_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("W4A16Matmul: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * dtype_bytes);
        encoder.set_input_buffer(1, Some(qweight_buf), qw_sl.1.start_offset() * 4);
        encoder.set_input_buffer(2, Some(qzeros_buf), qz_sl.1.start_offset() * 4);
        encoder.set_input_buffer(3, Some(scales_buf), sc_sl.1.start_offset() * dtype_bytes);
        encoder.set_output_buffer(4, Some(output.buffer()), 0);
        encoder.set_bytes(5, &params);

        if atomic {
            const TG_WIDTH: usize = 64;
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: shape.packed_out.div_ceil(TG_WIDTH),
                    height: k_splits,
                    depth: 1,
                },
                MTLSize {
                    width: TG_WIDTH,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: shape.packed_out.div_ceil(det_tgw),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: det_tgw,
                    height: s_rows,
                    depth: 1,
                },
            );
        }

        Ok((output, Shape::from_dims(&[m, shape.out_features])))
    }
}

/// Dequantizes an AWQ-packed weight to a dense `[in, out]` tensor in the
/// scales' dtype (prefill path: dequantize once, then dense GEMM).
struct DequantizeW4 {
    qzeros: Tensor,
    scales: Tensor,
    bits: u32,
}

impl CustomOp1 for DequantizeW4 {
    fn name(&self) -> &'static str {
        match self.bits {
            8 => "dequantize-w8",
            _ => "dequantize-w4",
        }
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!(
            "DequantizeW{}: Metal-only; use the CPU dequantize_awq path",
            self.bits
        )
    }

    fn metal_fwd(&self, qweight: &MetalStorage, qw_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if !qw_l.is_contiguous() {
            candle_core::bail!("DequantizeW{}: qweight must be contiguous", self.bits);
        }
        let qw_dims = qw_l.dims();
        if qw_dims.len() != 2 {
            candle_core::bail!(
                "DequantizeW{}: qweight must be 2-D [in, out/pack_factor]",
                self.bits
            );
        }
        let (in_features, packed_out) = (qw_dims[0], qw_dims[1]);
        let (groups, out_features) = self.scales.dims2()?;
        if self.qzeros.dims() != [groups, packed_out] {
            candle_core::bail!(
                "DequantizeW{}: qzeros shape {:?} != [{groups}, {packed_out}]",
                self.bits,
                self.qzeros.dims()
            );
        }
        let shape = AwqShape::new_bits(in_features, packed_out, groups, out_features, self.bits)?;

        let out_dtype = self.scales.dtype();
        let kernel_name = match (self.bits, out_dtype) {
            (4, DType::F16) => "dequantize_w4_f16",
            (4, DType::BF16) => "dequantize_w4_bf16",
            (8, DType::F16) => "dequantize_w8_f16",
            (8, DType::BF16) => "dequantize_w8_bf16",
            (bits, other) => candle_core::bail!(
                "DequantizeW{bits}: unsupported (bits, dtype) combo ({bits}, {other:?})"
            ),
        };
        let dtype_bytes = out_dtype.size_in_bytes();
        let out_elems = in_features * out_features;
        let device = qweight.device();
        let output = device.new_buffer(out_elems, out_dtype, "dequant_w4")?;
        let params = shape.params(0, 0, 0, 1, false);

        let qz_sl = self.qzeros.storage_and_layout();
        let sc_sl = self.scales.storage_and_layout();
        let qzeros_buf = match &*qz_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("DequantizeW4: qzeros must be Metal-resident"),
        };
        let scales_buf = match &*sc_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("DequantizeW4: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(qweight.buffer()), qw_l.start_offset() * 4);
        encoder.set_input_buffer(1, Some(qzeros_buf), qz_sl.1.start_offset() * 4);
        encoder.set_input_buffer(2, Some(scales_buf), sc_sl.1.start_offset() * dtype_bytes);
        encoder.set_output_buffer(3, Some(&*output), 0);
        encoder.set_bytes(4, &params);

        const TG_WIDTH: usize = 64;
        encoder.dispatch_thread_groups(
            MTLSize {
                width: in_features.div_ceil(TG_WIDTH),
                height: packed_out,
                depth: 1,
            },
            MTLSize {
                width: TG_WIDTH,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, out_dtype),
            Shape::from_dims(&[in_features, out_features]),
        ))
    }
}

/// AWQ W4A16 decode GEMV: `x [m, in]` (m in 1..=8) times the packed weight,
/// returned as `[m, out]` in `x`'s dtype.
///
/// ## Errors
/// Fails off-Metal, when `m > 8`, or on packing, shape, or dtype mismatches.
#[cfg(test)]
pub fn w4a16_matmul(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
) -> Result<Tensor> {
    wna16_matmul_to(x, qweight, qzeros, scales, 4, x.dtype())
}

/// W8A16 decode GEMV over the AWQ-layout 8-bit packing; same contract as
/// [`w4a16_matmul`].
///
/// ## Errors
/// Fails off-Metal, when `m > 8`, or on packing, shape, or dtype mismatches.
#[cfg(test)]
pub fn w8a16_matmul(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
) -> Result<Tensor> {
    wna16_matmul_to(x, qweight, qzeros, scales, 8, x.dtype())
}

/// The AWQ-layout decode GEMV of `bits` width with its output in
/// `out_dtype`, stored by the kernel itself: it accumulates in F32, which
/// the vocabulary projection keeps so the sampler never meets BF16 ties,
/// and the other layers round to their dtype.
///
/// ## Errors
/// Propagates validation and dispatch failures from [`W4A16Matmul`].
pub fn wna16_matmul_to(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: u32,
    out_dtype: DType,
) -> Result<Tensor> {
    let out = x.apply_op1_no_bwd(&W4A16Matmul {
        qweight: qweight.clone(),
        qzeros: qzeros.clone(),
        scales: scales.clone(),
        bits,
        out_dtype,
    })?;
    if out.dtype() == out_dtype {
        Ok(out)
    } else {
        out.to_dtype(out_dtype)
    }
}

/// Dequantizes an AWQ W4 weight to dense `[in, out]` in the scales' dtype.
///
/// ## Errors
/// Fails off-Metal or on packing or shape mismatches.
pub fn dequantize_w4(qweight: &Tensor, qzeros: &Tensor, scales: &Tensor) -> Result<Tensor> {
    qweight.apply_op1_no_bwd(&DequantizeW4 {
        qzeros: qzeros.clone(),
        scales: scales.clone(),
        bits: 4,
    })
}

/// Dequantizes an AWQ-layout W8 weight to dense `[in, out]` in the scales'
/// dtype.
///
/// ## Errors
/// Fails off-Metal or on packing or shape mismatches.
pub fn dequantize_w8(qweight: &Tensor, qzeros: &Tensor, scales: &Tensor) -> Result<Tensor> {
    qweight.apply_op1_no_bwd(&DequantizeW4 {
        qzeros: qzeros.clone(),
        scales: scales.clone(),
        bits: 8,
    })
}

/// Kernel argument block for the GPTQ GEMV/dequant kernels; field order and
/// types must match `GptqParams` in `quant_kernels.metal`.
#[repr(C)]
struct GptqParams {
    in_features: u32,
    out_features: u32,
    group_size: u32,
    group_shift: u32,
    k_splits: u32,
    chunk: u32,
    m: u32,
    out_f32: u32,
}

/// Validated geometry of a GPTQ-layout weight: input-packed `qweight`
/// `[in/pack_factor, out]` with `scales` `[groups, out]`.
struct GptqShape {
    in_features: usize,
    out_features: usize,
    group_size: usize,
    packed_in: usize,
}

impl GptqShape {
    /// Checks the packing arithmetic for a `bits`-wide GPTQ layout.
    ///
    /// ## Errors
    /// Fails when `in_features` is not divisible by `groups` or
    /// `out_features` is not divisible by the pack factor.
    fn new_bits(packed_in: usize, out_features: usize, groups: usize, bits: u32) -> Result<Self> {
        let pack_factor = (32 / bits) as usize;
        let in_features = packed_in * pack_factor;
        if groups == 0 || !in_features.is_multiple_of(groups) {
            candle_core::bail!(
                "GPTQ-W{bits}A16: in_features {in_features} not divisible by groups {groups}"
            );
        }
        if !out_features.is_multiple_of(pack_factor) {
            candle_core::bail!(
                "GPTQ-W{bits}A16: out_features {out_features} not divisible by pack_factor {pack_factor}"
            );
        }
        Ok(Self {
            in_features,
            out_features,
            group_size: in_features / groups,
            packed_in,
        })
    }

    /// Fills the kernel argument block for one dispatch.
    fn params(
        &self,
        group_shift: usize,
        k_splits: usize,
        chunk: usize,
        m: usize,
        out_f32: bool,
    ) -> GptqParams {
        GptqParams {
            in_features: self.in_features as u32,
            out_features: self.out_features as u32,
            group_size: self.group_size as u32,
            group_shift: group_shift as u32,
            k_splits: k_splits as u32,
            chunk: chunk as u32,
            m: m as u32,
            out_f32: u32::from(out_f32),
        }
    }
}

/// GPTQ decode GEMV: the input-packed counterpart of [`W4A16Matmul`], with
/// the same F32 accumulation stored once in `out_dtype`, deterministic
/// fixed-order reduction, and [`QUANT_GEMV_ATOMIC`] escape hatch.
struct GptqMatmul {
    qweight: Tensor,
    qzeros: Tensor,
    scales: Tensor,
    bits: u32,
    out_dtype: DType,
}

impl CustomOp1 for GptqMatmul {
    fn name(&self) -> &'static str {
        match self.bits {
            8 => "gptq8-matmul",
            _ => "gptq4-matmul",
        }
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!(
            "GptqMatmul (bits={}): Metal-only; use the CPU dequantize_gptq path",
            self.bits
        )
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        let pack_factor = (32 / self.bits) as usize;
        if !x_l.is_contiguous() {
            candle_core::bail!("GptqMatmul: x must be contiguous");
        }
        let x_dims = x_l.dims();
        if x_dims.len() != 2 || !(1..=8).contains(&x_dims[0]) {
            candle_core::bail!(
                "GptqMatmul: x must be [m, in] with m in 1..=8 (decode GEMV path), got {x_dims:?}"
            );
        }
        let m = x_dims[0];
        let in_features = x_dims[1];

        let (packed_in, qw_out) = self.qweight.dims2()?;
        let (groups, out_features) = self.scales.dims2()?;
        if qw_out != out_features {
            candle_core::bail!(
                "GptqMatmul: qweight dim1 {qw_out} != scales out_features {out_features}"
            );
        }
        let qz_dims = self.qzeros.dims();
        if qz_dims.len() != 2 || qz_dims[0] != groups || qz_dims[1] * pack_factor != out_features {
            candle_core::bail!(
                "GptqMatmul: qzeros shape {:?} != [{groups}, {}]",
                qz_dims,
                out_features / pack_factor
            );
        }

        let shape = GptqShape::new_bits(packed_in, out_features, groups, self.bits)?;
        if in_features != shape.in_features {
            candle_core::bail!(
                "GptqMatmul: x in_features {in_features} != weight in_features {}",
                shape.in_features
            );
        }
        if self.scales.dtype() != x.dtype() {
            candle_core::bail!(
                "GptqMatmul: scales dtype {:?} must match x dtype {:?}",
                self.scales.dtype(),
                x.dtype()
            );
        }
        if !shape.group_size.is_power_of_two() {
            candle_core::bail!(
                "GptqMatmul: group_size {} must be a power of two",
                shape.group_size
            );
        }

        let atomic = quant_gemv_atomic();
        let kernel_name = if atomic {
            match (self.bits, x.dtype(), m) {
                (4, DType::F16, 1) => "gptq4_gemv_f16_atomic",
                (4, DType::BF16, 1) => "gptq4_gemv_bf16_atomic",
                (8, DType::F16, 1) => "gptq8_gemv_f16_atomic",
                (8, DType::BF16, 1) => "gptq8_gemv_bf16_atomic",
                (4, DType::F16, _) => "gptq4_gemv_batch_f16_atomic",
                (4, DType::BF16, _) => "gptq4_gemv_batch_bf16_atomic",
                (8, DType::F16, _) => "gptq8_gemv_batch_f16_atomic",
                (8, DType::BF16, _) => "gptq8_gemv_batch_bf16_atomic",
                (bits, other, _) => candle_core::bail!(
                    "GptqMatmul: unsupported (bits, dtype) combo ({bits}, {other:?})"
                ),
            }
        } else {
            match (self.bits, x.dtype(), m) {
                (4, DType::F16, 1) => "gptq4_gemv_f16",
                (4, DType::BF16, 1) => "gptq4_gemv_bf16",
                (8, DType::F16, 1) => "gptq8_gemv_f16",
                (8, DType::BF16, 1) => "gptq8_gemv_bf16",
                (4, DType::F16, _) => "gptq4_gemv_batch_f16",
                (4, DType::BF16, _) => "gptq4_gemv_batch_bf16",
                (8, DType::F16, _) => "gptq8_gemv_batch_f16",
                (8, DType::BF16, _) => "gptq8_gemv_batch_bf16",
                (bits, other, _) => candle_core::bail!(
                    "GptqMatmul: unsupported (bits, dtype) combo ({bits}, {other:?})"
                ),
            }
        };

        // Same split-count rules as the AWQ path above; `chunk` must
        // additionally be a multiple of pack_factor (kernel iterates whole
        // words).
        let s_rows = if m == 1 { QDET_S } else { QDET_S_BATCH };
        let (k_splits, chunk) = if atomic {
            const TARGET_THREADS: usize = 32768;
            let k_splits = (TARGET_THREADS / shape.out_features.max(1))
                .clamp(1, 256)
                .min(shape.in_features.max(1));
            let raw_chunk = shape.in_features.div_ceil(k_splits);
            let chunk = raw_chunk.div_ceil(pack_factor) * pack_factor;
            (shape.in_features.div_ceil(chunk), chunk)
        } else {
            let raw_chunk = shape.in_features.div_ceil(s_rows);
            let chunk = raw_chunk.div_ceil(pack_factor) * pack_factor;
            (shape.in_features.div_ceil(chunk), chunk)
        };
        let group_shift = shape.group_size.trailing_zeros() as usize;
        let device = x.device();
        let out_elems = m * shape.out_features;
        let output = if atomic {
            device.zeros_impl(&Shape::from_dims(&[m, shape.out_features]), DType::F32)?
        } else {
            let buffer = device.new_buffer(out_elems, self.out_dtype, "gptq_matmul")?;
            MetalStorage::new(buffer, device.clone(), out_elems, self.out_dtype)
        };
        let params = shape.params(
            group_shift,
            k_splits,
            chunk,
            m,
            output.dtype() == DType::F32,
        );
        let dtype_bytes = x.dtype().size_in_bytes();

        let qw_sl = self.qweight.storage_and_layout();
        let qz_sl = self.qzeros.storage_and_layout();
        let sc_sl = self.scales.storage_and_layout();
        let qweight_buf = match &*qw_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("GptqMatmul: qweight must be Metal-resident"),
        };
        let qzeros_buf = match &*qz_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("GptqMatmul: qzeros must be Metal-resident"),
        };
        let scales_buf = match &*sc_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("GptqMatmul: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * dtype_bytes);
        encoder.set_input_buffer(1, Some(qweight_buf), qw_sl.1.start_offset() * 4);
        encoder.set_input_buffer(2, Some(qzeros_buf), qz_sl.1.start_offset() * 4);
        encoder.set_input_buffer(3, Some(scales_buf), sc_sl.1.start_offset() * dtype_bytes);
        encoder.set_output_buffer(4, Some(output.buffer()), 0);
        encoder.set_bytes(5, &params);

        if atomic {
            const TG_WIDTH: usize = 64;
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: shape.out_features.div_ceil(TG_WIDTH),
                    height: k_splits,
                    depth: 1,
                },
                MTLSize {
                    width: TG_WIDTH,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: shape.out_features.div_ceil(QDET_TGW),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: QDET_TGW,
                    height: s_rows,
                    depth: 1,
                },
            );
        }

        Ok((output, Shape::from_dims(&[m, shape.out_features])))
    }
}

/// Dequantizes a GPTQ-packed weight to a dense `[in, out]` tensor in the
/// scales' dtype (prefill path: dequantize once, then dense GEMM).
struct DequantizeGptqPacked {
    qzeros: Tensor,
    scales: Tensor,
    bits: u32,
}

impl CustomOp1 for DequantizeGptqPacked {
    fn name(&self) -> &'static str {
        match self.bits {
            8 => "dequantize-gptq8",
            _ => "dequantize-gptq4",
        }
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!(
            "DequantizeGptq{}: Metal-only; use the CPU dequantize_gptq path",
            self.bits
        )
    }

    fn metal_fwd(&self, qweight: &MetalStorage, qw_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if !qw_l.is_contiguous() {
            candle_core::bail!("DequantizeGptq{}: qweight must be contiguous", self.bits);
        }
        let pack_factor = (32 / self.bits) as usize;
        let qw_dims = qw_l.dims();
        if qw_dims.len() != 2 {
            candle_core::bail!(
                "DequantizeGptq{}: qweight must be 2-D [in/pack_factor, out]",
                self.bits
            );
        }
        let (packed_in, out_features) = (qw_dims[0], qw_dims[1]);
        let (groups, sc_out) = self.scales.dims2()?;
        if sc_out != out_features {
            candle_core::bail!(
                "DequantizeGptq{}: scales dim1 {sc_out} != qweight dim1 {out_features}",
                self.bits
            );
        }
        let qz_dims = self.qzeros.dims();
        if qz_dims.len() != 2 || qz_dims[0] != groups || qz_dims[1] * pack_factor != out_features {
            candle_core::bail!(
                "DequantizeGptq{}: qzeros shape {:?} != [{groups}, {}]",
                self.bits,
                qz_dims,
                out_features / pack_factor
            );
        }
        let shape = GptqShape::new_bits(packed_in, out_features, groups, self.bits)?;

        let out_dtype = self.scales.dtype();
        let kernel_name = match (self.bits, out_dtype) {
            (4, DType::F16) => "dequantize_gptq4_f16",
            (4, DType::BF16) => "dequantize_gptq4_bf16",
            (8, DType::F16) => "dequantize_gptq8_f16",
            (8, DType::BF16) => "dequantize_gptq8_bf16",
            (bits, other) => candle_core::bail!(
                "DequantizeGptq{bits}: unsupported (bits, dtype) combo ({bits}, {other:?})"
            ),
        };
        let dtype_bytes = out_dtype.size_in_bytes();
        let out_elems = shape.in_features * shape.out_features;
        let device = qweight.device();
        let output = device.new_buffer(out_elems, out_dtype, "dequant_gptq")?;
        let params = shape.params(0, 0, 0, 1, false);

        let qz_sl = self.qzeros.storage_and_layout();
        let sc_sl = self.scales.storage_and_layout();
        let qzeros_buf = match &*qz_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("DequantizeGptq: qzeros must be Metal-resident"),
        };
        let scales_buf = match &*sc_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("DequantizeGptq: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(qweight.buffer()), qw_l.start_offset() * 4);
        encoder.set_input_buffer(1, Some(qzeros_buf), qz_sl.1.start_offset() * 4);
        encoder.set_input_buffer(2, Some(scales_buf), sc_sl.1.start_offset() * dtype_bytes);
        encoder.set_output_buffer(3, Some(&*output), 0);
        encoder.set_bytes(4, &params);

        const TG_WIDTH: usize = 64;
        encoder.dispatch_thread_groups(
            MTLSize {
                width: shape.packed_in.div_ceil(TG_WIDTH),
                height: shape.out_features,
                depth: 1,
            },
            MTLSize {
                width: TG_WIDTH,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, out_dtype),
            Shape::from_dims(&[shape.in_features, shape.out_features]),
        ))
    }
}

/// GPTQ decode GEMV: `x [m, in]` (m in 1..=8) times the input-packed weight,
/// returned as `[m, out]` in `x`'s dtype.
///
/// ## Errors
/// Fails off-Metal, when `m > 8`, or on packing, shape, or dtype mismatches.
#[cfg(test)]
pub fn gptq_matmul(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: u32,
) -> Result<Tensor> {
    gptq_matmul_to(x, qweight, qzeros, scales, bits, x.dtype())
}

/// The GPTQ decode GEMV with its output in `out_dtype`, F32 kept as
/// accumulated (see [`wna16_matmul_to`]).
///
/// ## Errors
/// Fails off-Metal, when `m > 8`, or on packing, shape, or dtype mismatches.
pub fn gptq_matmul_to(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: u32,
    out_dtype: DType,
) -> Result<Tensor> {
    let out = x.apply_op1_no_bwd(&GptqMatmul {
        qweight: qweight.clone(),
        qzeros: qzeros.clone(),
        scales: scales.clone(),
        bits,
        out_dtype,
    })?;
    if out.dtype() == out_dtype {
        Ok(out)
    } else {
        out.to_dtype(out_dtype)
    }
}

/// Dequantizes a GPTQ weight to dense `[in, out]` in the scales' dtype.
///
/// ## Errors
/// Fails off-Metal or on packing or shape mismatches.
pub fn dequantize_gptq_packed(
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: u32,
) -> Result<Tensor> {
    qweight.apply_op1_no_bwd(&DequantizeGptqPacked {
        qzeros: qzeros.clone(),
        scales: scales.clone(),
        bits,
    })
}

/// Metal 4 source for the TensorOps (Metal Performance Primitives) kernels:
/// BF16 GEMM, staged quant GEMM, and Flash Attention on `mpp::tensor_ops`,
/// which engages the M5 neural accelerator (macOS 26+).
const MPP_GEMM_SOURCE: &str = include_str!("mpp_gemm.metal");

/// Minimum M routed onto the TensorOps GEMM. Below it the GEMV/batch kernels
/// and candle GEMM win; from here up MPP wins on M5 (1.96x at M=64 rising to
/// 3.6x at M=256 vs candle BF16 GEMM, see `mpp_gemm_perf_probe`).
pub const MPP_GEMM_MIN_M: usize = 64;

/// Compiled TensorOps libraries per device registry id; `None` caches a
/// failed compile so availability is probed once per device.
static MPP_LIBRARIES: OnceLock<Mutex<HashMap<u64, Option<Library>>>> = OnceLock::new();

/// Compiled TensorOps pipelines, keyed by `(device registry id, kernel name)`.
static MPP_PIPELINES: OnceLock<Mutex<HashMap<(u64, &'static str), ComputePipeline>>> =
    OnceLock::new();

/// Set when the MPP library compiles but a pipeline fails to build (seen on
/// virtualized GPUs that expose Metal 4 without full backend support). Once
/// set, every selector reports unavailable and callers stay on the fallback
/// kernels for the rest of the process.
static MPP_RUNTIME_BROKEN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Reads [`MPP_RUNTIME_BROKEN`].
fn mpp_runtime_broken() -> bool {
    MPP_RUNTIME_BROKEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Compiles the TensorOps library once per device and caches the result.
///
/// Returns `None` when the runtime is marked broken, `OXYDLLM_DISABLE_MPP`
/// is set, or the Metal 4 source fails to compile (older OS without MPP);
/// callers then stay on the candle GEMM.
fn mpp_library(device: &candle_metal_kernels::metal::Device) -> Option<Library> {
    if mpp_runtime_broken() {
        return None;
    }
    let cache = MPP_LIBRARIES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .entry(device.registry_id())
        .or_insert_with(|| {
            if std::env::var("OXYDLLM_DISABLE_MPP").is_ok() {
                tracing::info!("TensorOps GEMM disabled via OXYDLLM_DISABLE_MPP");
                return None;
            }
            use objc2_foundation::NSString;
            use objc2_metal::MTLLanguageVersion;
            let opts = exact_math();
            opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
            match device.as_ref().newLibraryWithSource_options_error(
                &NSString::from_str(MPP_GEMM_SOURCE),
                Some(&opts),
            ) {
                Ok(lib) => {
                    tracing::info!(
                        "TensorOps GEMM available: large-M matmuls use the Metal 4 tensor path"
                    );
                    Some(Library::new(lib))
                }
                Err(e) => {
                    tracing::info!(
                        "TensorOps GEMM unavailable, staying on candle GEMM: {}",
                        e.localizedDescription()
                    );
                    None
                }
            }
        })
        .clone()
}

/// Whether the TensorOps GEMM path is usable on this device.
pub fn mpp_gemm_available(device: &candle_metal_kernels::metal::Device) -> bool {
    mpp_library(device).is_some()
}

/// Whether this GPU builds every kernel the weights candle cannot serve need:
/// the staged GEMM, both matvecs and the gather of each kind.
///
/// The library compiling is not enough. A virtualized GPU can compile the
/// source and still refuse a pipeline over cooperative tensors, and a weight
/// that only these kernels decode has no other path, so the loader asks this
/// before holding one and refuses the file when the answer is no. The
/// pipelines built here are the ones the forward uses, cached.
pub fn mpp_owned_kernels_available(device: &candle_metal_kernels::metal::Device) -> bool {
    if !mpp_gemm_available(device) {
        return false;
    }
    [WeightKind::Iq4Nl, WeightKind::Iq4Xs, WeightKind::Iq3S]
        .into_iter()
        .flat_map(|kind| {
            kind.staged_kernels().into_iter().map(Some).chain([
                kind.matvec_kernel(false),
                kind.matvec_kernel(true),
                kind.gather_kernel(),
            ])
        })
        .flatten()
        .all(|name| get_or_compile_mpp_pipeline(device, name).is_ok())
}

/// Builds `kernel_name` from the TensorOps library on first use and caches
/// the pipeline per device.
///
/// A missing kernel or failed pipeline build sets [`MPP_RUNTIME_BROKEN`]
/// (seen on virtualized GPUs that expose Metal 4 without full backend
/// support), permanently disabling the TensorOps path for this process.
///
/// ## Errors
/// Fails when the library is unavailable, the kernel is missing, or the
/// pipeline cannot be built.
fn get_or_compile_mpp_pipeline(
    device: &candle_metal_kernels::metal::Device,
    kernel_name: &'static str,
) -> Result<ComputePipeline> {
    let cache = MPP_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.registry_id(), kernel_name);
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(p) = guard.get(&key) {
        return Ok(p.clone());
    }
    let lib = mpp_library(device)
        .ok_or_else(|| candle_core::Error::Msg("mpp library unavailable".into()))?;
    let func = lib.get_function(kernel_name, None).map_err(|e| {
        MPP_RUNTIME_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
        tracing::warn!("TensorOps disabled: kernel '{kernel_name}' missing from library: {e}");
        candle_core::Error::Msg(format!("mpp kernel '{kernel_name}': {e}"))
    })?;
    let pipeline = match device
        .as_ref()
        .newComputePipelineStateWithFunction_error(func.as_ref())
    {
        Ok(raw) => ComputePipeline::new(raw),
        Err(e) => {
            MPP_RUNTIME_BROKEN.store(true, std::sync::atomic::Ordering::Relaxed);
            tracing::warn!(
                "TensorOps disabled: pipeline '{kernel_name}' failed to build on this GPU, \
                 falling back to standard kernels: {}",
                e.localizedDescription()
            );
            return Err(candle_core::Error::Msg(format!(
                "mpp pipeline '{kernel_name}': {}",
                e.localizedDescription()
            )));
        }
    };
    guard.insert(key, pipeline.clone());
    Ok(pipeline)
}

/// Kernel argument block for the TensorOps BF16 GEMM; must match
/// `MppGemmParams` in `mpp_gemm.metal`.
#[repr(C)]
struct MppGemmParams {
    m: i32,
    n: i32,
    k: i32,
}

/// Output tile edge (rows and columns) per TensorOps GEMM threadgroup; must
/// match the kernel's tile constants.
const MPP_GEMM_TILE: usize = 64;

/// The tile of the staged GEMM, rows of the activation by columns of the
/// weight one threadgroup serves. The tile never touches the bits, since
/// every tile reduces `k` in the same order (the row-invariance tests hold a
/// row through each tile against the row alone), so which tiles serve a
/// prompt is a matter of speed alone, decided by [`StagedTile::cut`].
///
/// Two costs decide it, both measured on an M5 on 2026-12-26 on the shapes
/// of four checkpoints. A staged tile of the weight is dequantized once for
/// the rows of its threadgroup, so a taller tile pays less of it per
/// multiply: the accumulator of a threadgroup holds 8192 products, 128 rows
/// by 64 columns or 256 by 32, and 256x32 is 8 to 15% faster than 128x64 at
/// 1024 rows, except on a weight wider than about ten thousand outputs past
/// 512 rows, where 128x64 measured up to a half faster. And a tile that is
/// not full costs nearly what a full one costs (257 rows through 256x32 take
/// 1.86 times the 256), so the rows under the last whole tile go to shorter
/// tiles instead of one more tall one. The grid of a dispatch is derived
/// from its tile, so a kernel retuned to another one cannot leave rows or
/// columns uncomputed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StagedTile {
    M128N64,
    M128N32,
    M64N32,
    M32N32,
    M256N32,
}

impl StagedTile {
    /// Widest weight, in outputs, the 256x32 tile serves past
    /// [`Self::TALL_MAX_ROWS_WIDE`] rows.
    const TALL_MAX_COLS: usize = 10240;
    /// Rows up to which the 256x32 tile serves a weight of any width.
    const TALL_MAX_ROWS_WIDE: usize = 512;

    /// The dispatches `m` rows through a weight of `n` outputs are cut into,
    /// top to bottom, each a tile and how many rows of that tile.
    ///
    /// Whole tall tiles first, then the rows left under them, counted in
    /// spans of 32: one tile of 32, 64 or 128 rows for up to four spans, 128
    /// and 32 for five, 128 and 64 for six, one more tall tile for seven. As
    /// measured, 128 and 32 are 20 to 30% faster than a 256 for 150 rows and
    /// 128 and 64 are 8 to 16% faster for 180, while 64 and 32 lose up to
    /// 11% to a single 128 for 70.
    fn cut(m: usize, n: usize) -> Vec<(Self, usize)> {
        let main = if n > Self::TALL_MAX_COLS && m > Self::TALL_MAX_ROWS_WIDE {
            Self::M128N64
        } else {
            Self::M256N32
        };
        let spans = m.div_ceil(32);
        let per_main = main.rows() / 32;
        let (mut whole, rest) = (spans / per_main, spans % per_main);
        let under: &[Self] = match rest {
            0 => &[],
            1 => &[Self::M32N32],
            2 => &[Self::M64N32],
            3 | 4 => &[Self::M128N32],
            5 => &[Self::M128N32, Self::M32N32],
            6 => &[Self::M128N32, Self::M64N32],
            _ => {
                whole += 1;
                &[]
            }
        };
        (whole > 0)
            .then_some((main, whole))
            .into_iter()
            .chain(under.iter().map(|&tile| (tile, 1)))
            .collect()
    }

    fn rows(self) -> usize {
        match self {
            Self::M256N32 => 256,
            Self::M128N64 | Self::M128N32 => 128,
            Self::M64N32 => 64,
            Self::M32N32 => 32,
        }
    }

    fn cols(self) -> usize {
        match self {
            Self::M128N64 => 64,
            _ => 32,
        }
    }
}

/// TensorOps BF16 GEMM `x [m, k] @ b [k, n]`, accepting `b` either
/// contiguous (`nn` kernel) or as a transposed view with stride `[1, k]`
/// (`nt` kernel).
struct MppMatmul {
    b: Tensor,
}

impl CustomOp1 for MppMatmul {
    fn name(&self) -> &'static str {
        "mpp-matmul"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MppMatmul: Metal-only")
    }

    fn metal_fwd(&self, a: &MetalStorage, a_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if a.dtype() != DType::BF16 || self.b.dtype() != DType::BF16 {
            candle_core::bail!("MppMatmul: BF16 only");
        }
        if !a_l.is_contiguous() {
            candle_core::bail!("MppMatmul: x must be contiguous");
        }
        let a_dims = a_l.dims();
        if a_dims.len() != 2 {
            candle_core::bail!("MppMatmul: x must be 2-D, got {a_dims:?}");
        }
        let (m, k) = (a_dims[0], a_dims[1]);
        let (kb, n) = self.b.dims2()?;
        if kb != k {
            candle_core::bail!("MppMatmul: x k {k} != b k {kb}");
        }

        let b_sl = self.b.storage_and_layout();
        let b_l = &b_sl.1;
        let kernel = if b_l.is_contiguous() {
            "mpp_gemm_bf16_nn"
        } else if b_l.stride() == [1, k] {
            "mpp_gemm_bf16_nt"
        } else {
            candle_core::bail!(
                "MppMatmul: unsupported b layout (stride {:?})",
                b_l.stride()
            );
        };
        let b_buf = match &*b_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("MppMatmul: b must be Metal-resident"),
        };

        let device = a.device();
        let out_elems = m * n;
        let output = device.new_buffer(out_elems, DType::BF16, "mpp_matmul")?;
        let params = MppGemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
        };

        let pipeline = get_or_compile_mpp_pipeline(device.device(), kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(a.buffer()), a_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(b_buf), b_l.start_offset() * 2);
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(3, &params);

        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(MPP_GEMM_TILE),
                height: m.div_ceil(MPP_GEMM_TILE),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::BF16),
            Shape::from_dims(&[m, n]),
        ))
    }
}

/// Unconditional TensorOps BF16 GEMM; prefer [`maybe_mpp_matmul`], which
/// checks eligibility first.
///
/// ## Errors
/// Fails off-Metal, on non-BF16 dtypes, an unsupported `b` layout, or when
/// the TensorOps pipeline cannot be built.
pub fn mpp_matmul(x: &Tensor, b: &Tensor) -> Result<Tensor> {
    x.apply_op1_no_bwd(&MppMatmul { b: b.clone() })
}

/// Routes `x @ b` onto the TensorOps GEMM when profitable, else `Ok(None)`.
///
/// Declines for non-BF16 dtypes, off-Metal tensors, `m` below
/// [`MPP_GEMM_MIN_M`] outside a prefill, unsupported layouts, or an
/// unavailable library, and also when the runtime turns out broken mid-call;
/// the caller then falls back to the candle GEMM. A prefill takes the
/// TensorOps GEMM whatever its row count, so a prompt gets the same bits
/// prefilled alone, beside others or behind a cached prefix (see
/// [`crate::common::phase`]); candle's GEMM, which serves decode, gives a
/// row the same bits in any batch of its own.
///
/// ## Errors
/// Propagates kernel failures other than a broken TensorOps runtime.
pub fn maybe_mpp_matmul(x: &Tensor, b: &Tensor) -> Result<Option<Tensor>> {
    if x.dtype() != DType::BF16 || b.dtype() != DType::BF16 {
        return Ok(None);
    }
    let candle_core::Device::Metal(md) = x.device() else {
        return Ok(None);
    };
    let dims = x.dims();
    let prefill = crate::common::phase::current() == Some(crate::common::phase::Phase::Prefill);
    if dims.len() != 2 || (dims[0] < MPP_GEMM_MIN_M && !prefill) || !x.is_contiguous() {
        return Ok(None);
    }
    let k = dims[1];
    let b_dims = b.dims();
    if b_dims.len() != 2 || b_dims[0] != k {
        return Ok(None);
    }
    if !(b.is_contiguous() || b.stride() == [1, k]) {
        return Ok(None);
    }
    if !mpp_gemm_available(md.device()) {
        return Ok(None);
    }
    match mpp_matmul(x, b) {
        Ok(y) => Ok(Some(y)),
        Err(_) if mpp_runtime_broken() => Ok(None),
        Err(e) => Err(e),
    }
}

/// Kernel argument block for the staged quant TensorOps GEMM; must match
/// `MppQuantGemmParams` in `mpp_gemm.metal`.
#[repr(C)]
struct MppQuantGemmParams {
    m: i32,
    n: i32,
    k: i32,
    group_shift: i32,
    row0: i32,
}

/// `x [m, k] @ dequant(qweight) [k, n]` on the TensorOps path, dequantizing
/// B per-tile into threadgroup memory instead of materializing the dense
/// weight. Supports the AWQ layout (`PackDim::Out`, arbitrary zero-points,
/// covers AWQ, compressed-tensors INT4, W8A16) and the GPTQ layout
/// (`PackDim::In`).
struct MppQuantMatmul {
    qweight: Tensor,
    qzeros: Tensor,
    scales: Tensor,
    bits: u32,
    pack_dim: crate::common::awq::PackDim,
}

/// A GGUF weight the staged TensorOps GEMM reads where candle keeps it.
///
/// Candle's `QTensor` owns the Metal buffer behind a quantized weight and does
/// not hand it out, so the loader takes this handle at the moment it builds
/// the storage, before the `QTensor` wraps it. The buffer is shared, not
/// copied: candle's quantized matmul keeps serving the small-M shapes of
/// decode from the same bytes while the staged GEMM serves prefill, and the
/// weights are read-only, so the two readers never disagree.
///
/// A GGUF block quantization this crate's kernels read, including the
/// importance-quantized ones candle has no name for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightKind {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
    Iq3S,
}

impl WeightKind {
    /// The kind a candle block type maps to, or `None` for a dense type.
    pub fn from_candle(dtype: GgmlDType) -> Option<Self> {
        Some(match dtype {
            GgmlDType::Q4_0 => Self::Q4_0,
            GgmlDType::Q4_1 => Self::Q4_1,
            GgmlDType::Q5_0 => Self::Q5_0,
            GgmlDType::Q5_1 => Self::Q5_1,
            GgmlDType::Q8_0 => Self::Q8_0,
            GgmlDType::Q2K => Self::Q2K,
            GgmlDType::Q3K => Self::Q3K,
            GgmlDType::Q4K => Self::Q4K,
            GgmlDType::Q5K => Self::Q5K,
            GgmlDType::Q6K => Self::Q6K,
            _ => return None,
        })
    }

    /// The kind a ggml type id names when candle has no name for it: the
    /// importance-quantized types this crate decodes on its own.
    pub fn from_ggml_id_iq(id: u32) -> Option<Self> {
        match id {
            20 => Some(Self::Iq4Nl),
            21 => Some(Self::Iq3S),
            23 => Some(Self::Iq4Xs),
            _ => None,
        }
    }

    /// Weights per block.
    pub fn block_elems(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Iq4Nl => 32,
            _ => 256,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K | Self::Iq3S => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }

    /// The staged GEMM kernels that read this kind at prefill, one per
    /// [`StagedTile`] in the order of its variants.
    fn staged_kernels(self) -> [&'static str; 5] {
        match self {
            Self::Q4_0 => [
                "mpp_gemm_q4_0_staged",
                "mpp_gemm_q4_0_staged_128x32",
                "mpp_gemm_q4_0_staged_64x32",
                "mpp_gemm_q4_0_staged_32x32",
                "mpp_gemm_q4_0_staged_256x32",
            ],
            Self::Q4_1 => [
                "mpp_gemm_q4_1_staged",
                "mpp_gemm_q4_1_staged_128x32",
                "mpp_gemm_q4_1_staged_64x32",
                "mpp_gemm_q4_1_staged_32x32",
                "mpp_gemm_q4_1_staged_256x32",
            ],
            Self::Q5_0 => [
                "mpp_gemm_q5_0_staged",
                "mpp_gemm_q5_0_staged_128x32",
                "mpp_gemm_q5_0_staged_64x32",
                "mpp_gemm_q5_0_staged_32x32",
                "mpp_gemm_q5_0_staged_256x32",
            ],
            Self::Q5_1 => [
                "mpp_gemm_q5_1_staged",
                "mpp_gemm_q5_1_staged_128x32",
                "mpp_gemm_q5_1_staged_64x32",
                "mpp_gemm_q5_1_staged_32x32",
                "mpp_gemm_q5_1_staged_256x32",
            ],
            Self::Q8_0 => [
                "mpp_gemm_q8_0_staged",
                "mpp_gemm_q8_0_staged_128x32",
                "mpp_gemm_q8_0_staged_64x32",
                "mpp_gemm_q8_0_staged_32x32",
                "mpp_gemm_q8_0_staged_256x32",
            ],
            Self::Q2K => [
                "mpp_gemm_q2k_staged",
                "mpp_gemm_q2k_staged_128x32",
                "mpp_gemm_q2k_staged_64x32",
                "mpp_gemm_q2k_staged_32x32",
                "mpp_gemm_q2k_staged_256x32",
            ],
            Self::Q3K => [
                "mpp_gemm_q3k_staged",
                "mpp_gemm_q3k_staged_128x32",
                "mpp_gemm_q3k_staged_64x32",
                "mpp_gemm_q3k_staged_32x32",
                "mpp_gemm_q3k_staged_256x32",
            ],
            Self::Q4K => [
                "mpp_gemm_q4k_staged",
                "mpp_gemm_q4k_staged_128x32",
                "mpp_gemm_q4k_staged_64x32",
                "mpp_gemm_q4k_staged_32x32",
                "mpp_gemm_q4k_staged_256x32",
            ],
            Self::Q5K => [
                "mpp_gemm_q5k_staged",
                "mpp_gemm_q5k_staged_128x32",
                "mpp_gemm_q5k_staged_64x32",
                "mpp_gemm_q5k_staged_32x32",
                "mpp_gemm_q5k_staged_256x32",
            ],
            Self::Q6K => [
                "mpp_gemm_q6k_staged",
                "mpp_gemm_q6k_staged_128x32",
                "mpp_gemm_q6k_staged_64x32",
                "mpp_gemm_q6k_staged_32x32",
                "mpp_gemm_q6k_staged_256x32",
            ],
            Self::Iq4Nl => [
                "mpp_gemm_iq4_nl_staged",
                "mpp_gemm_iq4_nl_staged_128x32",
                "mpp_gemm_iq4_nl_staged_64x32",
                "mpp_gemm_iq4_nl_staged_32x32",
                "mpp_gemm_iq4_nl_staged_256x32",
            ],
            Self::Iq4Xs => [
                "mpp_gemm_iq4_xs_staged",
                "mpp_gemm_iq4_xs_staged_128x32",
                "mpp_gemm_iq4_xs_staged_64x32",
                "mpp_gemm_iq4_xs_staged_32x32",
                "mpp_gemm_iq4_xs_staged_256x32",
            ],
            Self::Iq3S => [
                "mpp_gemm_iq3_s_staged",
                "mpp_gemm_iq3_s_staged_128x32",
                "mpp_gemm_iq3_s_staged_64x32",
                "mpp_gemm_iq3_s_staged_32x32",
                "mpp_gemm_iq3_s_staged_256x32",
            ],
        }
    }

    /// The staged GEMM kernel that reads this kind at prefill in `tile`.
    fn staged_kernel(self, tile: StagedTile) -> &'static str {
        self.staged_kernels()[tile as usize]
    }

    /// The kernel that multiplies one activation row, or a batch of up to
    /// [`MPP_MATVEC_MAX_M`], by a weight of a kind candle cannot serve, two
    /// instantiations of one source (see [`exact_math`]); the kinds candle
    /// serves have the GGUF gemv.
    fn matvec_kernel(self, batch: bool) -> Option<&'static str> {
        match (self, batch) {
            (Self::Iq4Nl, false) => Some("mpp_mv_iq4_nl"),
            (Self::Iq4Xs, false) => Some("mpp_mv_iq4_xs"),
            (Self::Iq3S, false) => Some("mpp_mv_iq3_s"),
            (Self::Iq4Nl, true) => Some("mpp_mv_iq4_nl_batch"),
            (Self::Iq4Xs, true) => Some("mpp_mv_iq4_xs_batch"),
            (Self::Iq3S, true) => Some("mpp_mv_iq3_s_batch"),
            _ => None,
        }
    }

    /// The crate's decode gemv for the kind, the single-row or the batch
    /// instantiation of the same source (see [`exact_math`]), with its launch
    /// geometry; `None` for the kinds the owned matvec serves.
    fn gguf_gemv(self, batch: bool) -> Option<GgufGemv> {
        let (single, batched, rows_per_tg, threads) = match self {
            Self::Q4_0 => ("gguf_q4_0_gemv_bf16", "gguf_q4_0_gemv_batch_bf16", 8, 64),
            Self::Q4_1 => ("gguf_q4_1_gemv_bf16", "gguf_q4_1_gemv_batch_bf16", 8, 64),
            Self::Q5_0 => ("gguf_q5_0_gemv_bf16", "gguf_q5_0_gemv_batch_bf16", 8, 64),
            Self::Q5_1 => ("gguf_q5_1_gemv_bf16", "gguf_q5_1_gemv_batch_bf16", 8, 64),
            Self::Q8_0 => ("gguf_q8_0_gemv_bf16", "gguf_q8_0_gemv_batch_bf16", 8, 64),
            Self::Q2K => ("gguf_q2k_gemv_bf16", "gguf_q2k_gemv_batch_bf16", 8, 64),
            Self::Q3K => ("gguf_q3k_gemv_bf16", "gguf_q3k_gemv_batch_bf16", 4, 64),
            Self::Q4K => ("gguf_q4k_gemv_bf16", "gguf_q4k_gemv_batch_bf16", 4, 32),
            Self::Q5K => ("gguf_q5k_gemv_bf16", "gguf_q5k_gemv_batch_bf16", 4, 64),
            Self::Q6K => ("gguf_q6k_gemv_bf16", "gguf_q6k_gemv_batch_bf16", 2, 64),
            Self::Iq4Nl | Self::Iq4Xs | Self::Iq3S => return None,
        };
        Some(GgufGemv {
            kernel: if batch { batched } else { single },
            rows_per_tg,
            threads,
        })
    }

    /// The kernel that gathers rows of a table of a kind candle cannot serve.
    fn gather_kernel(self) -> Option<&'static str> {
        match self {
            Self::Iq4Nl => Some("mpp_embed_iq4_nl"),
            Self::Iq4Xs => Some("mpp_embed_iq4_xs"),
            Self::Iq3S => Some("mpp_embed_iq3_s"),
            _ => None,
        }
    }
}

/// Activation rows the owned matvec takes at once; must match `MV_MAX_M` in
/// the kernel source. From the next row up the staged GEMM serves.
const MPP_MATVEC_MAX_M: usize = 8;

/// Output rows one threadgroup of the owned matvec computes, one per
/// simdgroup; must match `MV_ROWS` in the kernel source.
const MPP_MATVEC_ROWS: usize = 1;

/// Only a layout a kernel understands becomes a handle: every GGUF block
/// quantization on a two-dimensional weight whose rows are whole blocks.
///
/// The handle holds the `Arc` candle's buffer pool hands out, not a bare
/// `Buffer`. The pool treats any buffer whose `Arc` count has fallen to one
/// as free, whatever objc retains exist on it, so a handle that dropped the
/// `Arc` left its weight open to being overwritten by the next allocation of
/// a compatible size until the next drain. Weights candle also holds as a
/// `QTensor` are covered by that tensor's own `Arc`; weights only this crate
/// decodes are covered by nothing else.
#[derive(Clone, Debug)]
pub struct StagedWeight {
    buffer: std::sync::Arc<candle_metal_kernels::metal::Buffer>,
    kind: WeightKind,
    n: usize,
    k: usize,
}

impl StagedWeight {
    /// Wraps `buffer` when a staged kernel covers `dtype` and `dims`.
    pub fn new(
        buffer: std::sync::Arc<candle_metal_kernels::metal::Buffer>,
        dtype: GgmlDType,
        dims: &[usize],
    ) -> Option<Self> {
        Self::of_kind(buffer, WeightKind::from_candle(dtype)?, dims)
    }

    /// Wraps `buffer` as a weight of `kind` when `dims` is a two-dimensional
    /// weight whose rows are whole blocks.
    pub fn of_kind(
        buffer: std::sync::Arc<candle_metal_kernels::metal::Buffer>,
        kind: WeightKind,
        dims: &[usize],
    ) -> Option<Self> {
        match dims {
            &[n, k] if k.is_multiple_of(kind.block_elems()) => Some(Self { buffer, kind, n, k }),
            _ => None,
        }
    }

    /// The kind of block the weight is stored in.
    pub fn kind(&self) -> WeightKind {
        self.kind
    }

    /// Rows and columns of the weight.
    pub fn dims(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    /// The weight's block bytes, read back from the device.
    ///
    /// The buffer is shared storage written once on the host, so its contents
    /// are the bytes the loader gave it.
    pub fn bytes(&self) -> Vec<u8> {
        let len = self.n * self.k / self.kind.block_elems() * self.kind.block_bytes();
        let mut out = vec![0u8; len];
        unsafe {
            std::ptr::copy_nonoverlapping(self.buffer.contents(), out.as_mut_ptr(), len);
        }
        out
    }

    fn kernel(&self, tile: StagedTile) -> &'static str {
        self.kind.staged_kernel(tile)
    }
}

struct MppStagedMatmul {
    weight: StagedWeight,
}

impl CustomOp1 for MppStagedMatmul {
    fn name(&self) -> &'static str {
        "mpp-staged-matmul"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MppStagedMatmul: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("MppStagedMatmul: BF16 only");
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("MppStagedMatmul: x must be contiguous");
        }
        let x_dims = x_l.dims();
        if x_dims.len() != 2 {
            candle_core::bail!("MppStagedMatmul: x must be 2-D, got {x_dims:?}");
        }
        let (m, k) = (x_dims[0], x_dims[1]);
        let (n, wk) = (self.weight.n, self.weight.k);
        if k != wk {
            candle_core::bail!("MppStagedMatmul: x k {k} != weight k {wk}");
        }

        let device = x.device();
        let out_elems = m * n;
        let output = device.new_buffer(out_elems, DType::BF16, "mpp_staged_matmul")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(&*self.weight.buffer), 0);
        encoder.set_output_buffer(2, Some(&*output), 0);
        let mut row0 = 0;
        for (tile, tile_rows) in StagedTile::cut(m, n) {
            let end = (row0 + tile_rows * tile.rows()).min(m);
            let params = MppQuantGemmParams {
                m: end as i32,
                n: n as i32,
                k: k as i32,
                group_shift: 0,
                row0: row0 as i32,
            };
            let pipeline = get_or_compile_mpp_pipeline(device.device(), self.weight.kernel(tile))?;
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_bytes(3, &params);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: n.div_ceil(tile.cols()),
                    height: tile_rows,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            row0 = end;
        }

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::BF16),
            Shape::from_dims(&[m, n]),
        ))
    }
}

/// Multiplies `x` by a GGUF weight on the TensorOps path, one tile of the
/// weight at a time through threadgroup memory, never materialising it.
///
/// ## Errors
/// Fails off-Metal, on non-BF16 or non-contiguous `x`, or when `x` does not
/// have the weight's row length.
pub fn mpp_staged_matmul(x: &Tensor, weight: &StagedWeight) -> Result<Tensor> {
    x.apply_op1_no_bwd(&MppStagedMatmul {
        weight: weight.clone(),
    })
}

/// `x @ weight^T` through the crate's kernels where they are the better
/// path, else `None` so the caller falls back to candle's quantized matmul.
///
/// The kernel family follows the phase of the forward (see
/// [`crate::common::phase`]) so that a row gets the same bits whatever rows
/// share the forward: a decode step of up to [`GGUF_BATCH_MAX`] rows goes to
/// the crate's gemv kernels, the same reduction alone or in a batch, in
/// `out_dtype` (see [`GgufMatvec`]); a prefill goes to the staged GEMM
/// whatever its row count, so a prompt prefilled beside others or behind a
/// cached prefix gets the logits it gets alone, except the vocabulary
/// projection of up to eight rows, which takes the gemv for its F32 logits.
/// Outside the engine the row count alone decides: the gemv up to
/// [`GGUF_BATCH_MAX`] and the staged GEMM above it, which in its 32-row tile
/// beats candle's quantized matmul from nine rows on every block type
/// (measured 2026-10-30), except the F32 logits of more rows than the gemv
/// takes, which keep candle's matmul since the staged GEMM stores BF16.
pub fn maybe_staged_quant_matmul(
    x: &Tensor,
    weight: &StagedWeight,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    if x.dtype() != DType::BF16 {
        return Ok(None);
    }
    let candle_core::Device::Metal(md) = x.device() else {
        return Ok(None);
    };
    let dims = x.dims();
    if dims.len() != 2 || dims[1] != weight.k || !x.is_contiguous() {
        return Ok(None);
    }
    let prefill = crate::common::phase::current() == Some(crate::common::phase::Phase::Prefill);
    if dims[0] <= GGUF_BATCH_MAX
        && weight.kind.gguf_gemv(false).is_some()
        && (!prefill || out_dtype == DType::F32)
    {
        return x
            .apply_op1_no_bwd(&GgufMatvec {
                weight: weight.clone(),
                out_dtype,
            })
            .map(Some);
    }
    if !prefill && (dims[0] <= GGUF_BATCH_MAX || out_dtype == DType::F32) {
        return Ok(None);
    }
    if !mpp_gemm_available(md.device()) {
        return Ok(None);
    }
    match mpp_staged_matmul(x, weight) {
        Ok(y) => Ok(Some(y)),
        Err(_) if mpp_runtime_broken() => Ok(None),
        Err(e) => Err(e),
    }
}

/// `x [m, k] @ weight^T` for up to [`MPP_MATVEC_MAX_M`] rows of `x` by a
/// weight only this crate's kernels decode, one simdgroup per output row.
struct MppOwnedMatvec {
    weight: StagedWeight,
}

impl CustomOp1 for MppOwnedMatvec {
    fn name(&self) -> &'static str {
        "mpp-owned-matvec"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MppOwnedMatvec: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("MppOwnedMatvec: BF16 only");
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("MppOwnedMatvec: x must be contiguous");
        }
        let x_dims = x_l.dims();
        if x_dims.len() != 2 {
            candle_core::bail!("MppOwnedMatvec: x must be 2-D, got {x_dims:?}");
        }
        let (m, k) = (x_dims[0], x_dims[1]);
        let (n, wk) = (self.weight.n, self.weight.k);
        if k != wk {
            candle_core::bail!("MppOwnedMatvec: x k {k} != weight k {wk}");
        }
        if m == 0 || m > MPP_MATVEC_MAX_M {
            candle_core::bail!("MppOwnedMatvec: {m} rows, takes 1 to {MPP_MATVEC_MAX_M}");
        }
        let Some(kernel) = self.weight.kind.matvec_kernel(m > 1) else {
            candle_core::bail!("MppOwnedMatvec: {:?} is served by candle", self.weight.kind);
        };

        let device = x.device();
        let out_elems = m * n;
        let output = device.new_buffer(out_elems, DType::BF16, "mpp_owned_matvec")?;
        let params = MppQuantGemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            group_shift: 0,
            row0: 0,
        };

        let pipeline = get_or_compile_mpp_pipeline(device.device(), kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(&*self.weight.buffer), 0);
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(3, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(MPP_MATVEC_ROWS),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32 * MPP_MATVEC_ROWS,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::BF16),
            Shape::from_dims(&[m, n]),
        ))
    }
}

/// One of the crate's GGUF decode gemv kernels with its launch geometry: the
/// output rows one threadgroup covers and the threads it runs.
struct GgufGemv {
    kernel: &'static str,
    rows_per_tg: usize,
    threads: usize,
}

/// `x [m, k] @ weight^T` for up to [`GGUF_BATCH_MAX`] rows of `x` through the
/// crate's own GGUF gemv kernels, in the dtype the layer wants out.
///
/// candle serves one row with its matvec and more with its tiled GEMM, two
/// reductions in different orders, so a token decoded beside others came out
/// with other logits than the same token decoded alone. The batch kernels
/// here accumulate every row in the order of the single-row kernel, so a row
/// gives the same bits whatever it is batched with, and the vocabulary
/// projection takes its logits in F32 without a pass over BF16. candle's
/// Q2_K matvec is besides launched for twice the rows it has and guards
/// neither its loads nor its stores, which left a Q2_K model answering NaN
/// to every prompt.
struct GgufMatvec {
    weight: StagedWeight,
    out_dtype: DType,
}

impl CustomOp1 for GgufMatvec {
    fn name(&self) -> &'static str {
        "gguf-matvec"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("GgufMatvec: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("GgufMatvec: x must be BF16, got {:?}", x.dtype());
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("GgufMatvec: x must be contiguous");
        }
        let (n, k) = (self.weight.n, self.weight.k);
        let m = match x_l.dims() {
            [m, xk] if *xk == k && (1..=GGUF_BATCH_MAX).contains(m) => *m,
            dims => candle_core::bail!(
                "GgufMatvec: x shape {dims:?} is not [1..={GGUF_BATCH_MAX}, {k}]"
            ),
        };
        if !matches!(self.out_dtype, DType::BF16 | DType::F32) {
            candle_core::bail!(
                "GgufMatvec: out dtype must be BF16 or F32, got {:?}",
                self.out_dtype
            );
        }
        let Some(gemv) = self.weight.kind.gguf_gemv(m > 1) else {
            candle_core::bail!("GgufMatvec: {:?} has no gemv kernel", self.weight.kind);
        };

        let device = x.device();
        let out_elems = m * n;
        let output = device.new_buffer(out_elems, self.out_dtype, "gguf_matvec")?;
        let out_f32 = u32::from(self.out_dtype == DType::F32);
        let pipeline = get_or_compile_quant_pipeline(device.device(), gemv.kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(&*self.weight.buffer), 0);
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(
            3,
            &GgufBatchParams {
                in_features: k as u32,
                out_features: n as u32,
                m_batch: m as u32,
                out_f32,
            },
        );
        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(gemv.rows_per_tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: gemv.threads,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, self.out_dtype),
            Shape::from_dims(&[m, n]),
        ))
    }
}

/// `x [m, k] @ w^T` for a dense BF16 weight `w [n, k]` and up to
/// [`GGUF_BATCH_MAX`] rows of `x`, through the crate's own gemv, one source
/// instantiated for one row and for a batch, in the dtype the layer wants
/// out.
///
/// candle serves one row with its gemv and more with its tiled GEMM, two
/// reductions in different orders, so a token of a dense checkpoint decoded
/// beside others came out with other logits than the same token decoded
/// alone, which this closes for decode batches of up to eight.
struct Bf16Gemv {
    weight: Tensor,
    out_dtype: DType,
}

impl CustomOp1 for Bf16Gemv {
    fn name(&self) -> &'static str {
        "bf16-gemv"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Bf16Gemv: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::BF16 || self.weight.dtype() != DType::BF16 {
            candle_core::bail!("Bf16Gemv: x and weight must be BF16");
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("Bf16Gemv: x must be contiguous");
        }
        let (n, k) = self.weight.dims2()?;
        let m = match x_l.dims() {
            [m, xk] if *xk == k && (1..=GGUF_BATCH_MAX).contains(m) => *m,
            dims => {
                candle_core::bail!("Bf16Gemv: x shape {dims:?} is not [1..={GGUF_BATCH_MAX}, {k}]")
            }
        };
        if !k.is_multiple_of(8) {
            candle_core::bail!("Bf16Gemv: k {k} is not a multiple of eight");
        }
        let w_sl = self.weight.storage_and_layout();
        if !w_sl.1.is_contiguous() {
            candle_core::bail!("Bf16Gemv: weight must be contiguous");
        }
        let w_buf = match &*w_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("Bf16Gemv: weight must be Metal-resident"),
        };
        let device = x.device();
        let out_elems = m * n;
        let output = device.new_buffer(out_elems, self.out_dtype, "bf16_gemv")?;
        let kernel = if m == 1 {
            "bf16_gemv_bf16"
        } else {
            "bf16_gemv_batch_bf16"
        };
        let pipeline = get_or_compile_quant_pipeline(device.device(), kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(w_buf), w_sl.1.start_offset() * 2);
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(
            3,
            &GgufBatchParams {
                in_features: k as u32,
                out_features: n as u32,
                m_batch: m as u32,
                out_f32: u32::from(self.out_dtype == DType::F32),
            },
        );
        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(4),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), out_elems, self.out_dtype),
            Shape::from_dims(&[m, n]),
        ))
    }
}

/// `x @ weight_t` through [`Bf16Gemv`] in a decode step of up to
/// [`GGUF_BATCH_MAX`] rows, where `weight_t` is the transposed view of a
/// contiguous `[n, k]` BF16 weight, else `None` so the caller takes candle's
/// GEMM; the phase is the engine's (see [`crate::common::phase`]), so
/// outside it the row count alone decides as before.
///
/// ## Errors
/// Propagates kernel failures.
pub fn maybe_bf16_gemv(x: &Tensor, weight_t: &Tensor, out_dtype: DType) -> Result<Option<Tensor>> {
    if crate::common::phase::current() != Some(crate::common::phase::Phase::Prefill)
        && crate::common::phase::current().is_some()
    {
        return bf16_gemv(x, weight_t, out_dtype);
    }
    Ok(None)
}

/// `x @ weight_t` through [`Bf16Gemv`] for up to [`GGUF_BATCH_MAX`] rows in
/// any phase, else `None`: what the vocabulary projection of a float GGUF
/// takes, whose few rows per forward then get the same F32 logits in a
/// prefill and in a decode step.
///
/// ## Errors
/// Propagates kernel failures.
pub fn bf16_gemv(x: &Tensor, weight_t: &Tensor, out_dtype: DType) -> Result<Option<Tensor>> {
    let dims = x.dims();
    if dims.len() != 2
        || dims[0] > GGUF_BATCH_MAX
        || !x.is_contiguous()
        || x.dtype() != DType::BF16
        || weight_t.dtype() != DType::BF16
        || !x.device().is_metal()
    {
        return Ok(None);
    }
    let weight = weight_t.t()?;
    if !weight.is_contiguous() || weight.dim(1)? != dims[1] || !dims[1].is_multiple_of(8) {
        return Ok(None);
    }
    x.apply_op1_no_bwd(&Bf16Gemv { weight, out_dtype })
        .map(Some)
}

/// Rows `tokens` of a table only this crate's kernels decode, one simdgroup
/// per token, decoded straight to BF16.
struct MppOwnedGather {
    table: StagedWeight,
}

impl CustomOp1 for MppOwnedGather {
    fn name(&self) -> &'static str {
        "mpp-owned-gather"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MppOwnedGather: Metal-only")
    }

    fn metal_fwd(&self, t: &MetalStorage, t_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if t.dtype() != DType::U32 {
            candle_core::bail!("MppOwnedGather: tokens must be U32, got {:?}", t.dtype());
        }
        if !t_l.is_contiguous() || t_l.dims().len() != 1 {
            candle_core::bail!("MppOwnedGather: tokens must be a contiguous vector");
        }
        let m = t_l.dims()[0];
        let (n, k) = (self.table.n, self.table.k);
        let Some(kernel) = self.table.kind.gather_kernel() else {
            candle_core::bail!("MppOwnedGather: {:?} is served by candle", self.table.kind);
        };
        let device = t.device();
        let out_elems = m * k;
        let output = device.new_buffer(out_elems, DType::BF16, "mpp_owned_gather")?;
        let params = MppQuantGemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            group_shift: 0,
            row0: 0,
        };
        let pipeline = get_or_compile_mpp_pipeline(device.device(), kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(t.buffer()), t_l.start_offset() * 4);
        encoder.set_input_buffer(1, Some(&*self.table.buffer), 0);
        encoder.set_output_buffer(2, Some(&*output), 0);
        encoder.set_bytes(3, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(MPP_MATVEC_ROWS),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32 * MPP_MATVEC_ROWS,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::BF16),
            Shape::from_dims(&[m, k]),
        ))
    }
}

/// The rows `tokens` name in a table only this crate's kernels decode, as a
/// `[tokens, width]` BF16 tensor. A token past the table's last row reads
/// that last row.
///
/// ## Errors
/// Fails off-Metal or when `tokens` is not a contiguous U32 vector.
pub fn mpp_owned_gather(tokens: &Tensor, table: &StagedWeight) -> Result<Tensor> {
    tokens.apply_op1_no_bwd(&MppOwnedGather {
        table: table.clone(),
    })
}

/// `x @ weight^T` for a weight only this crate's kernels decode: the matvec
/// up to [`MPP_MATVEC_MAX_M`] rows, the staged GEMM above and in a prefill
/// whatever the row count (see [`crate::common::phase`]). Takes `x` in any
/// dtype and answers in BF16.
///
/// ## Errors
/// Fails off-Metal, when the TensorOps library is unavailable, or when `x` is
/// not two-dimensional with the weight's row length.
pub fn mpp_owned_matmul(x: &Tensor, weight: &StagedWeight) -> Result<Tensor> {
    let x = if x.dtype() == DType::BF16 {
        x.clone()
    } else {
        x.to_dtype(DType::BF16)?
    };
    let x = if x.is_contiguous() {
        x
    } else {
        x.contiguous()?
    };
    let prefill = crate::common::phase::current() == Some(crate::common::phase::Phase::Prefill);
    if x.dim(0)? <= MPP_MATVEC_MAX_M && !prefill {
        x.apply_op1_no_bwd(&MppOwnedMatvec {
            weight: weight.clone(),
        })
    } else {
        mpp_staged_matmul(&x, weight)
    }
}

impl CustomOp1 for MppQuantMatmul {
    fn name(&self) -> &'static str {
        "mpp-quant-matmul"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MppQuantMatmul: Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        use crate::common::awq::PackDim;

        if x.dtype() != DType::BF16 || self.scales.dtype() != DType::BF16 {
            candle_core::bail!("MppQuantMatmul: BF16 only");
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("MppQuantMatmul: x must be contiguous");
        }
        let x_dims = x_l.dims();
        if x_dims.len() != 2 {
            candle_core::bail!("MppQuantMatmul: x must be 2-D, got {x_dims:?}");
        }
        let (m, k) = (x_dims[0], x_dims[1]);
        let (qw_d0, qw_d1) = self.qweight.dims2()?;
        let (groups, n) = self.scales.dims2()?;

        let (in_features, group_size, kernel) = match self.pack_dim {
            PackDim::Out => {
                let shape = AwqShape::new_bits(qw_d0, qw_d1, groups, n, self.bits)?;
                if self.qzeros.dims() != [groups, shape.packed_out] {
                    candle_core::bail!(
                        "MppQuantMatmul: qzeros shape {:?} != [{groups}, {}]",
                        self.qzeros.dims(),
                        shape.packed_out
                    );
                }
                let kernel = if self.bits == 8 {
                    "mpp_gemm_w8_staged"
                } else {
                    "mpp_gemm_w4_staged"
                };
                (shape.in_features, shape.group_size, kernel)
            }
            PackDim::In => {
                let shape = GptqShape::new_bits(qw_d0, n, groups, self.bits)?;
                if qw_d1 != n {
                    candle_core::bail!("MppQuantMatmul: gptq qweight dim1 {qw_d1} != n {n}");
                }
                let kernel = if self.bits == 8 {
                    "mpp_gemm_gptq8_staged"
                } else {
                    "mpp_gemm_gptq4_staged"
                };
                (shape.in_features, shape.group_size, kernel)
            }
        };
        if in_features != k {
            candle_core::bail!("MppQuantMatmul: x k {k} != weight in_features {in_features}");
        }
        if !group_size.is_power_of_two() {
            candle_core::bail!("MppQuantMatmul: group_size {group_size} must be a power of two");
        }

        let device = x.device();
        let out_elems = m * n;
        let output = device.new_buffer(out_elems, DType::BF16, "mpp_quant_matmul")?;
        let params = MppQuantGemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            group_shift: group_size.trailing_zeros() as i32,
            row0: 0,
        };

        let qw_sl = self.qweight.storage_and_layout();
        let qz_sl = self.qzeros.storage_and_layout();
        let sc_sl = self.scales.storage_and_layout();
        let qw_buf = match &*qw_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("MppQuantMatmul: qweight must be Metal-resident"),
        };
        let qz_buf = match &*qz_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("MppQuantMatmul: qzeros must be Metal-resident"),
        };
        let sc_buf = match &*sc_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("MppQuantMatmul: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_mpp_pipeline(device.device(), kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(qw_buf), qw_sl.1.start_offset() * 4);
        encoder.set_input_buffer(2, Some(qz_buf), qz_sl.1.start_offset() * 4);
        encoder.set_input_buffer(3, Some(sc_buf), sc_sl.1.start_offset() * 2);
        encoder.set_output_buffer(4, Some(&*output), 0);
        encoder.set_bytes(5, &params);

        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(MPP_GEMM_TILE),
                height: m.div_ceil(MPP_GEMM_TILE),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::BF16),
            Shape::from_dims(&[m, n]),
        ))
    }
}

/// Unconditional staged quant TensorOps GEMM; prefer
/// [`maybe_mpp_quant_matmul`], which checks eligibility first.
///
/// ## Errors
/// Fails off-Metal, on non-BF16 `x`/`scales`, or on packing or shape
/// mismatches.
pub fn mpp_quant_matmul(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: u32,
    pack_dim: crate::common::awq::PackDim,
) -> Result<Tensor> {
    x.apply_op1_no_bwd(&MppQuantMatmul {
        qweight: qweight.clone(),
        qzeros: qzeros.clone(),
        scales: scales.clone(),
        bits,
        pack_dim,
    })
}

/// Routes a quantized matmul onto the staged TensorOps GEMM when
/// profitable, else `Ok(None)`; the decline rules mirror
/// [`maybe_mpp_matmul`], a prefill taking the GEMM whatever its row count.
///
/// ## Errors
/// Propagates kernel failures other than a broken TensorOps runtime.
pub fn maybe_mpp_quant_matmul(
    x: &Tensor,
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: u32,
    pack_dim: crate::common::awq::PackDim,
) -> Result<Option<Tensor>> {
    if x.dtype() != DType::BF16 || scales.dtype() != DType::BF16 {
        return Ok(None);
    }
    let candle_core::Device::Metal(md) = x.device() else {
        return Ok(None);
    };
    let dims = x.dims();
    let prefill = crate::common::phase::current() == Some(crate::common::phase::Phase::Prefill);
    if dims.len() != 2 || (dims[0] < MPP_GEMM_MIN_M && !prefill) || !x.is_contiguous() {
        return Ok(None);
    }
    if !mpp_gemm_available(md.device()) {
        return Ok(None);
    }
    match mpp_quant_matmul(x, qweight, qzeros, scales, bits, pack_dim) {
        Ok(y) => Ok(Some(y)),
        Err(_) if mpp_runtime_broken() => Ok(None),
        Err(e) => Err(e),
    }
}

/// Elements between two KV heads, when the tensor's rows are packed and one
/// head width apart.
///
/// A cache hands its window over as a view into a longer buffer, where the
/// heads sit further apart than the tokens this call reads. The kernels take
/// that distance as a parameter and read the view in place; a layout whose rows
/// are not packed has no such distance, and the caller copies instead.
fn kv_head_stride(layout: &Layout) -> Option<usize> {
    let (dims, stride) = (layout.dims(), layout.stride());
    if dims.len() != 4 || stride[3] != 1 || stride[2] != dims[3] {
        return None;
    }
    Some(stride[1])
}

/// Kernel argument block for the TensorOps Flash Attention kernels; must
/// match `MppFaParams` in `mpp_gemm.metal`.
#[repr(C)]
struct MppFaParams {
    t_q: i32,
    t_kv: i32,
    h: i32,
    h_kv: i32,
    scale: f32,
    prefix_len: i32,
    window: i32,
    kv_head_stride: i32,
}

/// TensorOps Flash Attention prefill: BF16 only, head dim 64/128/256, no
/// softcap; each 32-thread threadgroup owns a 32-query block of one head.
struct MppFlashAttn {
    scale: f32,
    prefix_len: usize,
    window: usize,
}

impl CustomOp3 for MppFlashAttn {
    fn name(&self) -> &'static str {
        "mpp-flash-attn-prefill"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("MppFlashAttn: Metal-only")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        k: &MetalStorage,
        k_l: &Layout,
        v: &MetalStorage,
        v_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if !q_l.is_contiguous() {
            candle_core::bail!("MppFlashAttn: q must be contiguous");
        }
        let kv_head_stride = match (kv_head_stride(k_l), kv_head_stride(v_l)) {
            (Some(ks), Some(vs)) if ks == vs => ks,
            _ => candle_core::bail!("MppFlashAttn: k and v must be rows a head width apart"),
        };
        if q.dtype() != DType::BF16 || k.dtype() != DType::BF16 || v.dtype() != DType::BF16 {
            candle_core::bail!("MppFlashAttn: BF16 only");
        }
        let q_dims = q_l.dims();
        let k_dims = k_l.dims();
        let v_dims = v_l.dims();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            candle_core::bail!("MppFlashAttn: q, k, v must be 4-D [B, H, T, D]");
        }
        let (b, h, t_q, d) = (q_dims[0], q_dims[1], q_dims[2], q_dims[3]);
        let (h_kv, t_kv) = (k_dims[1], k_dims[2]);
        if k_dims[0] != b
            || v_dims[0] != b
            || v_dims[1] != h_kv
            || v_dims[2] != t_kv
            || k_dims[3] != d
            || v_dims[3] != d
        {
            candle_core::bail!("MppFlashAttn: k/v shape mismatch");
        }
        if h % h_kv != 0 {
            candle_core::bail!("MppFlashAttn: n_heads must be divisible by n_kv_heads");
        }
        if self.prefix_len + t_q != t_kv {
            candle_core::bail!(
                "MppFlashAttn: prefix_len ({}) + T_q ({t_q}) != T_kv ({t_kv})",
                self.prefix_len
            );
        }
        let kernel = match d {
            64 => "mpp_fa_bf16_d64",
            128 => "mpp_fa_bf16_d128",
            256 => "mpp_fa_bf16_d256",
            512 => "mpp_fa_bf16_d512",
            other => candle_core::bail!("MppFlashAttn: unsupported head_dim {other}"),
        };
        // The wide head runs 16 queries per block so its two output halves fit
        // the registers a simdgroup has; must match the `BR` of the kernels.
        // Measured on the global layers' shape at 32 queries the two
        // accumulators spill and the block takes twenty times longer.
        let queries_per_block = if d == 512 { 16 } else { 32 };

        let device = q.device();
        let elem_count = b * h * t_q * d;
        let output = device.new_buffer(elem_count, DType::BF16, "mpp_fa_out")?;
        let params = MppFaParams {
            t_q: t_q as i32,
            t_kv: t_kv as i32,
            h: h as i32,
            h_kv: h_kv as i32,
            scale: self.scale,
            prefix_len: self.prefix_len as i32,
            window: self.window as i32,
            kv_head_stride: kv_head_stride as i32,
        };

        let pipeline = get_or_compile_mpp_pipeline(device.device(), kernel)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(q.buffer()), q_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(k.buffer()), k_l.start_offset() * 2);
        encoder.set_input_buffer(2, Some(v.buffer()), v_l.start_offset() * 2);
        encoder.set_output_buffer(3, Some(&*output), 0);
        encoder.set_bytes(4, &params);

        encoder.dispatch_thread_groups(
            MTLSize {
                width: t_q.div_ceil(queries_per_block),
                height: b * h,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        Ok((
            MetalStorage::new(output, device.clone(), elem_count, DType::BF16),
            Shape::from_dims(&[b, h, t_q, d]),
        ))
    }
}

#[cfg(test)]
mod fused_kernel_parity_tests {
    use super::*;
    use crate::common::awq::{AWQ_PACK_ORDER, AwqRawTensors, dequantize_awq};
    use candle_core::{D, Device};
    use std::time::Instant;

    fn metal_device_or_skip() -> Option<Device> {
        Device::new_metal(0).ok()
    }

    fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Reference software decode of one E4M3fn byte, straight from the spec:
    /// 1 sign, 4 exponent (bias 7), 3 mantissa; 0xS.1111.111 is NaN, no inf.
    fn e4m3_decode(v: u8) -> f32 {
        let s = v >> 7;
        let e = (v >> 3) & 0xF;
        let m = v & 0x7;
        let val = if e == 0 {
            (m as f32) * 0.125 * 2f32.powi(-6)
        } else if e == 15 && m == 7 {
            f32::NAN
        } else {
            (1.0 + (m as f32) * 0.125) * 2f32.powi(e as i32 - 7)
        };
        if s != 0 { -val } else { val }
    }

    /// Contract: candle's CPU F8E4M3->F32 cast matches the spec decode for
    /// every byte encoding. The FP8 load path dequantizes every weight
    /// through this cast; a regression here poisons the whole model.
    #[test]
    fn f8e4m3_cpu_cast_matches_spec() {
        // Values that round-trip exactly through E4M3 (spec-decoded bytes).
        let bytes: Vec<u8> = (0..=255u8).filter(|&b| !e4m3_decode(b).is_nan()).collect();
        let expected: Vec<f32> = bytes.iter().map(|&b| e4m3_decode(b)).collect();

        let t = Tensor::from_vec(expected.clone(), (expected.len(),), &Device::Cpu).unwrap();
        let f8 = t.to_dtype(DType::F8E4M3).unwrap();
        let back: Vec<f32> = f8
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let mut bad = Vec::new();
        for (i, (&e, &g)) in expected.iter().zip(back.iter()).enumerate() {
            if e.to_bits() != g.to_bits() {
                bad.push((bytes[i], e, g));
            }
        }
        assert!(
            bad.is_empty(),
            "CPU F8E4M3 round-trip diverges from spec for {} encodings, e.g. {:?}",
            bad.len(),
            &bad[..bad.len().min(6)]
        );
    }

    /// Contract: [`cast_f8e4m3_to_f32`] on Metal is bitwise identical to
    /// candle's CPU cast over every representable byte. The FP8 runtime
    /// dequant (`Fp8Linear::forward`) relies on it every forward; candle
    /// 0.11's own Metal `to_dtype` for this dtype is unimplemented.
    #[test]
    fn f8e4m3_metal_cast_matches_cpu() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        // 256 values spanning both signs, subnormals and zero after the F8
        // round-trip on CPU (the reference encoder).
        let vals: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.037).collect();
        let cpu = Tensor::from_vec(vals, (16, 16), &Device::Cpu).unwrap();
        let f8_cpu = cpu.to_dtype(DType::F8E4M3).unwrap();
        let ref_f32: Vec<f32> = f8_cpu
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let f8_metal = f8_cpu.to_device(&dev).unwrap();
        let got: Vec<f32> = cast_f8e4m3_to_f32(&f8_metal)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        assert!(
            got.iter().all(|v| v.is_finite()),
            "Metal F8E4M3->F32 cast produced non-finite values: {:?}",
            &got[..8]
        );
        let diff = max_abs_diff_f32(&got, &ref_f32);
        assert!(
            diff == 0.0,
            "Metal F8E4M3->F32 cast diverges from CPU: max diff {diff} \
             (metal {:?} vs cpu {:?})",
            &got[..4],
            &ref_f32[..4]
        );
    }

    #[test]
    fn sdpa_rejects_cpu_tensors_at_call_site() {
        let dev = Device::Cpu;
        let q = Tensor::zeros((1, 4, 4, 64), DType::F32, &dev).unwrap();
        let k = Tensor::zeros((1, 4, 4, 64), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 4, 4, 64), DType::F32, &dev).unwrap();

        let err = sdpa(&q, &k, &v, None, false, 1.0, 1.0).expect_err("must reject CPU tensors");
        let msg = format!("{err}");
        assert!(
            msg.contains("Metal"),
            "expected device-mismatch error, got: {msg}"
        );
    }

    #[test]
    fn gated_silu_matches_scalar_path_f32() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        // [batch=1, seq=4, 2*N=16] to output [1, 4, 8]
        let n = 8usize;
        let data: Vec<f32> = (0..4 * 2 * n).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let x = Tensor::from_vec(data, (1, 4, 2 * n), &dev).unwrap();

        let fused = gated_silu_fused(&x, n).unwrap();

        let gate = x.narrow(D::Minus1, 0, n).unwrap();
        let up = x.narrow(D::Minus1, n, n).unwrap();
        let scalar = (gate.silu().unwrap() * up).unwrap();

        let f = fused.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let s = scalar.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 1e-5, "max_abs_diff = {diff}");
    }

    #[test]
    fn gated_silu_matches_scalar_path_bf16() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let n = 4usize;
        let data: Vec<f32> = (0..2 * 2 * n).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let x = Tensor::from_vec(data, (1, 2, 2 * n), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        let fused = gated_silu_fused(&x, n).unwrap();

        let gate = x.narrow(D::Minus1, 0, n).unwrap();
        let up = x.narrow(D::Minus1, n, n).unwrap();
        let scalar = (gate.silu().unwrap() * up).unwrap();

        let f = fused
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let s = scalar
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        // BF16 precision: ~7 bits of mantissa give ~1e-2 absolute for activations near unity.
        assert!(diff < 0.05, "max_abs_diff (bf16) = {diff}");
    }

    #[test]
    fn silu_mul_matches_scalar_path_f32() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let n = 16usize;
        let gate_data: Vec<f32> = (0..n).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let up_data: Vec<f32> = (0..n).map(|i| (i as f32 - 4.0) * 0.2).collect();
        let gate = Tensor::from_vec(gate_data, (1, n), &dev).unwrap();
        let up = Tensor::from_vec(up_data, (1, n), &dev).unwrap();

        let fused = silu_mul_fused(&gate, &up).unwrap();
        let scalar = (gate.silu().unwrap() * &up).unwrap();

        let f = fused.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let s = scalar.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 1e-5, "max_abs_diff = {diff}");
    }

    #[test]
    fn gated_silu_rejects_wrong_last_dim() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let x = Tensor::zeros((1, 2, 7), DType::F32, &dev).unwrap();
        // intermediate_size=4 means it expects last dim = 8, but we have 7.
        let res = gated_silu_fused(&x, 4);
        assert!(res.is_err());
    }

    #[test]
    fn gated_gelu_tanh_matches_scalar_path_f32() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let n = 8usize;
        let data: Vec<f32> = (0..4 * 2 * n).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let x = Tensor::from_vec(data, (1, 4, 2 * n), &dev).unwrap();

        let fused = gated_gelu_tanh_fused(&x, n).unwrap();

        let gate = x.narrow(D::Minus1, 0, n).unwrap();
        let up = x.narrow(D::Minus1, n, n).unwrap();
        let scalar = (gate.gelu().unwrap() * up).unwrap();

        let f = fused.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let s = scalar.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 1e-5, "max_abs_diff = {diff}");
    }

    #[test]
    fn gated_gelu_tanh_matches_scalar_path_bf16() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let n = 4usize;
        let data: Vec<f32> = (0..2 * 2 * n).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let x = Tensor::from_vec(data, (1, 2, 2 * n), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        let fused = gated_gelu_tanh_fused(&x, n).unwrap();

        let gate = x.narrow(D::Minus1, 0, n).unwrap();
        let up = x.narrow(D::Minus1, n, n).unwrap();
        let scalar = (gate.gelu().unwrap() * up).unwrap();

        let f = fused
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let s = scalar
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 0.05, "max_abs_diff (bf16) = {diff}");
    }

    #[test]
    fn gelu_tanh_mul_matches_scalar_path_f32() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let n = 16usize;
        let gate_data: Vec<f32> = (0..n).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let up_data: Vec<f32> = (0..n).map(|i| (i as f32 - 4.0) * 0.2).collect();
        let gate = Tensor::from_vec(gate_data, (1, n), &dev).unwrap();
        let up = Tensor::from_vec(up_data, (1, n), &dev).unwrap();

        let fused = gelu_tanh_mul_fused(&gate, &up).unwrap();
        let scalar = (gate.gelu().unwrap() * &up).unwrap();

        let f = fused.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let s = scalar.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 1e-5, "max_abs_diff = {diff}");
    }

    #[test]
    fn silu_mul_rejects_dtype_mismatch() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let gate = Tensor::zeros((1, 4), DType::F32, &dev).unwrap();
        let up = Tensor::zeros((1, 4), DType::F32, &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let res = silu_mul_fused(&gate, &up);
        assert!(res.is_err());
    }

    /// Contract: [`materialize`] returns the bytes candle's own copy returns,
    /// on the head/sequence swaps attention makes, on a swap that starts
    /// inside its buffer, and on the views it leaves to candle.
    #[test]
    fn materialize_copies_what_candle_copies() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let bytes = |t: &Tensor| -> Vec<f32> {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let n = 37 * 6 * 20;
            let data: Vec<f32> = (0..n).map(|i| (i % 251) as f32 - 125.0).collect();
            let x = Tensor::from_vec(data, (1, 37, 6, 20), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let views = [
                x.transpose(1, 2).unwrap(),
                x.squeeze(0).unwrap().transpose(0, 1).unwrap(),
                x.narrow(1, 5, 30).unwrap().transpose(1, 2).unwrap(),
                x.narrow(2, 1, 4).unwrap().transpose(1, 2).unwrap(),
                x.transpose(2, 3).unwrap(),
                x.clone(),
            ];
            for (i, v) in views.iter().enumerate() {
                let ours = materialize(v).unwrap();
                assert!(ours.is_contiguous(), "{dtype:?} view {i}");
                assert_eq!(ours.dims(), v.dims(), "{dtype:?} view {i}");
                assert_eq!(
                    bytes(&ours),
                    bytes(&v.contiguous().unwrap()),
                    "{dtype:?} view {i}"
                );
            }
            assert!(swapped_axes(views[0].layout()).is_some());
            assert!(swapped_axes(views[2].layout()).is_some());
            assert!(swapped_axes(views[3].layout()).is_none());
            assert!(swapped_axes(views[4].layout()).is_none());
        }
    }

    #[test]
    fn softcap_matches_scalar_path_f32() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        // Cover small, near-zero, and large-magnitude inputs.
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 5.0).collect();
        let x = Tensor::from_vec(data, (4, 16), &dev).unwrap();
        let cap = 30.0f32;

        let fused = softcap_fused(&x, cap).unwrap();
        let scalar = (x.affine(1.0 / cap as f64, 0.0).unwrap().tanh().unwrap())
            .affine(cap as f64, 0.0)
            .unwrap();

        let f = fused.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let s = scalar.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 1e-5, "max_abs_diff = {diff}");
    }

    #[test]
    fn softcap_matches_scalar_path_bf16() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 2.0).collect();
        let x = Tensor::from_vec(data, (2, 16), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let cap = 50.0f32;

        let fused = softcap_fused(&x, cap).unwrap();
        let scalar = (x.affine(1.0 / cap as f64, 0.0).unwrap().tanh().unwrap())
            .affine(cap as f64, 0.0)
            .unwrap();

        let f = fused
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let s = scalar
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let diff = max_abs_diff_f32(&f, &s);
        assert!(diff < 0.5, "max_abs_diff (bf16) = {diff}");
    }

    /// Naive full-materialization attention reference: expands GQA KV heads,
    /// applies the prefix-shifted causal mask, and softmaxes the full score
    /// matrix. `q` is `[B, H, T_q, D]`; `k`/`v` are `[B, H_kv, T_kv, D]`.
    ///
    /// The arithmetic runs in F32 whatever the inputs are, and the result is
    /// handed back in their dtype. A reference that multiplied BF16 inputs in
    /// BF16 rounded its scores to a step of four once they passed 512, which a
    /// peaked softmax turns into a tie between two keys and a blend of two
    /// value rows; the kernel, accumulating in F32, picked the right one and
    /// was reported wrong by a third of the peak. The tolerance that hid this
    /// was 0.35; against an exact reference the kernel sits under 0.007.
    fn naive_attention_reference(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        call: FlashAttnCall<'_>,
    ) -> Result<Tensor> {
        let FlashAttnCall {
            scale,
            softcap,
            prefix_len,
            window,
            sinks,
        } = call;
        let out_dtype = q.dtype();
        let (q, k, v) = (
            &q.to_dtype(DType::F32)?,
            &k.to_dtype(DType::F32)?,
            &v.to_dtype(DType::F32)?,
        );
        let (b, h, t_q, _d) = q.dims4()?;
        let (_, h_kv, t_kv, _) = k.dims4()?;
        let n_rep = h / h_kv;

        let k_exp = if n_rep == 1 {
            k.clone()
        } else {
            k.unsqueeze(2)?
                .expand((b, h_kv, n_rep, t_kv, k.dim(3)?))?
                .reshape((b, h, t_kv, k.dim(3)?))?
        };
        let v_exp = if n_rep == 1 {
            v.clone()
        } else {
            v.unsqueeze(2)?
                .expand((b, h_kv, n_rep, t_kv, v.dim(3)?))?
                .reshape((b, h, t_kv, v.dim(3)?))?
        };

        let mut scores = q
            .matmul(&k_exp.transpose(D::Minus1, D::Minus2)?)?
            .affine(scale as f64, 0.0)?;
        if let Some(cap) = softcap {
            scores = (scores / (cap as f64))?.tanh()?.affine(cap as f64, 0.0)?;
        }

        let device = q.device();
        let mut mask_data = vec![0.0f32; t_q * t_kv];
        for i in 0..t_q {
            for j in 0..t_kv {
                let q_pos = prefix_len + i;
                if j > q_pos || (window != 0 && q_pos >= j + window) {
                    mask_data[i * t_kv + j] = f32::NEG_INFINITY;
                }
            }
        }
        let mask =
            Tensor::from_vec(mask_data, (1, 1, t_q, t_kv), device)?.to_dtype(scores.dtype())?;
        let masked = scores.broadcast_add(&mask)?;

        let attn = match sinks {
            Some(sinks) => {
                let sink_col = sinks
                    .to_dtype(DType::F32)?
                    .reshape((1, h, 1, 1))?
                    .broadcast_as((b, h, t_q, 1))?
                    .contiguous()?;
                let with_sink = Tensor::cat(&[&masked, &sink_col], D::Minus1)?;
                crate::common::linear::softmax_last_dim(&with_sink)?
                    .narrow(D::Minus1, 0, t_kv)?
                    .contiguous()?
            }
            None => crate::common::linear::softmax_last_dim(&masked)?,
        };
        attn.matmul(&v_exp)?.to_dtype(out_dtype)
    }

    /// Shape of a Flash Attention parity test case.
    struct FaCase {
        b: usize,
        h: usize,
        h_kv: usize,
        t_q: usize,
        t_kv: usize,
        d: usize,
        /// Sliding window in tokens, 0 for none.
        window: usize,
    }

    fn run_fa_parity(
        dev: &Device,
        dtype: DType,
        case: FaCase,
        softcap: Option<f32>,
        sinks: Option<&Tensor>,
        tol: f32,
        label: &str,
    ) {
        let FaCase {
            b,
            h,
            h_kv,
            t_q,
            t_kv,
            d,
            window: _,
        } = case;
        let prefix = t_kv - t_q;
        let scale = 1.0 / (d as f32).sqrt();
        let window = case.window;

        // Deterministic small values to keep softmax well-conditioned and BF16
        // accumulation stable across the two paths.
        let n_q = b * h * t_q * d;
        let n_kv = b * h_kv * t_kv * d;
        let q_data: Vec<f32> = (0..n_q).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect();
        let k_data: Vec<f32> = (0..n_kv).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
        let v_data: Vec<f32> = (0..n_kv).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let q = Tensor::from_vec(q_data, (b, h, t_q, d), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let k = Tensor::from_vec(k_data, (b, h_kv, t_kv, d), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let v = Tensor::from_vec(v_data, (b, h_kv, t_kv, d), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let out_fa = flash_attention_metal_prefill(
            &q,
            &k,
            &v,
            FlashAttnCall {
                scale,
                softcap,
                prefix_len: prefix,
                window,
                sinks,
            },
        )
        .expect("FA kernel must not error");

        let out_ref = naive_attention_reference(
            &q,
            &k,
            &v,
            FlashAttnCall {
                scale,
                softcap,
                prefix_len: prefix,
                window,
                sinks,
            },
        )
        .expect("naive reference must not error");

        let f = out_fa
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = out_ref
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(f.len(), r.len(), "{label}: size mismatch");
        let diff = max_abs_diff_f32(&f, &r);
        let all_finite_fa = f.iter().all(|x| x.is_finite());
        let all_finite_ref = r.iter().all(|x| x.is_finite());
        assert!(all_finite_fa, "{label}: FA output not finite");
        assert!(all_finite_ref, "{label}: ref output not finite");
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    /// Contract: the prefill attention kernel agrees with the naive reference on
    /// shapes and magnitudes it was not written against.
    ///
    /// The two halves protect different things, and saying which matters more
    /// than the numbers. In F32 the kernel is exact to rounding, measured at
    /// 6e-5 across these shapes, so the bound is tight enough that a mistaken
    /// tile bound or a mishandled remainder fails it. In BF16 it is not, and no
    /// tight bound would be honest: a softmax over the deliberate outliers here
    /// legitimately moves by ten percent between two BF16 paths that round
    /// differently, which was measured at 0.11 relative. That half therefore
    /// protects against structural breakage, output that is not finite or not
    /// recognisably the same attention, not against precision.
    ///
    /// The shapes are generated because the parity cases written by hand were
    /// all tiny and deliberately well conditioned, with a comment in this file
    /// saying so, and that is exactly why they could not answer whether
    /// attention was at fault when long prompts started returning nonsense.
    #[test]
    fn fuzz_flash_attention_matches_the_reference() {
        const F32_ABS: f32 = 1e-3;
        const BF16_REL: f32 = 0.02;

        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for seed in 0u64..64 {
            let mut rng = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(0x243f_6a88_85a3_08d3);
            let mut next = |lo: usize, hi: usize| -> usize {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                lo + ((rng >> 33) as usize) % (hi - lo + 1)
            };
            let dtype = if seed % 2 == 0 {
                DType::F32
            } else {
                DType::BF16
            };
            let d = [64usize, 80, 96, 128, 256, 512][next(0, 5)];
            let h_kv = [1usize, 2, 4][next(0, 2)];
            let h = h_kv * [1usize, 2, 4][next(0, 2)];
            let t_q = if seed % 5 == 0 { 1 } else { next(1, 384) };
            let prefix = next(0, 256);
            let scale = 1.0 / (d as f32).sqrt();
            let mag = [0.05f32, 0.5, 3.0][next(0, 2)];
            let window = match next(0, 3) {
                0 | 1 => 0,
                2 => next(1, 31),
                _ => next(32, 300),
            };
            if !flash_attention_metal_available(d, dtype, window) {
                continue;
            }

            let mk = |n: usize, salt: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let x = (((i + salt) % 17) as f32 - 8.0) * mag;
                        // Deliberate outliers: a channel far from the rest is
                        // what a real model produces and what a well-conditioned
                        // fixture never has.
                        if (i + salt).is_multiple_of(977) {
                            x * 15.0
                        } else {
                            x
                        }
                    })
                    .collect()
            };
            let t_kv = t_q + prefix;
            let q = Tensor::from_vec(mk(h * t_q * d, 1), (1, h, t_q, d), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let k = Tensor::from_vec(mk(h_kv * t_kv * d, 7), (1, h_kv, t_kv, d), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let v = Tensor::from_vec(mk(h_kv * t_kv * d, 13), (1, h_kv, t_kv, d), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();

            let case = format!(
                "seed {seed}: {dtype:?} h={h} h_kv={h_kv} t_q={t_q} prefix={prefix} d={d} mag={mag} window={window}"
            );
            let fa = flash_attention_metal_prefill(
                &q,
                &k,
                &v,
                FlashAttnCall {
                    scale,
                    softcap: None,
                    prefix_len: prefix,
                    window,
                    sinks: None,
                },
            )
            .unwrap_or_else(|e| panic!("{case}: kernel failed: {e}"));
            let rf = naive_attention_reference(
                &q,
                &k,
                &v,
                FlashAttnCall {
                    scale,
                    softcap: None,
                    prefix_len: prefix,
                    window,
                    sinks: None,
                },
            )
            .unwrap_or_else(|e| panic!("{case}: reference failed: {e}"));

            let f: Vec<f32> = fa
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let r: Vec<f32> = rf
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            assert_eq!(f.len(), r.len(), "{case}: shape mismatch");
            assert!(f.iter().all(|x| x.is_finite()), "{case}: kernel not finite");

            let diff = max_abs_diff_f32(&f, &r);
            match dtype {
                DType::F32 => assert!(diff < F32_ABS, "{case}: max_abs_diff {diff}"),
                _ => {
                    let peak = r.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-6);
                    assert!(
                        diff / peak < BF16_REL,
                        "{case}: relative {} over a peak of {peak}",
                        diff / peak
                    );
                }
            }
        }
    }

    /// Contract: the fused SDPA answers what plain attention answers, at every
    /// head width the gate offers and on both sides of the two-pass threshold.
    ///
    /// The width that matters here is 512. One list of head widths used to serve
    /// both kernels, and it refused 512 even though the vector kernels carry it,
    /// so Gemma 4's global layers took the tiled kernel at every decoded token
    /// and paid four milliseconds a layer for it. The list also promised 72 and
    /// 80, which only the tiled path has.
    #[test]
    fn sdpa_matches_plain_attention_at_every_offered_width() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for dtype in [DType::F32, DType::BF16] {
            let mut worst = 0f32;
            for d in [32usize, 64, 96, 128, 256, 512] {
                if !sdpa_available(&Tensor::zeros((1, 2, 1, d), dtype, &dev).unwrap(), d) {
                    continue;
                }
                for (h, h_kv) in [(16usize, 1usize), (8, 8), (4, 2)] {
                    for kv in [64usize, 1024, 1700] {
                        let mk = |n: usize, salt: usize| -> Vec<f32> {
                            (0..n)
                                .map(|i| (((i * 31 + salt) % 61) as f32 - 30.0) * 0.05)
                                .collect()
                        };
                        let t = |v: Vec<f32>, shape: (usize, usize, usize, usize)| {
                            Tensor::from_vec(v, shape, &dev)
                                .unwrap()
                                .to_dtype(dtype)
                                .unwrap()
                        };
                        let q = t(mk(h * d, 1), (1, h, 1, d));
                        let k = t(mk(h_kv * kv * d, 7), (1, h_kv, kv, d));
                        let v = t(mk(h_kv * kv * d, 13), (1, h_kv, kv, d));
                        let scale = 1.0 / (d as f32).sqrt();
                        let flat = |x: &Tensor| -> Vec<f32> {
                            x.to_dtype(DType::F32)
                                .unwrap()
                                .flatten_all()
                                .unwrap()
                                .to_vec1::<f32>()
                                .unwrap()
                        };
                        let got = flat(&sdpa(&q, &k, &v, None, false, scale, 1.0).unwrap());
                        let want = flat(
                            &naive_attention_reference(
                                &q,
                                &k,
                                &v,
                                FlashAttnCall {
                                    scale,
                                    softcap: None,
                                    prefix_len: kv - 1,
                                    window: 0,
                                    sinks: None,
                                },
                            )
                            .unwrap(),
                        );
                        assert!(
                            got.iter().all(|x| x.is_finite()),
                            "{dtype:?} d={d} h={h} h_kv={h_kv} kv={kv}: not finite"
                        );
                        let peak = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-6);
                        let rel = max_abs_diff_f32(&got, &want) / peak;
                        assert!(
                            rel < 0.05,
                            "{dtype:?} d={d} h={h} h_kv={h_kv} kv={kv}: relative error {rel}"
                        );
                        worst = worst.max(rel);
                    }
                }
            }
            println!("  {dtype:?}: peggiore relativo {worst:.5}");
        }
    }

    /// Contract: the fused SDPA reads a K/V view that begins partway into its
    /// buffer, exactly where the view says it does.
    ///
    /// This is what a sliding window hands the kernel: the last `window` tokens
    /// of a longer cache, which is a view with a non-zero start offset and a
    /// gap between heads. It used to be copied into fresh contiguous memory
    /// first, and that copy was measured at eight times the cost of the kernel
    /// it fed. The copy also hid a defect, since candle counts a start offset in
    /// elements and Metal wants bytes: without the copy, and before the fix,
    /// this read eight rows too early and answered fluently from the wrong
    /// tokens. Every value of V here is its own row index, so a shifted read
    /// moves the output mean and cannot pass by accident.
    #[test]
    fn sdpa_reads_a_view_that_starts_partway_into_its_buffer() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for (h, h_kv, d, cap, start, len) in [
            (4usize, 4usize, 128usize, 64usize, 16usize, 32usize),
            (16, 8, 256, 2048, 1024, 1024),
            (8, 2, 64, 100, 37, 63),
        ] {
            let rows = |n: usize| -> Vec<f32> { (0..n).map(|i| (i / d % cap) as f32).collect() };
            let q = Tensor::from_vec(
                (0..h * d)
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
                    .collect::<Vec<f32>>(),
                (1, h, 1, d),
                &dev,
            )
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
            let k_full = Tensor::from_vec(rows(h_kv * cap * d), (1, h_kv, cap, d), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let v_full = k_full.clone();
            let k_view = k_full.narrow(2, start, len).unwrap();
            let v_view = v_full.narrow(2, start, len).unwrap();
            assert!(!k_view.is_contiguous() || h_kv == 1);

            let scale = 1.0 / (d as f32).sqrt();
            let flat = |t: &Tensor| -> Vec<f32> {
                t.to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            let copiato = flat(
                &sdpa(
                    &q,
                    &k_view.contiguous().unwrap(),
                    &v_view.contiguous().unwrap(),
                    None,
                    false,
                    scale,
                    1.0,
                )
                .unwrap(),
            );
            let visto = flat(&sdpa(&q, &k_view, &v_view, None, false, scale, 1.0).unwrap());
            assert_eq!(
                copiato, visto,
                "d={d} start={start} len={len}: the view and its copy must give the same answer"
            );
            let media = visto.iter().sum::<f32>() / visto.len() as f32;
            assert!(
                media >= start as f32 && media <= (start + len) as f32,
                "d={d} start={start}: output mean {media} falls outside the rows the view covers"
            );
        }
    }

    /// Contract: attention on a cache view answers what attention on its copy
    /// answers.
    ///
    /// That view is what the cache hands over: a window into a buffer holding
    /// more tokens than this forward reads. Copying it first is a real cost at
    /// every layer of every chunk, and the kernels only need to be told how far
    /// apart two heads sit.
    #[test]
    fn attention_on_a_cache_view_matches_attention_on_its_copy() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for (h, h_kv, d, cap, start, len, window) in [
            (
                8usize, 4usize, 128usize, 512usize, 96usize, 320usize, 0usize,
            ),
            (16, 8, 256, 600, 64, 400, 128),
            (4, 1, 64, 300, 0, 200, 0),
            (32, 32, 96, 512, 0, 400, 0),
            (32, 32, 96, 512, 48, 400, 2047),
            (8, 8, 80, 300, 16, 200, 0),
        ] {
            let t_q = len / 2;
            let mk = |n: usize, salt: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| (((i + salt) % 19) as f32 - 9.0) * 0.3)
                    .collect()
            };
            let q = Tensor::from_vec(mk(h * t_q * d, 1), (1, h, t_q, d), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let big = Tensor::from_vec(mk(h_kv * cap * d, 7), (1, h_kv, cap, d), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let k_view = big.narrow(2, start, len).unwrap();
            let v_view = big.narrow(2, start, len).unwrap();
            assert!(!k_view.is_contiguous() || h_kv == 1);

            let scale = 1.0 / (d as f32).sqrt();
            let prefix = len - t_q;
            let flat = |t: &Tensor| -> Vec<f32> {
                t.to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            let copiato = flat(
                &flash_attention_metal_prefill(
                    &q,
                    &k_view.contiguous().unwrap(),
                    &v_view.contiguous().unwrap(),
                    FlashAttnCall {
                        scale,
                        softcap: None,
                        prefix_len: prefix,
                        window,
                        sinks: None,
                    },
                )
                .unwrap(),
            );
            let visto = flat(
                &flash_attention_metal_prefill(
                    &q,
                    &k_view,
                    &v_view,
                    FlashAttnCall {
                        scale,
                        softcap: None,
                        prefix_len: prefix,
                        window,
                        sinks: None,
                    },
                )
                .unwrap(),
            );
            assert_eq!(
                copiato, visto,
                "d={d} len={len} window={window}: the view and its copy must agree"
            );
        }
    }

    /// Contract: a 512-wide head in BF16 is reported as reaching a hardware
    /// path wherever the tensor-unit kernels are available, since one was
    /// built for it; the simdgroup kernel alone cannot tile that width whole,
    /// and reporting from it alone kept the wide layers on the naive path.
    #[test]
    fn a_wide_head_reaches_the_hardware_path_where_the_tensor_units_are() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let candle_core::Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_gemm_available(md.device()) {
            eprintln!("TensorOps library unavailable on this GPU, skipping");
            return;
        }
        assert!(flash_attention_uses_hardware_path(512, DType::BF16, &dev));
        assert!(flash_attention_uses_hardware_path(256, DType::BF16, &dev));
        assert!(
            !flash_attention_uses_hardware_path(512, DType::F32, &dev),
            "F32 has no tensor-unit kernel and no whole tile at 512"
        );
    }

    /// Contract: a window at least as wide as the sequence masks exactly what no
    /// window masks, so it must give the identical answer, bit for bit.
    ///
    /// This is the sharp half of the windowed cover. The generated parity above
    /// compares against the reference, and in BF16 its honest tolerance is wide
    /// enough that a mask off by one token, or a block skipped one too early,
    /// can hide inside it. Here both sides run the same kernel on the same data
    /// and the only difference is the window, so the comparison needs no
    /// tolerance at all and a single wrongly masked token fails it. The shapes
    /// cover both kernels: BF16 at 64/128/256 goes to the TensorOps path, F32
    /// and 512 to the tiled one.
    /// Contract: under a window, a row's bits do not depend on how many rows
    /// run with it nor on how far back the keys handed over reach, as long as
    /// they start on the same tile grid.
    ///
    /// This is what lets a windowed model answer the same in one chunk, in
    /// several, from the cache and inside a batch. The last row of a
    /// 1262-token sequence is computed alone and among 20, 238 and 750 rows,
    /// over keys starting 0, 128, 512 and 640 tokens in. A start off the grid
    /// is the case the caller must not produce: at 256-wide BF16 heads it
    /// moved 23 of 1024 values.
    #[test]
    fn a_windowed_row_is_the_same_in_any_chunk_on_the_grid() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let (total, window) = (1262usize, 512usize);
        for (dtype, d, h, h_kv) in [
            (DType::BF16, 256usize, 4usize, 1usize),
            (DType::BF16, 64, 4, 2),
            (DType::BF16, 128, 4, 4),
            (DType::F32, 128, 2, 1),
            (DType::BF16, 512, 2, 1),
        ] {
            let mkt = |n: usize, salt: u64, shape: (usize, usize, usize, usize)| {
                let data: Vec<f32> = (0..n)
                    .map(|i| {
                        let x = (i as u64).wrapping_mul(2654435761).wrapping_add(salt * 977) % 1009;
                        (x as f32 - 504.0) * 0.004
                    })
                    .collect();
                Tensor::from_vec(data, shape, &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let q = mkt(h * total * d, 1, (1, h, total, d));
            let k = mkt(h_kv * total * d, 7, (1, h_kv, total, d));
            let v = mkt(h_kv * total * d, 13, (1, h_kv, total, d));
            let last_row = |t_q: usize, kv_from: usize| -> Vec<f32> {
                let held = total - kv_from;
                let out = flash_attention_metal_prefill(
                    &q.narrow(2, total - t_q, t_q).unwrap().contiguous().unwrap(),
                    &k.narrow(2, kv_from, held).unwrap(),
                    &v.narrow(2, kv_from, held).unwrap(),
                    FlashAttnCall {
                        scale: 1.0 / (d as f32).sqrt(),
                        softcap: None,
                        prefix_len: held - t_q,
                        window,
                        sinks: None,
                    },
                )
                .unwrap();
                out.narrow(2, t_q - 1, 1)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            let alone = last_row(1, 640);
            for (t_q, kv_from) in [
                (1usize, 0usize),
                (1, 128),
                (1, 512),
                (20, 640),
                (20, 0),
                (238, 512),
                (238, 0),
                (750, 0),
                (1262, 0),
            ] {
                assert_eq!(
                    last_row(t_q, kv_from),
                    alone,
                    "{dtype:?} d={d}: {t_q} rows over keys from {kv_from}"
                );
            }
        }
    }

    #[test]
    fn a_window_wider_than_the_sequence_changes_nothing() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for (dtype, d, h, h_kv, t_q, prefix) in [
            (DType::BF16, 64usize, 4usize, 2usize, 33usize, 100usize),
            (DType::BF16, 128, 8, 8, 64, 32),
            (DType::BF16, 256, 4, 1, 200, 0),
            (DType::BF16, 512, 2, 1, 48, 16),
            (DType::F32, 128, 4, 2, 96, 8),
        ] {
            let t_kv = t_q + prefix;
            let mk = |n: usize, salt: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| (((i + salt) % 17) as f32 - 8.0) * 0.5)
                    .collect()
            };
            let mkt = |n: usize, salt: usize, shape: (usize, usize, usize, usize)| {
                Tensor::from_vec(mk(n, salt), shape, &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let q = mkt(h * t_q * d, 1, (1, h, t_q, d));
            let k = mkt(h_kv * t_kv * d, 7, (1, h_kv, t_kv, d));
            let v = mkt(h_kv * t_kv * d, 13, (1, h_kv, t_kv, d));
            let scale = 1.0 / (d as f32).sqrt();

            let flat = |t: &Tensor| -> Vec<f32> {
                t.to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            let base = flat(
                &flash_attention_metal_prefill(
                    &q,
                    &k,
                    &v,
                    FlashAttnCall {
                        scale,
                        softcap: None,
                        prefix_len: prefix,
                        window: 0,
                        sinks: None,
                    },
                )
                .unwrap(),
            );
            for window in [t_kv, t_kv + 10] {
                let wide = flat(
                    &flash_attention_metal_prefill(
                        &q,
                        &k,
                        &v,
                        FlashAttnCall {
                            scale,
                            softcap: None,
                            prefix_len: prefix,
                            window,
                            sinks: None,
                        },
                    )
                    .unwrap(),
                );
                assert_eq!(
                    base, wide,
                    "{dtype:?} d={d} t_q={t_q} prefix={prefix}: window {window} changed the answer"
                );
            }
        }
    }

    /// Contract: the prefill kernel matches the reference at the lengths a real
    /// prompt reaches, not just the dozens of tokens the other cases cover.
    ///
    /// The gap mattered: when long prompts started returning nonsense, the
    /// existing cases could not tell whether attention was at fault, and F32
    /// parity at these lengths is what ruled the kernel out.
    #[test]
    fn flash_attn_prefill_matches_naive_at_prompt_lengths() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for t in [1024usize, 4096] {
            run_fa_parity(
                &dev,
                DType::F32,
                FaCase {
                    b: 1,
                    h: 12,
                    h_kv: 2,
                    t_q: t,
                    t_kv: t,
                    d: 128,
                    window: 0,
                },
                None,
                None,
                1e-3,
                &format!("f32 d128 prefill t={t}"),
            );
        }
    }

    #[test]
    fn flash_attn_f32_d64_prefill_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::F32,
            FaCase {
                b: 1,
                h: 2,
                h_kv: 2,
                t_q: 16,
                t_kv: 16,
                d: 64,
                window: 0,
            },
            None,
            None,
            1e-4,
            "f32/d64/no-prefix",
        );
    }

    #[test]
    fn flash_attn_bf16_d64_prefill_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 4,
                t_q: 16,
                t_kv: 16,
                d: 64,
                window: 0,
            },
            None,
            None,
            0.05,
            "bf16/d64/no-prefix",
        );
    }

    #[test]
    fn flash_attn_bf16_d128_prefill_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 4,
                t_q: 8,
                t_kv: 8,
                d: 128,
                window: 0,
            },
            None,
            None,
            0.05,
            "bf16/d128/no-prefix",
        );
    }

    #[test]
    fn flash_attn_bf16_d256_gqa_prefix_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 16,
                h_kv: 4,
                t_q: 70,
                t_kv: 90,
                d: 256,
                window: 0,
            },
            None,
            None,
            0.05,
            "bf16/d256/gqa/prefix",
        );
    }

    #[test]
    fn flash_attn_bf16_d64_gqa_matches_naive() {
        // n_heads=8, n_kv_heads=2 (GQA factor 4)
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 8,
                h_kv: 2,
                t_q: 8,
                t_kv: 8,
                d: 64,
                window: 0,
            },
            None,
            None,
            0.05,
            "bf16/d64/gqa",
        );
    }

    #[test]
    fn flash_attn_bf16_d64_softcap_matches_naive() {
        // Gemma2-style softcap
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 4,
                t_q: 16,
                t_kv: 16,
                d: 64,
                window: 0,
            },
            Some(30.0),
            None,
            0.05,
            "bf16/d64/softcap",
        );
    }

    #[test]
    fn flash_attn_bf16_d64_with_prefix_cache_matches_naive() {
        // prefix_len = 24, t_q = 8 gives t_kv = 32 (simulates 24-token KV cache hit)
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 4,
                t_q: 8,
                t_kv: 32,
                d: 64,
                window: 0,
            },
            None,
            None,
            0.05,
            "bf16/d64/prefix=24",
        );
    }

    fn sinks_for(dev: &Device, h: usize) -> Tensor {
        Tensor::from_vec(
            (0..h).map(|i| (i as f32 - 1.5) * 0.7).collect::<Vec<f32>>(),
            h,
            dev,
        )
        .unwrap()
    }

    /// Contract: with a per-head sink the tiled kernel matches the reference
    /// that folds the sink into the softmax denominator, so a sink model's
    /// prefill can leave the row-count-dependent GEMM fallback.
    #[test]
    fn flash_attn_bf16_d64_sink_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let sinks = sinks_for(&dev, 4);
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 2,
                t_q: 40,
                t_kv: 40,
                d: 64,
                window: 0,
            },
            None,
            Some(&sinks),
            0.05,
            "bf16/d64/sink",
        );
    }

    /// Contract: the sink holds across a cached prefix and a sliding window,
    /// the shape of every gpt-oss layer, the cached tail of one query included.
    #[test]
    fn flash_attn_bf16_d64_sink_with_prefix_and_window_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let sinks = sinks_for(&dev, 4);
        for (t_q, t_kv, window) in [(8usize, 32usize, 0usize), (1, 300, 128), (40, 300, 128)] {
            run_fa_parity(
                &dev,
                DType::BF16,
                FaCase {
                    b: 1,
                    h: 4,
                    h_kv: 4,
                    t_q,
                    t_kv,
                    d: 64,
                    window,
                },
                None,
                Some(&sinks),
                0.05,
                &format!("bf16/d64/sink/prefix={}/window={window}", t_kv - t_q),
            );
        }
    }

    #[test]
    fn flash_attn_f16_d64_prefill_matches_naive() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::F16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 4,
                t_q: 16,
                t_kv: 16,
                d: 64,
                window: 0,
            },
            None,
            None,
            0.02,
            "f16/d64/no-prefix",
        );
    }

    #[test]
    fn flash_attn_rejects_cpu_tensors() {
        let dev = Device::Cpu;
        let q = Tensor::zeros((1, 4, 4, 64), DType::F32, &dev).unwrap();
        let k = Tensor::zeros((1, 4, 4, 64), DType::F32, &dev).unwrap();
        let v = Tensor::zeros((1, 4, 4, 64), DType::F32, &dev).unwrap();
        let err = flash_attention_metal_prefill(
            &q,
            &k,
            &v,
            FlashAttnCall {
                scale: 0.125,
                softcap: None,
                prefix_len: 0,
                window: 0,
                sinks: None,
            },
        )
        .expect_err("must reject CPU tensors");
        assert!(format!("{err}").contains("Metal"));
    }

    /// Contract: the kernel is offered for any head width it can actually run,
    /// which is any multiple of four whose tiling fits this GPU's threadgroup
    /// memory.
    ///
    /// This replaces a list of three widths that doubled as the answer to
    /// whether the kernel could run at all. The kernel takes the head width at
    /// runtime and only needs it divisible by four, so the list was refusing
    /// widths it handles: Gemma 4's global layers are 512 wide, and every one
    /// of them fell back to the generic path, which is what made decode
    /// collapse from 13.9 to 5.3 tokens a second once a prompt filled the
    /// cache.
    #[test]
    fn flash_attn_is_offered_for_every_width_it_can_run() {
        for d in [64usize, 128, 256, 512] {
            assert!(
                flash_attention_metal_available(d, DType::BF16, 0),
                "head width {d} should be available"
            );
        }
        assert!(!flash_attention_metal_available(66, DType::BF16, 0));
        assert!(!flash_attention_metal_available(0, DType::BF16, 0));
        for window in [1usize, 31, 1024] {
            assert!(
                flash_attention_metal_available(128, DType::BF16, window),
                "window {window} should be available"
            );
        }
    }

    #[test]
    fn flash_attn_bf16_long_prefix_matches_naive() {
        // Stress test: short prefill, long prefix cache (decode-after-prefill scenario)
        // T_q=4, T_kv=128 (prefix=124), exercises the n_block_max optimization.
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_fa_parity(
            &dev,
            DType::BF16,
            FaCase {
                b: 1,
                h: 4,
                h_kv: 4,
                t_q: 4,
                t_kv: 128,
                d: 64,
                window: 0,
            },
            None,
            None,
            0.05,
            "bf16/d64/long-prefix",
        );
    }

    fn pack_awq(matrix: &[Vec<u8>], rows: usize, out_features: usize) -> Vec<i32> {
        let packed_out = out_features / 8;
        let mut words = vec![0u32; rows * packed_out];
        for (i, row) in matrix.iter().enumerate().take(rows) {
            for j in 0..packed_out {
                let mut word = 0u32;
                for (k, &off) in AWQ_PACK_ORDER.iter().enumerate() {
                    word |= ((row[j * 8 + off] as u32) & 0xF) << (4 * k as u32);
                }
                words[i * packed_out + j] = word;
            }
        }
        words.into_iter().map(|w| w as i32).collect()
    }

    pub(super) fn build_awq_triplet(
        dev: &Device,
        dtype: DType,
        in_features: usize,
        out_features: usize,
        group_size: usize,
    ) -> AwqRawTensors {
        let groups = in_features / group_size;
        let iweight: Vec<Vec<u8>> = (0..in_features)
            .map(|i| {
                (0..out_features)
                    .map(|j| ((i * 5 + j * 3 + 1) & 0xF) as u8)
                    .collect()
            })
            .collect();
        let izero: Vec<Vec<u8>> = (0..groups)
            .map(|g| {
                (0..out_features)
                    .map(|j| ((g * 7 + j + 2) & 0xF) as u8)
                    .collect()
            })
            .collect();
        let scales: Vec<f32> = (0..groups)
            .flat_map(|g| {
                (0..out_features).map(move |j| {
                    let h = ((g * 7919 + j) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                    (0.004 + 0.012 * (h & 0xFFFF) as f32 / 65536.0)
                        * (1u64 << ((h >> 16) & 3)) as f32
                })
            })
            .collect();

        let qweight = Tensor::from_vec(
            pack_awq(&iweight, in_features, out_features),
            (in_features, out_features / 8),
            dev,
        )
        .unwrap();
        let qzeros = Tensor::from_vec(
            pack_awq(&izero, groups, out_features),
            (groups, out_features / 8),
            dev,
        )
        .unwrap();
        let scales = Tensor::from_vec(scales, (groups, out_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        AwqRawTensors::new_awq(4, qweight, qzeros, scales)
    }

    fn parity_tol(reference: &[f32]) -> f32 {
        let max_abs = reference.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        0.06 * max_abs + 1e-2
    }

    fn run_w4a16_gemv_parity(
        dev: &Device,
        dtype: DType,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        label: &str,
    ) {
        let raw = build_awq_triplet(dev, dtype, in_features, out_features, group_size);
        let x_data: Vec<f32> = (0..in_features)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.03)
            .collect();
        let x = Tensor::from_vec(x_data, (1, in_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let y_kernel = w4a16_matmul(
            &x,
            &raw.qweight,
            raw.qzeros.as_ref().expect("AWQ qzeros"),
            &raw.scales,
        )
        .expect("w4a16 kernel must not error");

        let w_ref = dequantize_awq(&raw, dev, DType::F32).unwrap();
        let x_f32 = x.to_dtype(DType::F32).unwrap();
        let y_ref = x_f32
            .matmul(&w_ref.t().unwrap().contiguous().unwrap())
            .unwrap();

        assert_eq!(
            y_kernel.dims2().unwrap(),
            (1, out_features),
            "{label}: shape"
        );
        let f = y_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            f.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    fn batch_x(dev: &Device, dtype: DType, m: usize, in_features: usize) -> Tensor {
        let x_data: Vec<f32> = (0..m * in_features)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
            .collect();
        Tensor::from_vec(x_data, (m, in_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    }

    fn assert_batch_parity(y_kernel: &Tensor, y_ref: &Tensor, m: usize, out: usize, label: &str) {
        assert_eq!(y_kernel.dims2().unwrap(), (m, out), "{label}: shape");
        let f = y_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(f.iter().all(|v| v.is_finite()), "{label}: non-finite");
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    fn run_w4a16_gemv_batch_parity(dev: &Device, dtype: DType, m: usize, label: &str) {
        let (in_features, out_features, group_size) = (256usize, 128usize, 64usize);
        let raw = build_awq_triplet(dev, dtype, in_features, out_features, group_size);
        let x = batch_x(dev, dtype, m, in_features);

        let y_kernel = w4a16_matmul(
            &x,
            &raw.qweight,
            raw.qzeros.as_ref().expect("AWQ qzeros"),
            &raw.scales,
        )
        .expect("batched w4a16 kernel must not error");

        let w_ref = dequantize_awq(&raw, dev, DType::F32).unwrap();
        let y_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w_ref.t().unwrap().contiguous().unwrap())
            .unwrap();
        assert_batch_parity(&y_kernel, &y_ref, m, out_features, label);
    }

    #[test]
    fn w4a16_gemv_batch_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for m in [2usize, 4, 8] {
            run_w4a16_gemv_batch_parity(&dev, DType::BF16, m, "w4 batch bf16");
        }
    }

    #[test]
    fn w4a16_gemv_batch_f16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w4a16_gemv_batch_parity(&dev, DType::F16, 3, "w4 batch f16");
    }

    #[test]
    fn w8a16_gemv_batch_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let (in_features, out_features, group_size) = (256usize, 128usize, 64usize);
        let (qw, qz, sc, ref_w) =
            build_w8a16_triplet(&dev, DType::BF16, in_features, out_features, group_size);
        for m in [2usize, 5, 8] {
            let x = batch_x(&dev, DType::BF16, m, in_features);
            let y_kernel = w8a16_matmul(&x, &qw, &qz, &sc).expect("w8a16 batch must not error");
            let w_ref = Tensor::from_vec(ref_w.clone(), (out_features, in_features), &dev).unwrap();
            let y_ref = x
                .to_dtype(DType::F32)
                .unwrap()
                .matmul(&w_ref.t().unwrap().contiguous().unwrap())
                .unwrap();
            assert_batch_parity(&y_kernel, &y_ref, m, out_features, "w8 batch bf16");
        }
    }

    fn run_dequant_w4_parity(
        dev: &Device,
        dtype: DType,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        label: &str,
    ) {
        let raw = build_awq_triplet(dev, dtype, in_features, out_features, group_size);
        let w_kernel = dequantize_w4(
            &raw.qweight,
            raw.qzeros.as_ref().expect("AWQ qzeros"),
            &raw.scales,
        )
        .expect("dequantize_w4 must not error"); // [in, out]
        let w_ref = dequantize_awq(&raw, dev, DType::F32).unwrap(); // [out, in]
        let w_ref_t = w_ref.t().unwrap().contiguous().unwrap(); // [in, out]

        assert_eq!(
            w_kernel.dims2().unwrap(),
            (in_features, out_features),
            "{label}: shape"
        );
        let f = w_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = w_ref_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    #[test]
    fn w4a16_gemv_bf16_g128_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w4a16_gemv_parity(&dev, DType::BF16, 256, 128, 128, "bf16/g128");
    }

    #[test]
    fn w4a16_gemv_bf16_g64_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w4a16_gemv_parity(&dev, DType::BF16, 256, 128, 64, "bf16/g64");
    }

    #[test]
    fn w4a16_gemv_bf16_wide_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w4a16_gemv_parity(&dev, DType::BF16, 512, 256, 128, "bf16/wide");
    }

    #[test]
    fn w4a16_gemv_f16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w4a16_gemv_parity(&dev, DType::F16, 256, 128, 64, "f16/g64");
    }

    #[test]
    fn dequantize_w4_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_dequant_w4_parity(&dev, DType::BF16, 256, 128, 128, "bf16/g128");
    }

    #[test]
    fn dequantize_w4_f16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_dequant_w4_parity(&dev, DType::F16, 256, 128, 64, "f16/g64");
    }

    #[test]
    fn w4a16_matmul_rejects_cpu_tensors() {
        let dev = Device::Cpu;
        let raw = build_awq_triplet(&dev, DType::F32, 64, 64, 32);
        let x = Tensor::zeros((1, 64), DType::F32, &dev).unwrap();
        let err = w4a16_matmul(
            &x,
            &raw.qweight,
            raw.qzeros.as_ref().expect("AWQ qzeros"),
            &raw.scales,
        )
        .expect_err("must reject CPU tensors");
        assert!(
            format!("{err}").contains("Metal"),
            "unexpected error: {err}"
        );
    }

    fn pack_awq_8bit(matrix: &[Vec<u8>], rows: usize, out_features: usize) -> Vec<i32> {
        let packed_out = out_features / 4;
        let mut words = vec![0u32; rows * packed_out];
        for (i, row) in matrix.iter().enumerate().take(rows) {
            for j in 0..packed_out {
                let mut word = 0u32;
                for k in 0..4 {
                    word |= (row[j * 4 + k] as u32) << (8 * k as u32);
                }
                words[i * packed_out + j] = word;
            }
        }
        words.into_iter().map(|w| w as i32).collect()
    }

    fn build_w8a16_triplet(
        dev: &Device,
        dtype: DType,
        in_features: usize,
        out_features: usize,
        group_size: usize,
    ) -> (Tensor, Tensor, Tensor, Vec<f32>) {
        let groups = in_features / group_size;
        let iweight: Vec<Vec<u8>> = (0..in_features)
            .map(|i| {
                (0..out_features)
                    .map(|j| ((i * 11 + j * 7) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let izero: Vec<Vec<u8>> = (0..groups)
            .map(|g| {
                (0..out_features)
                    .map(|j| ((g * 31 + j * 5 + 2) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let scales_f: Vec<f32> = (0..groups)
            .flat_map(|g| (0..out_features).map(move |j| 0.001 + 0.0007 * ((g + j) % 17) as f32))
            .collect();

        let mut ref_w = vec![0f32; out_features * in_features];
        for i in 0..in_features {
            let g = i / group_size;
            for j in 0..out_features {
                let v = (iweight[i][j] as i32 - izero[g][j] as i32) as f32
                    * scales_f[g * out_features + j];
                ref_w[j * in_features + i] = v;
            }
        }

        let qweight = Tensor::from_vec(
            pack_awq_8bit(&iweight, in_features, out_features),
            (in_features, out_features / 4),
            dev,
        )
        .unwrap();
        let qzeros = Tensor::from_vec(
            pack_awq_8bit(&izero, groups, out_features),
            (groups, out_features / 4),
            dev,
        )
        .unwrap();
        let scales = Tensor::from_vec(scales_f, (groups, out_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        (qweight, qzeros, scales, ref_w)
    }

    fn run_w8a16_gemv_parity(
        dev: &Device,
        dtype: DType,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        label: &str,
    ) {
        let (qw, qz, sc, ref_w) =
            build_w8a16_triplet(dev, dtype, in_features, out_features, group_size);
        let x_data: Vec<f32> = (0..in_features)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.03)
            .collect();
        let x = Tensor::from_vec(x_data.clone(), (1, in_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let y_kernel = w8a16_matmul(&x, &qw, &qz, &sc).expect("w8a16 kernel must not error");

        let w_ref = Tensor::from_vec(ref_w.clone(), (out_features, in_features), dev).unwrap();
        let x_f32 = x.to_dtype(DType::F32).unwrap();
        let y_ref = x_f32
            .matmul(&w_ref.t().unwrap().contiguous().unwrap())
            .unwrap();

        assert_eq!(
            y_kernel.dims2().unwrap(),
            (1, out_features),
            "{label}: shape"
        );
        let f = y_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            f.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    fn run_dequant_w8_parity(
        dev: &Device,
        dtype: DType,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        label: &str,
    ) {
        let (qw, qz, sc, ref_w) =
            build_w8a16_triplet(dev, dtype, in_features, out_features, group_size);
        let w_kernel = dequantize_w8(&qw, &qz, &sc).expect("dequantize_w8 must not error");
        let w_ref = Tensor::from_vec(ref_w, (out_features, in_features), dev).unwrap();
        let w_ref_t = w_ref.t().unwrap().contiguous().unwrap();

        assert_eq!(
            w_kernel.dims2().unwrap(),
            (in_features, out_features),
            "{label}: shape"
        );
        let f = w_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = w_ref_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    #[test]
    fn w8a16_gemv_bf16_g128_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w8a16_gemv_parity(&dev, DType::BF16, 256, 128, 128, "w8/bf16/g128");
    }

    #[test]
    fn w8a16_gemv_f16_g64_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_w8a16_gemv_parity(&dev, DType::F16, 256, 128, 64, "w8/f16/g64");
    }

    #[test]
    fn dequantize_w8_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_dequant_w8_parity(&dev, DType::BF16, 256, 128, 128, "w8/bf16/g128");
    }

    pub(super) fn build_gptq_triplet(
        dev: &Device,
        dtype: DType,
        bits: u32,
        in_features: usize,
        out_features: usize,
        group_size: usize,
    ) -> crate::common::awq::QuantWeight {
        let pf = 32usize / bits as usize;
        let groups = in_features / group_size;
        let mask = (1u32 << bits) - 1;

        let packed_in = in_features / pf;
        let mut qw = vec![0i32; packed_in * out_features];
        for iw in 0..packed_in {
            for o in 0..out_features {
                let mut w = 0u32;
                for k in 0..pf {
                    let i = iw * pf + k;
                    let v = ((i * 13 + o * 7) as u32) & mask;
                    w |= v << (bits * k as u32);
                }
                qw[iw * out_features + o] = w as i32;
            }
        }
        let packed_out = out_features / pf;
        let mut qz = vec![0i32; groups * packed_out];
        for g in 0..groups {
            for ow in 0..packed_out {
                let mut w = 0u32;
                for k in 0..pf {
                    let o = ow * pf + k;
                    let v = ((g * 31 + o * 17 + 1) as u32) & mask;
                    w |= v << (bits * k as u32);
                }
                qz[g * packed_out + ow] = w as i32;
            }
        }
        let scales: Vec<f32> = (0..groups)
            .flat_map(|g| (0..out_features).map(move |o| 0.002 + 0.0005 * ((g + o) % 11) as f32))
            .collect();

        let qweight = Tensor::from_vec(qw, (packed_in, out_features), dev).unwrap();
        let qzeros = Tensor::from_vec(qz, (groups, packed_out), dev).unwrap();
        let scales_t = Tensor::from_vec(scales, (groups, out_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        crate::common::awq::QuantWeight::new_gptq(bits, false, qweight, Some(qzeros), scales_t)
    }

    fn run_gptq_gemv_parity(
        dev: &Device,
        dtype: DType,
        bits: u32,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        label: &str,
    ) {
        let raw = build_gptq_triplet(dev, dtype, bits, in_features, out_features, group_size);
        let x_data: Vec<f32> = (0..in_features)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect();
        let x = Tensor::from_vec(x_data, (1, in_features), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let y_kernel = gptq_matmul(
            &x,
            &raw.qweight,
            raw.qzeros.as_ref().expect("GPTQ qzeros"),
            &raw.scales,
            bits,
        )
        .expect("gptq kernel must not error");

        let w_ref = crate::common::awq::dequantize_gptq(&raw, dev, DType::F32).unwrap();
        let x_f32 = x.to_dtype(DType::F32).unwrap();
        let y_ref = x_f32
            .matmul(&w_ref.t().unwrap().contiguous().unwrap())
            .unwrap();

        assert_eq!(
            y_kernel.dims2().unwrap(),
            (1, out_features),
            "{label}: shape"
        );
        let f = y_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            f.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    fn run_gptq_dequant_parity(
        dev: &Device,
        dtype: DType,
        bits: u32,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        label: &str,
    ) {
        let raw = build_gptq_triplet(dev, dtype, bits, in_features, out_features, group_size);
        let w_kernel = dequantize_gptq_packed(
            &raw.qweight,
            raw.qzeros.as_ref().expect("GPTQ qzeros"),
            &raw.scales,
            bits,
        )
        .expect("dequantize_gptq_packed must not error"); // [in, out]
        let w_ref = crate::common::awq::dequantize_gptq(&raw, dev, DType::F32).unwrap(); // [out, in]
        let w_ref_t = w_ref.t().unwrap().contiguous().unwrap();

        assert_eq!(
            w_kernel.dims2().unwrap(),
            (in_features, out_features),
            "{label}: shape"
        );
        let f = w_kernel
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = w_ref_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff = {diff} (tol {tol})");
    }

    #[test]
    fn gptq4_gemv_bf16_g128_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_gptq_gemv_parity(&dev, DType::BF16, 4, 256, 128, 128, "gptq4/bf16/g128");
    }

    #[test]
    fn gptq8_gemv_bf16_g128_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_gptq_gemv_parity(&dev, DType::BF16, 8, 256, 128, 128, "gptq8/bf16/g128");
    }

    #[test]
    fn gptq4_gemv_f16_g64_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_gptq_gemv_parity(&dev, DType::F16, 4, 256, 128, 64, "gptq4/f16/g64");
    }

    #[test]
    fn gptq8_dequantize_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_gptq_dequant_parity(&dev, DType::BF16, 8, 256, 128, 128, "gptq8/bf16/g128");
    }

    /// Contract: [`f8_block_dequant_bf16`] is bitwise identical to the
    /// resident loader's CPU chain (F8 to F32 to BF16, then the F32 block
    /// scale fold, then back to BF16) over every byte encoding and a
    /// non-trivial scale grid. The streamed FP8 expert path relies on this
    /// for output byte-identity with resident loads.
    #[test]
    fn f8_block_dequant_matches_cpu_chain() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let (rows, cols) = (8usize, 256usize);
        let bytes: Vec<u8> = (0..rows * cols)
            .map(|i| {
                let b = (i * 37 + 11) as u8;
                // Avoid the NaN encoding 0bS1111111: NaN != NaN breaks compare.
                if b & 0x7F == 0x7F { b ^ 0x08 } else { b }
            })
            .collect();
        let scales: Vec<f32> = (0..4).map(|i| 0.5 + i as f32 * 0.75).collect();

        let cpu_w =
            Tensor::from_raw_buffer(&bytes, DType::F8E4M3, &[rows, cols], &Device::Cpu).unwrap();
        let cpu_sc = Tensor::from_vec(scales.clone(), (2, 2), &Device::Cpu).unwrap();
        let dequant = cpu_w
            .to_dtype(DType::F32)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let want: Vec<f32> = crate::common::weights::apply_scale_inv(
            &dequant.to_dtype(DType::F32).unwrap(),
            &cpu_sc,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

        let m_w = Tensor::from_raw_buffer(&bytes, DType::U8, &[rows, cols], &dev).unwrap();
        let m_sc = Tensor::from_vec(scales, (2, 2), &dev).unwrap();
        let got: Vec<f32> = f8_block_dequant_bf16(&m_w, &m_sc)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits(),
                "elem {i}: kernel {g} (bits {:08x}) != cpu {w} (bits {:08x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    /// Contract: the native F8 GEMV matches the dequantize-then-matmul
    /// reference within F32-reduction-order tolerance, for m = 1 and a
    /// batched m, on the Qwen3.6 expert shapes plus an odd-sized case, and
    /// its output is bitwise deterministic across 48 runs.
    #[test]
    fn f8_gemv_parity_and_determinism() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for (out_f, in_f, s_r, s_c, m) in [
            (512usize, 2048usize, 4usize, 16usize, 1usize),
            (2048, 512, 16, 4, 1),
            (512, 2048, 4, 16, 4),
            (96, 160, 3, 5, 2),
        ] {
            let bytes: Vec<u8> = (0..out_f * in_f)
                .map(|i| {
                    let b = (i as u32 * 29 + 13) as u8;
                    if b & 0x7F == 0x7F { b ^ 0x08 } else { b }
                })
                .collect();
            let scales: Vec<f32> = (0..s_r * s_c).map(|i| 0.2 + (i % 7) as f32 * 0.3).collect();
            let x_data: Vec<f32> = (0..m * in_f).map(|i| (i as f32 * 0.013).sin()).collect();

            let w_dev = Tensor::from_raw_buffer(&bytes, DType::U8, &[out_f, in_f], &dev).unwrap();
            let sc_dev = Tensor::from_vec(scales.clone(), (s_r, s_c), &dev).unwrap();
            let x = Tensor::from_vec(x_data, (m, in_f), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();

            let got = f8_gemv(&x, &w_dev, &sc_dev)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            let w_bf16 = f8_block_dequant_bf16(&w_dev, &sc_dev).unwrap();
            let want = x
                .matmul(&w_bf16.t().unwrap())
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
            let max_diff = got
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            assert!(
                max_diff < 0.02 * scale,
                "[{out_f}x{in_f} m={m}] parity max_diff {max_diff} vs scale {scale}"
            );

            let reference: Vec<f32> = got;
            for run in 0..48 {
                let again = f8_gemv(&x, &w_dev, &sc_dev)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for (i, (a, b)) in again.iter().zip(&reference).enumerate() {
                    assert!(
                        a.to_bits() == b.to_bits(),
                        "[{out_f}x{in_f} m={m}] run {run} elem {i}: {a} != {b}"
                    );
                }
            }
        }
    }

    /// Contract: the quantized GEMV kernels are bitwise deterministic; the
    /// same inputs must produce the same output on every invocation. Guards
    /// the fixed-order split-K reduction: the previous epilogue accumulated
    /// partial sums with `atomic_fetch_add` on floats, whose scheduling-
    /// dependent order made temp-0 decode flip borderline tokens run to run.
    #[test]
    fn quant_gemv_kernels_are_bitwise_deterministic() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        // Small out + large in maximizes k_splits, the worst case for
        // reduction-order variance in the old atomic epilogue.
        let (in_features, out_features, group_size) = (3072usize, 128usize, 64usize);

        let awq = build_awq_triplet(&dev, DType::BF16, in_features, out_features, group_size);
        let gptq = build_gptq_triplet(&dev, DType::BF16, 8, in_features, out_features, group_size);

        let bits_of = |t: &Tensor| -> Vec<u32> {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };

        for m in [1usize, 4] {
            let x = batch_x(&dev, DType::BF16, m, in_features);

            let awq_runs: std::collections::HashSet<Vec<u32>> = (0..48)
                .map(|_| {
                    bits_of(
                        &w4a16_matmul(&x, &awq.qweight, awq.qzeros.as_ref().unwrap(), &awq.scales)
                            .unwrap(),
                    )
                })
                .collect();
            assert_eq!(
                awq_runs.len(),
                1,
                "w4a16 M={m}: {} distinct outputs in 48 runs",
                awq_runs.len()
            );

            let gptq_runs: std::collections::HashSet<Vec<u32>> = (0..48)
                .map(|_| {
                    bits_of(
                        &gptq_matmul(
                            &x,
                            &gptq.qweight,
                            gptq.qzeros.as_ref().unwrap(),
                            &gptq.scales,
                            8,
                        )
                        .unwrap(),
                    )
                })
                .collect();
            assert_eq!(
                gptq_runs.len(),
                1,
                "gptq8 M={m}: {} distinct outputs in 48 runs",
                gptq_runs.len()
            );
        }
    }

    fn run_gptq_gemv_batch_parity(dev: &Device, dtype: DType, bits: u32, m: usize, label: &str) {
        let (in_features, out_features, group_size) = (256usize, 128usize, 64usize);
        let raw = build_gptq_triplet(dev, dtype, bits, in_features, out_features, group_size);
        let x = batch_x(dev, dtype, m, in_features);

        let y_kernel = gptq_matmul(
            &x,
            &raw.qweight,
            raw.qzeros.as_ref().expect("GPTQ qzeros"),
            &raw.scales,
            bits,
        )
        .expect("batched gptq kernel must not error");

        let w_ref = crate::common::awq::dequantize_gptq(&raw, dev, DType::F32).unwrap();
        let y_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w_ref.t().unwrap().contiguous().unwrap())
            .unwrap();
        assert_batch_parity(&y_kernel, &y_ref, m, out_features, label);
    }

    #[test]
    fn gptq4_gemv_batch_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for m in [2usize, 4, 8] {
            run_gptq_gemv_batch_parity(&dev, DType::BF16, 4, m, "gptq4 batch bf16");
        }
    }

    #[test]
    fn gptq8_gemv_batch_bf16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        for m in [2usize, 5, 8] {
            run_gptq_gemv_batch_parity(&dev, DType::BF16, 8, m, "gptq8 batch bf16");
        }
    }

    #[test]
    fn gptq4_gemv_batch_f16_matches_reference() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        run_gptq_gemv_batch_parity(&dev, DType::F16, 4, 3, "gptq4 batch f16");
    }

    #[test]
    fn packed_quant_linear_chunked_m_gt8_matches_dequant() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        use crate::common::linear::PackedQuantLinear;
        let dtype = DType::BF16;
        let (in_features, out_features, group_size) = (256usize, 128usize, 64usize);

        let awq = build_awq_triplet(&dev, dtype, in_features, out_features, group_size);
        let w_awq = dequantize_awq(&awq, &dev, DType::F32).unwrap();
        let lin = PackedQuantLinear::new(awq, None, dtype).unwrap();
        let m = 12usize;
        let x = batch_x(&dev, dtype, m, in_features);
        let y = lin.forward(&x).unwrap().to_dtype(DType::F32).unwrap();
        let y_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w_awq.t().unwrap().contiguous().unwrap())
            .unwrap();
        assert_batch_parity(&y, &y_ref, m, out_features, "awq chunked m=12");

        let gptq = build_gptq_triplet(&dev, dtype, 4, in_features, out_features, group_size);
        let w_gptq = crate::common::awq::dequantize_gptq(&gptq, &dev, DType::F32).unwrap();
        let lin = PackedQuantLinear::new(gptq, None, dtype).unwrap();
        let m = 20usize;
        let x = batch_x(&dev, dtype, m, in_features);
        let y = lin.forward(&x).unwrap().to_dtype(DType::F32).unwrap();
        let y_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w_gptq.t().unwrap().contiguous().unwrap())
            .unwrap();
        assert_batch_parity(&y, &y_ref, m, out_features, "gptq chunked m=20");
    }

    #[test]
    #[ignore = "perf diagnostic"]
    fn w4a16_decode_perf_diagnostic() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let dtype = DType::BF16;
        let n = 2560; // square so W4A16 calls can be chained directly
        let group_size = 128;
        let iters = 144; // ~quantized matmuls per Qwen3-4B decode token

        let raw = build_awq_triplet(&dev, dtype, n, n, group_size);
        let w_bf16 = dequantize_awq(&raw, &dev, dtype)
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap();
        let x0 = Tensor::zeros((1, n), dtype, &dev).unwrap();

        for _ in 0..10 {
            let _ = w4a16_matmul(
                &x0,
                &raw.qweight,
                raw.qzeros.as_ref().expect("AWQ qzeros"),
                &raw.scales,
            )
            .unwrap();
            let _ = x0.matmul(&w_bf16).unwrap();
        }
        x0.matmul(&w_bf16).unwrap().to_device(&Device::Cpu).unwrap();

        let per_call = |t: Instant| t.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t = Instant::now();
        let mut sink = Vec::with_capacity(iters);
        for _ in 0..iters {
            sink.push(
                w4a16_matmul(
                    &x0,
                    &raw.qweight,
                    raw.qzeros.as_ref().expect("AWQ qzeros"),
                    &raw.scales,
                )
                .unwrap(),
            );
        }
        sink.last().unwrap().to_device(&Device::Cpu).unwrap();
        let w4_indep = per_call(t);

        let t = Instant::now();
        let mut sink = Vec::with_capacity(iters);
        for _ in 0..iters {
            sink.push(x0.matmul(&w_bf16).unwrap());
        }
        sink.last().unwrap().to_device(&Device::Cpu).unwrap();
        let bf16_indep = per_call(t);
        drop(sink);

        let t = Instant::now();
        let mut x = x0.clone();
        for _ in 0..iters {
            x = w4a16_matmul(
                &x,
                &raw.qweight,
                raw.qzeros.as_ref().expect("AWQ qzeros"),
                &raw.scales,
            )
            .unwrap();
        }
        x.to_device(&Device::Cpu).unwrap();
        let w4_chain = per_call(t);

        let t = Instant::now();
        let mut x = x0.clone();
        for _ in 0..iters {
            x = x.matmul(&w_bf16).unwrap();
        }
        x.to_device(&Device::Cpu).unwrap();
        let bf16_chain = per_call(t);

        println!("[w4a16 {n}x{n}] per-call us  (iters={iters}):");
        println!("  independent : w4a16 {w4_indep:8.1}   bf16 {bf16_indep:8.1}");
        println!("  chained     : w4a16 {w4_chain:8.1}   bf16 {bf16_chain:8.1}");
    }

    #[test]
    #[ignore = "perf diagnostic"]
    fn packed_quant_m_gt8_chunked_vs_dequant_gemm() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };

        let dtype = DType::BF16;
        let group_size = 128usize;
        let iters = 30;
        for (in_features, out_features) in [(2560usize, 9728usize), (2560, 2560), (1024, 3072)] {
            let awq = build_awq_triplet(&dev, dtype, in_features, out_features, group_size);
            let awq_qz = awq.qzeros.as_ref().expect("AWQ qzeros");
            let gptq = build_gptq_triplet(&dev, dtype, 4, in_features, out_features, group_size);
            let gptq_qz = gptq.qzeros.as_ref().expect("GPTQ qzeros");

            let chunked_awq = |x: &Tensor| -> Tensor {
                let m = x.dim(0).unwrap();
                let mut parts = Vec::with_capacity(m.div_ceil(8));
                let mut row = 0;
                while row < m {
                    let rows = (m - row).min(8);
                    let xc = x.narrow(0, row, rows).unwrap();
                    parts.push(w4a16_matmul(&xc, &awq.qweight, awq_qz, &awq.scales).unwrap());
                    row += rows;
                }
                Tensor::cat(&parts, 0).unwrap()
            };
            let dequant_awq = |x: &Tensor| -> Tensor {
                let w = dequantize_w4(&awq.qweight, awq_qz, &awq.scales).unwrap();
                x.matmul(&w).unwrap()
            };
            let chunked_gptq = |x: &Tensor| -> Tensor {
                let m = x.dim(0).unwrap();
                let mut parts = Vec::with_capacity(m.div_ceil(8));
                let mut row = 0;
                while row < m {
                    let rows = (m - row).min(8);
                    let xc = x.narrow(0, row, rows).unwrap();
                    parts.push(gptq_matmul(&xc, &gptq.qweight, gptq_qz, &gptq.scales, 4).unwrap());
                    row += rows;
                }
                Tensor::cat(&parts, 0).unwrap()
            };
            let dequant_gptq = |x: &Tensor| -> Tensor {
                let w = dequantize_gptq_packed(&gptq.qweight, gptq_qz, &gptq.scales, 4).unwrap();
                x.matmul(&w).unwrap()
            };

            println!(
                "[{in_features}x{out_features} g{group_size} bf16] per-call us (iters={iters}):"
            );
            println!(
                "{:>4}  {:>12} {:>12}  {:>12} {:>12}",
                "M", "awq-chunk", "awq-dequant", "gptq-chunk", "gptq-dequant"
            );
            for m in [2usize, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128] {
                let x = batch_x(&dev, dtype, m, in_features);
                // warm up every path before timing any of them
                for _ in 0..3 {
                    chunked_awq(&x).to_device(&Device::Cpu).unwrap();
                    dequant_awq(&x).to_device(&Device::Cpu).unwrap();
                    chunked_gptq(&x).to_device(&Device::Cpu).unwrap();
                    dequant_gptq(&x).to_device(&Device::Cpu).unwrap();
                }
                let time = |f: &dyn Fn(&Tensor) -> Tensor| -> f64 {
                    let t = Instant::now();
                    let mut sink = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        sink.push(f(&x));
                    }
                    sink.last().unwrap().to_device(&Device::Cpu).unwrap();
                    t.elapsed().as_secs_f64() * 1e6 / iters as f64
                };
                // interleave A/B to keep thermal state comparable
                let ac1 = time(&chunked_awq);
                let ad1 = time(&dequant_awq);
                let gc1 = time(&chunked_gptq);
                let gd1 = time(&dequant_gptq);
                let ac2 = time(&chunked_awq);
                let ad2 = time(&dequant_awq);
                let gc2 = time(&chunked_gptq);
                let gd2 = time(&dequant_gptq);
                println!(
                    "{m:>4}  {:>12.1} {:>12.1}  {:>12.1} {:>12.1}",
                    ac1.min(ac2),
                    ad1.min(ad2),
                    gc1.min(gc2),
                    gd1.min(gd2)
                );
            }
        }
    }

    /// True TensorOps availability for the MPP tests: the library can
    /// compile on GPUs whose backend still rejects the cooperative-tensor
    /// pipelines (e.g. virtualized CI runners), so the guard builds a
    /// representative pipeline from every kernel family, not just the
    /// source.
    fn mpp_available(dev: &Device) -> bool {
        let Device::Metal(md) = dev else {
            return false;
        };
        let device = md.device();
        mpp_gemm_available(device)
            && [
                "mpp_gemm_bf16_nn",
                "mpp_gemm_bf16_nt",
                "mpp_gemm_w4_staged",
                "mpp_gemm_gptq4_staged",
                "mpp_fa_bf16_d64",
            ]
            .iter()
            .all(|k| get_or_compile_mpp_pipeline(device, k).is_ok())
    }

    #[test]
    fn mpp_gemm_nn_and_nt_match_candle() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        if !mpp_available(&dev) {
            eprintln!("skipping: TensorOps GEMM unavailable on this machine");
            return;
        }
        let mk = |rows: usize, cols: usize, seed: usize| -> Tensor {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| (((i + seed) % 17) as f32 - 8.0) * 0.03)
                .collect();
            Tensor::from_vec(v, (rows, cols), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        for (m, k, n) in [(128usize, 256usize, 192usize), (37, 192, 100), (64, 96, 64)] {
            let a = mk(m, k, 1);
            let w_nn = mk(k, n, 5); // [k, n] contiguous -> nn kernel
            let w_nk = mk(n, k, 9); // [n, k] contiguous; its .t() view -> nt kernel
            let w_nt = w_nk.t().unwrap();

            for (label, w) in [("nn", &w_nn), ("nt", &w_nt)] {
                let y = mpp_matmul(&a, w).unwrap();
                let y_ref = a
                    .to_dtype(DType::F32)
                    .unwrap()
                    .matmul(&w.to_dtype(DType::F32).unwrap().contiguous().unwrap())
                    .unwrap();
                let f = y
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert!(f.iter().all(|v| v.is_finite()), "{label}: non-finite");
                let diff = max_abs_diff_f32(&f, &r);
                let tol = parity_tol(&r);
                assert!(
                    diff < tol,
                    "mpp {label} {m}x{k}x{n}: max_abs_diff {diff} (tol {tol})"
                );
            }
        }
    }

    #[test]
    fn maybe_mpp_matmul_declines_unsupported_inputs() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        let small = Tensor::zeros((8, 64), DType::BF16, &dev).unwrap();
        let w = Tensor::zeros((64, 32), DType::BF16, &dev).unwrap();
        assert!(maybe_mpp_matmul(&small, &w).unwrap().is_none());
        let f32x = Tensor::zeros((128, 64), DType::F32, &dev).unwrap();
        let f32w = Tensor::zeros((64, 32), DType::F32, &dev).unwrap();
        assert!(maybe_mpp_matmul(&f32x, &f32w).unwrap().is_none());
        let x = Tensor::zeros((128, 48), DType::BF16, &dev).unwrap();
        assert!(maybe_mpp_matmul(&x, &w).unwrap().is_none());
    }

    fn assert_quant_parity(y: &Tensor, x: &Tensor, w_ref: &Tensor, label: &str) {
        let y_ref = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w_ref.t().unwrap().contiguous().unwrap())
            .unwrap();
        let f = y
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(f.iter().all(|v| v.is_finite()), "{label}: non-finite");
        let diff = max_abs_diff_f32(&f, &r);
        let tol = parity_tol(&r);
        assert!(diff < tol, "{label}: max_abs_diff {diff} (tol {tol})");
    }

    #[test]
    fn mpp_quant_staged_matches_dequant_reference() {
        use crate::common::awq::PackDim;
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        if !mpp_available(&dev) {
            eprintln!("skipping: TensorOps GEMM unavailable on this machine");
            return;
        }
        for (m, k, n, g) in [(70usize, 192usize, 104usize, 64usize), (70, 160, 104, 32)] {
            let x = batch_x(&dev, DType::BF16, m, k);

            let raw = build_awq_triplet(&dev, DType::BF16, k, n, g);
            let w_ref = dequantize_awq(&raw, &dev, DType::F32).unwrap();
            let y = mpp_quant_matmul(
                &x,
                &raw.qweight,
                raw.qzeros.as_ref().unwrap(),
                &raw.scales,
                4,
                PackDim::Out,
            )
            .unwrap();
            assert_quant_parity(&y, &x, &w_ref, &format!("w4 staged {m}x{k}x{n} g{g}"));

            let (qw, qz, sc, ref_w) = build_w8a16_triplet(&dev, DType::BF16, k, n, g);
            let w_ref = Tensor::from_vec(ref_w, (n, k), &dev).unwrap();
            let y = mpp_quant_matmul(&x, &qw, &qz, &sc, 8, PackDim::Out).unwrap();
            assert_quant_parity(&y, &x, &w_ref, &format!("w8 staged {m}x{k}x{n} g{g}"));

            for bits in [4u32, 8] {
                let raw = build_gptq_triplet(&dev, DType::BF16, bits, k, n, g);
                let w_ref = crate::common::awq::dequantize_gptq(&raw, &dev, DType::F32).unwrap();
                let y = mpp_quant_matmul(
                    &x,
                    &raw.qweight,
                    raw.qzeros.as_ref().unwrap(),
                    &raw.scales,
                    bits,
                    PackDim::In,
                )
                .unwrap();
                assert_quant_parity(
                    &y,
                    &x,
                    &w_ref,
                    &format!("gptq{bits} staged {m}x{k}x{n} g{g}"),
                );
            }
        }
    }

    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn mpp_quant_staged_perf_probe() {
        use crate::common::awq::PackDim;
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        if !mpp_available(&dev) {
            eprintln!("skipping: TensorOps GEMM unavailable on this machine");
            return;
        }
        let (m, k, n, g) = (1024usize, 2560usize, 9728usize, 128usize);
        let x = batch_x(&dev, DType::BF16, m, k);
        let awq = build_awq_triplet(&dev, DType::BF16, k, n, g);
        let awq_qz = awq.qzeros.as_ref().unwrap();
        let gptq = build_gptq_triplet(&dev, DType::BF16, 4, k, n, g);
        let gptq_qz = gptq.qzeros.as_ref().unwrap();

        let iters = 20;
        let time = |f: &dyn Fn() -> Tensor| -> f64 {
            let t = Instant::now();
            let mut sink = Vec::with_capacity(iters);
            for _ in 0..iters {
                sink.push(f());
            }
            sink.last().unwrap().to_device(&Device::Cpu).unwrap();
            t.elapsed().as_secs_f64() / iters as f64
        };
        let staged_w4 =
            || mpp_quant_matmul(&x, &awq.qweight, awq_qz, &awq.scales, 4, PackDim::Out).unwrap();
        let dequant_w4 = || {
            let w = dequantize_w4(&awq.qweight, awq_qz, &awq.scales).unwrap();
            mpp_matmul(&x, &w).unwrap()
        };
        let staged_gptq =
            || mpp_quant_matmul(&x, &gptq.qweight, gptq_qz, &gptq.scales, 4, PackDim::In).unwrap();
        let dequant_gptq = || {
            let w = dequantize_gptq_packed(&gptq.qweight, gptq_qz, &gptq.scales, 4).unwrap();
            mpp_matmul(&x, &w).unwrap()
        };
        for _ in 0..3 {
            staged_w4().to_device(&Device::Cpu).unwrap();
            dequant_w4().to_device(&Device::Cpu).unwrap();
            staged_gptq().to_device(&Device::Cpu).unwrap();
            dequant_gptq().to_device(&Device::Cpu).unwrap();
        }
        let t_s4 = time(&staged_w4).min(time(&staged_w4));
        let t_d4 = time(&dequant_w4).min(time(&dequant_w4));
        let t_sg = time(&staged_gptq).min(time(&staged_gptq));
        let t_dg = time(&dequant_gptq).min(time(&dequant_gptq));
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let tf = |t: f64| flops / t / 1e12;
        println!(
            "[{m}x{k}x{n} g{g}] w4: staged {:8.1} us ({:5.2} TF) vs dequant+mpp {:8.1} us ({:5.2} TF, staged {:.2}x)",
            t_s4 * 1e6,
            tf(t_s4),
            t_d4 * 1e6,
            tf(t_d4),
            t_d4 / t_s4
        );
        println!(
            "[{m}x{k}x{n} g{g}] gptq4: staged {:8.1} us ({:5.2} TF) vs dequant+mpp {:8.1} us ({:5.2} TF, staged {:.2}x)",
            t_sg * 1e6,
            tf(t_sg),
            t_dg * 1e6,
            tf(t_dg),
            t_dg / t_sg
        );
    }

    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn mpp_gemm_perf_probe() {
        let Some(dev) = metal_device_or_skip() else {
            return;
        };
        if !mpp_available(&dev) {
            eprintln!("skipping: TensorOps GEMM unavailable on this machine");
            return;
        }
        let mk = |rows: usize, cols: usize, seed: usize| -> Tensor {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| (((i + seed) % 17) as f32 - 8.0) * 0.03)
                .collect();
            Tensor::from_vec(v, (rows, cols), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        for (m, k, n) in [
            (64usize, 2560usize, 9728usize),
            (256, 2560, 9728),
            (1024, 2560, 9728),
            (1024, 2560, 2560),
        ] {
            let a = mk(m, k, 1);
            let w_nn = mk(k, n, 5);
            let w_nt = mk(n, k, 9);
            let w_nt_view = w_nt.t().unwrap();

            let iters = 20;
            let time = |f: &dyn Fn() -> Tensor| -> f64 {
                let t = Instant::now();
                let mut sink = Vec::with_capacity(iters);
                for _ in 0..iters {
                    sink.push(f());
                }
                sink.last().unwrap().to_device(&Device::Cpu).unwrap();
                t.elapsed().as_secs_f64() / iters as f64
            };
            let run_nn = || mpp_matmul(&a, &w_nn).unwrap();
            let run_nt = || mpp_matmul(&a, &w_nt_view).unwrap();
            let run_ref = || a.matmul(&w_nt_view).unwrap();
            for _ in 0..3 {
                run_nn().to_device(&Device::Cpu).unwrap();
                run_nt().to_device(&Device::Cpu).unwrap();
                run_ref().to_device(&Device::Cpu).unwrap();
            }
            let t_nn = time(&run_nn).min(time(&run_nn));
            let t_nt = time(&run_nt).min(time(&run_nt));
            let t_ref = time(&run_ref).min(time(&run_ref));
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let tf = |t: f64| flops / t / 1e12;
            println!(
                "[{m}x{k}x{n}] candle {:8.1} us ({:5.2} TF)   mpp-nn {:8.1} us ({:5.2} TF, {:.2}x)   mpp-nt {:8.1} us ({:5.2} TF, {:.2}x)",
                t_ref * 1e6,
                tf(t_ref),
                t_nn * 1e6,
                tf(t_nn),
                t_ref / t_nn,
                t_nt * 1e6,
                tf(t_nt),
                t_ref / t_nt
            );
        }
    }
}

/// Max batch the batched-decode gemv kernels handle (register cap); above this,
/// the mul_mm prefill kernel is already efficient. Must match GGUF_BATCH_MAX in
/// quant_kernels.metal.
pub const GGUF_BATCH_MAX: usize = 8;

/// Kernel argument block for the batched GGUF/MXFP4 gemv kernels; must match
/// `GgufBatchParams` in `quant_kernels.metal`.
#[repr(C)]
struct GgufBatchParams {
    in_features: u32,
    out_features: u32,
    m_batch: u32,
    out_f32: u32,
}

/// Elementwise F8E4M3 to F32 widening kernel behind
/// [`cast_f8e4m3_to_f32`].
struct CastF8E4M3ToF32;

impl CustomOp1 for CastF8E4M3ToF32 {
    fn name(&self) -> &'static str {
        "cast-f8e4m3-f32"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("cast-f8e4m3-f32 is Metal-only; use Tensor::to_dtype on CPU")
    }

    fn metal_fwd(&self, s: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        if s.dtype() != DType::F8E4M3 {
            candle_core::bail!(
                "cast-f8e4m3-f32: expected F8E4M3 input, got {:?}",
                s.dtype()
            );
        }
        if !l.is_contiguous() {
            candle_core::bail!("cast-f8e4m3-f32: input must be contiguous");
        }
        let n = l.shape().elem_count();
        let device = s.device();
        let output = device.new_buffer(n, DType::F32, "cast_f8e4m3_out")?;
        let pipeline = get_or_compile_quant_pipeline(device.device(), "cast_f8e4m3_f32")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(s.buffer()), l.start_offset());
        encoder.set_output_buffer(1, Some(&output), 0);
        encoder.set_bytes(2, &(n as u32));
        const TG: usize = 256;
        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(TG),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: TG,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), n, DType::F32),
            l.shape().clone(),
        ))
    }
}

/// Widens an F8E4M3 tensor to F32.
///
/// candle 0.11's Metal backend stores F8E4M3 but ships no cast kernels for
/// it, so `Tensor::to_dtype` fails (contiguous) or miscomputes (strided);
/// this runs a dedicated elementwise kernel instead. The CPU path defers to
/// candle's native cast.
///
/// ## Errors
/// Fails if the tensor is not F8E4M3 or the kernel dispatch fails.
pub fn cast_f8e4m3_to_f32(t: &Tensor) -> Result<Tensor> {
    if !t.device().is_metal() {
        return t.to_dtype(DType::F32);
    }
    let t = t.contiguous()?;
    t.apply_op1_no_bwd(&CastF8E4M3ToF32)
}

/// Block-scaled F8E4M3 to BF16 dequant kernel behind
/// [`f8_block_dequant_bf16`].
struct F8BlockDequantBf16;

impl CustomOp2 for F8BlockDequantBf16 {
    fn name(&self) -> &'static str {
        "f8-block-dequant-bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("f8-block-dequant-bf16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        w: &MetalStorage,
        w_l: &Layout,
        sc: &MetalStorage,
        sc_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if w.dtype() != DType::U8 || sc.dtype() != DType::F32 {
            candle_core::bail!(
                "f8-block-dequant-bf16: expected U8 bytes and F32 scales, got {:?}/{:?}",
                w.dtype(),
                sc.dtype()
            );
        }
        if !w_l.is_contiguous() || !sc_l.is_contiguous() {
            candle_core::bail!("f8-block-dequant-bf16: inputs must be contiguous");
        }
        let (rows, cols) = w_l.shape().dims2()?;
        let (s_rows, s_cols) = sc_l.shape().dims2()?;
        if s_rows == 0
            || s_cols == 0
            || !rows.is_multiple_of(s_rows)
            || !cols.is_multiple_of(s_cols)
        {
            candle_core::bail!(
                "f8-block-dequant-bf16: scale grid [{s_rows}, {s_cols}] does not tile weight [{rows}, {cols}]"
            );
        }
        let n = rows * cols;
        let device = w.device();
        let output = device.new_buffer(n, DType::BF16, "f8_block_dequant_out")?;
        let pipeline = get_or_compile_quant_pipeline(device.device(), "f8_block_dequant_bf16")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(w.buffer()), w_l.start_offset());
        encoder.set_input_buffer(
            1,
            Some(sc.buffer()),
            sc_l.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_output_buffer(2, Some(&output), 0);
        encoder.set_bytes(3, &(cols as u32));
        encoder.set_bytes(4, &(n as u32));
        encoder.set_bytes(5, &((rows / s_rows) as u32));
        encoder.set_bytes(6, &((cols / s_cols) as u32));
        encoder.set_bytes(7, &(s_cols as u32));
        const TG: usize = 256;
        encoder.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(TG),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: TG,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), n, DType::BF16),
            w_l.shape().clone(),
        ))
    }
}

/// Kernel argument block for the F8 gemv kernels; must match `F8GemvParams`
/// in `quant_kernels.metal`.
#[repr(C)]
struct F8GemvParams {
    in_features: u32,
    out_features: u32,
    k_splits: u32,
    chunk: u32,
    block_r: u32,
    block_c: u32,
    s_cols: u32,
    m: u32,
}

/// Native F8E4M3 GEMV op behind [`f8_gemv`]; carries the weight bytes and
/// scale grid as fields since `CustomOp1` only threads the activation
/// through.
struct F8Gemv {
    bytes: Tensor,
    scales: Tensor,
    in_features: usize,
    out_features: usize,
}

impl CustomOp1 for F8Gemv {
    fn name(&self) -> &'static str {
        "f8-gemv"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("f8-gemv is Metal-only")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("f8-gemv: x must be BF16, got {:?}", x.dtype());
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("f8-gemv: x must be contiguous");
        }
        let (m, k) = x_l.shape().dims2()?;
        if k != self.in_features || m == 0 || m > 8 {
            candle_core::bail!(
                "f8-gemv: x shape {:?} incompatible with in_features {} (m must be 1..=8)",
                x_l.dims(),
                self.in_features
            );
        }
        let (rows, cols) = self.bytes.shape().dims2()?;
        let (s_rows, s_cols) = self.scales.shape().dims2()?;
        if rows != self.out_features
            || cols != self.in_features
            || s_rows == 0
            || s_cols == 0
            || !rows.is_multiple_of(s_rows)
            || !cols.is_multiple_of(s_cols)
        {
            candle_core::bail!(
                "f8-gemv: weight [{rows}, {cols}] / scales [{s_rows}, {s_cols}] mismatch"
            );
        }

        let chunk = self.in_features.div_ceil(QDET_S);
        let params = F8GemvParams {
            in_features: self.in_features as u32,
            out_features: self.out_features as u32,
            k_splits: self.in_features.div_ceil(chunk) as u32,
            chunk: chunk as u32,
            block_r: (rows / s_rows) as u32,
            block_c: (cols / s_cols) as u32,
            s_cols: s_cols as u32,
            m: m as u32,
        };

        let device = x.device();
        let n_out = m * self.out_features;
        let output = device.new_buffer(n_out, DType::BF16, "f8_gemv_out")?;
        let w_sl = self.bytes.storage_and_layout();
        let sc_sl = self.scales.storage_and_layout();
        let w_buf = match &*w_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("f8-gemv: weight bytes must be Metal-resident"),
        };
        let sc_buf = match &*sc_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("f8-gemv: scales must be Metal-resident"),
        };
        let kernel_name = if m == 1 {
            "f8_gemv_bf16"
        } else {
            "f8_gemv_batch_bf16"
        };
        let pipeline = get_or_compile_quant_pipeline(device.device(), kernel_name)?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(w_buf), w_sl.1.start_offset());
        encoder.set_input_buffer(2, Some(sc_buf), sc_sl.1.start_offset() * 4);
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: self.out_features.div_ceil(QDET_TGW),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: QDET_TGW,
                height: QDET_S,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), n_out, DType::BF16),
            Shape::from_dims(&[m, self.out_features]),
        ))
    }
}

/// Matrix-vector product over a block-scaled F8E4M3 weight, without
/// materializing the BF16 weight tensor.
///
/// `x` is `[m, in_features]` BF16 with `1 <= m <= 8`; `bytes` the raw F8
/// weight `[out, in]`; `scales` its F32 block grid. Every weight value
/// replays the resident dequantization chain bit-for-bit before the F32
/// multiply-accumulate; the fixed-order threadgroup reduction makes the
/// result bitwise deterministic. Larger `m` belongs on the
/// dequantize-then-matmul path.
///
/// ## Errors
/// Fails off-Metal or on shape, dtype, or contiguity mismatches.
pub fn f8_gemv(x: &Tensor, bytes: &Tensor, scales: &Tensor) -> Result<Tensor> {
    let (out_features, in_features) = bytes.shape().dims2()?;
    x.apply_op1_no_bwd(&F8Gemv {
        bytes: bytes.clone(),
        scales: scales.clone(),
        in_features,
        out_features,
    })
}

/// Dequantizes a block-scaled F8E4M3 weight straight to BF16 on the device.
///
/// `bytes` holds the raw F8 encodings as a U8 tensor of the weight's shape;
/// `scales` is the F32 block-scale grid that tiles it. The kernel replicates
/// the resident loader's cast chain bit-for-bit (BF16 rounding before the F32
/// scale fold), so the result is byte-identical to the CPU dequantization in
/// `ModelWeights::load`.
///
/// ## Errors
/// Fails off-Metal, on non-2D inputs, or when the scale grid does not tile
/// the weight evenly.
pub fn f8_block_dequant_bf16(bytes: &Tensor, scales: &Tensor) -> Result<Tensor> {
    bytes.apply_op2_no_bwd(scales, &F8BlockDequantBf16)
}

/// M rows per GGUF/MXFP4 mul_mm output tile; must match the kernel.
const GGUF_MM_BM: usize = 16;

/// N columns per GGUF/MXFP4 mul_mm output tile; must match the kernel.
const GGUF_MM_BN: usize = 16;

/// Kernel argument block for the GGUF/MXFP4 mul_mm kernels; must match
/// `GgufMatmulParams` in `quant_kernels.metal`.
#[repr(C)]
struct GgufMatmulParams {
    m_total: u32,
    n_total: u32,
    k_total: u32,
}

/// MXFP4 decode matmul (GPT-OSS experts): batched gemv over packed FP4
/// blocks (16 bytes per 32 values) and E8M0 scales, for `m` up to
/// [`GGUF_BATCH_MAX`].
struct Mxfp4Matmul {
    x: Tensor,
    blocks: Tensor,
    scales: Tensor,
    k: usize,
    n: usize,
    m: usize,
}

impl InplaceOp1 for Mxfp4Matmul {
    fn name(&self) -> &'static str {
        "mxfp4-matmul"
    }

    fn cpu_fwd(&self, _s: &mut CpuStorage, _l: &Layout) -> Result<()> {
        candle_core::bail!("Mxfp4Matmul: Metal-only path")
    }

    fn metal_fwd(&self, out: &mut MetalStorage, out_l: &Layout) -> Result<()> {
        const BLOCK: usize = 32;
        if out.dtype() != DType::BF16 || self.x.dtype() != DType::BF16 {
            candle_core::bail!(
                "Mxfp4Matmul: x/out must be BF16, got {:?}/{:?}",
                self.x.dtype(),
                out.dtype()
            );
        }
        if self.blocks.dtype() != DType::U8 || self.scales.dtype() != DType::U8 {
            candle_core::bail!("Mxfp4Matmul: blocks/scales must be U8");
        }
        if !self.k.is_multiple_of(BLOCK) {
            candle_core::bail!("Mxfp4Matmul: K {} must be a multiple of {BLOCK}", self.k);
        }
        if !(1..=GGUF_BATCH_MAX).contains(&self.m) {
            candle_core::bail!("Mxfp4Matmul: m {} out of [1, {GGUF_BATCH_MAX}]", self.m);
        }
        let nb = self.k / BLOCK;
        if self.blocks.elem_count() != self.n * nb * 16 || self.scales.elem_count() != self.n * nb {
            candle_core::bail!(
                "Mxfp4Matmul: blocks {} / scales {} elements don't match [{}, {}]",
                self.blocks.elem_count(),
                self.scales.elem_count(),
                self.n,
                self.k
            );
        }

        let x_sl = self.x.storage_and_layout();
        let x_l = x_sl.1;
        if !x_l.is_contiguous() {
            candle_core::bail!("Mxfp4Matmul: x must be contiguous");
        }
        if x_l.dims() != [self.m, self.k] {
            candle_core::bail!(
                "Mxfp4Matmul: x shape {:?} != [{}, {}]",
                x_l.dims(),
                self.m,
                self.k
            );
        }
        if out_l.dims() != [self.m, self.n] {
            candle_core::bail!(
                "Mxfp4Matmul: output shape {:?} != [{}, {}]",
                out_l.dims(),
                self.m,
                self.n
            );
        }

        let params = GgufBatchParams {
            in_features: self.k as u32,
            out_features: self.n as u32,
            m_batch: self.m as u32,
            out_f32: 0,
        };

        let device = out.device();
        let x_buf = match &*x_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("Mxfp4Matmul: x must be Metal-resident"),
        };
        let b_sl = self.blocks.storage_and_layout();
        let b_buf = match &*b_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("Mxfp4Matmul: blocks must be Metal-resident"),
        };
        let s_sl = self.scales.storage_and_layout();
        let s_buf = match &*s_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("Mxfp4Matmul: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), "mxfp4_gemv_batch_bf16")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x_buf), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(b_buf), b_sl.1.start_offset());
        encoder.set_input_buffer(2, Some(s_buf), s_sl.1.start_offset());
        encoder.set_output_buffer(3, Some(out.buffer()), out_l.start_offset() * 2);
        encoder.set_bytes(4, &params);

        // 2 simdgroups x GGUF_N_DST(4) rows per TG, must match the kernel.
        encoder.dispatch_thread_groups(
            MTLSize {
                width: self.n.div_ceil(8),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );

        Ok(())
    }
}

/// Tiled MXFP4 prefill matmul for `M` beyond the gemv range, sharing the
/// GGUF mul_mm tile geometry.
struct Mxfp4MulMM {
    blocks: Tensor,
    scales: Tensor,
    k: usize,
    n: usize,
}

impl CustomOp1 for Mxfp4MulMM {
    fn name(&self) -> &'static str {
        "mxfp4-mul-mm"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Mxfp4MulMM: Metal-only path")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_l: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("Mxfp4MulMM: x must be BF16, got {:?}", x.dtype());
        }
        if !x_l.is_contiguous() {
            candle_core::bail!("Mxfp4MulMM: x must be contiguous");
        }
        let x_dims = x_l.dims();
        if x_dims.len() != 2 || x_dims[1] != self.k {
            candle_core::bail!("Mxfp4MulMM: x shape {:?} != [M, {}]", x_dims, self.k);
        }
        let m = x_dims[0];

        let params = GgufMatmulParams {
            m_total: m as u32,
            n_total: self.n as u32,
            k_total: self.k as u32,
        };

        let device = x.device();
        let out_elems = m * self.n;
        let output = device.new_buffer(out_elems, DType::BF16, "mxfp4-mul-mm")?;

        let x_buf = x.buffer();
        let b_sl = self.blocks.storage_and_layout();
        let b_buf = match &*b_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("Mxfp4MulMM: blocks must be Metal-resident"),
        };
        let s_sl = self.scales.storage_and_layout();
        let s_buf = match &*s_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("Mxfp4MulMM: scales must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), "mxfp4_mul_mm_bf16")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(x_buf), x_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(b_buf), b_sl.1.start_offset());
        encoder.set_input_buffer(2, Some(s_buf), s_sl.1.start_offset());
        encoder.set_output_buffer(3, Some(&*output), 0);
        encoder.set_bytes(4, &params);

        encoder.dispatch_thread_groups(
            MTLSize {
                width: self.n.div_ceil(GGUF_MM_BN),
                height: m.div_ceil(GGUF_MM_BM),
                depth: 1,
            },
            MTLSize {
                width: GGUF_MM_BN,
                height: GGUF_MM_BM,
                depth: 1,
            },
        );

        let storage = MetalStorage::new(output, device.clone(), out_elems, DType::BF16);
        Ok((storage, Shape::from(vec![m, self.n])))
    }
}

/// MXFP4 matmul for x `[m, k]`, the kernel following the phase of the forward
/// as the other quantized paths do (see [`crate::common::phase`]): a decode
/// step of up to [`GGUF_BATCH_MAX`] rows takes the batched gemv, a prefill
/// the tiled mul_mm whatever its row count, so the tokens an expert sees
/// get the same bits cold, behind a cached prefix and beside other prompts;
/// outside the engine the row count alone decides.
///
/// ## Errors
/// Fails off-Metal, on non-BF16 `x`, when `k` is not a multiple of 32, or on
/// block/scale byte-count mismatches.
pub fn mxfp4_matmul(
    x: &Tensor,
    blocks: &Tensor,
    scales: &Tensor,
    k: usize,
    n: usize,
) -> Result<Tensor> {
    let m = x.dim(0)?;
    let prefill = crate::common::phase::current() == Some(crate::common::phase::Phase::Prefill);
    if m <= GGUF_BATCH_MAX && !prefill {
        let out = Tensor::zeros((m, n), DType::BF16, x.device())?;
        out.inplace_op1(&Mxfp4Matmul {
            x: x.clone(),
            blocks: blocks.clone(),
            scales: scales.clone(),
            k,
            n,
            m,
        })?;
        return Ok(out);
    }
    x.apply_op1(Mxfp4MulMM {
        blocks: blocks.clone(),
        scales: scales.clone(),
        k,
        n,
    })
}

/// Kernel argument block for the sink-SDPA decode kernel; must match
/// `SdpaSinkParams` in `quant_kernels.metal`.
#[repr(C)]
struct SdpaSinkParams {
    n_heads: u32,
    n_kv_heads: u32,
    kv_len: u32,
    head_dim: u32,
    scale: f32,
}

/// Decode SDPA with a per-head attention-sink logit (GPT-OSS): one
/// 32-thread threadgroup per query head.
struct SdpaVectorSink {
    sinks: Tensor,
    scale: f32,
}

impl CustomOp3 for SdpaVectorSink {
    fn name(&self) -> &'static str {
        "sdpa-vector-sink"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("SdpaVectorSink: Metal-only path")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        k: &MetalStorage,
        k_l: &Layout,
        v: &MetalStorage,
        v_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if q.dtype() != DType::BF16 || k.dtype() != DType::BF16 || v.dtype() != DType::BF16 {
            candle_core::bail!("SdpaVectorSink: q/k/v must be BF16");
        }
        if !q_l.is_contiguous() || !k_l.is_contiguous() || !v_l.is_contiguous() {
            candle_core::bail!("SdpaVectorSink: q/k/v must be contiguous");
        }
        let qd = q_l.dims();
        let kd = k_l.dims();
        let vd = v_l.dims();
        if qd.len() != 4 || qd[0] != 1 || qd[2] != 1 {
            candle_core::bail!("SdpaVectorSink: q shape {qd:?} != [1, H, 1, D]");
        }
        let (h, d) = (qd[1], qd[3]);
        if kd != vd || kd.len() != 4 || kd[0] != 1 || kd[3] != d {
            candle_core::bail!("SdpaVectorSink: k/v shape {kd:?} incompatible with q {qd:?}");
        }
        let (kvh, kv_len) = (kd[1], kd[2]);
        if kvh == 0 || !h.is_multiple_of(kvh) {
            candle_core::bail!("SdpaVectorSink: n_heads {h} not divisible by kv heads {kvh}");
        }
        if d > 128 {
            candle_core::bail!("SdpaVectorSink: head_dim {d} > 128");
        }
        if self.sinks.elem_count() != h || self.sinks.dtype() != DType::BF16 {
            candle_core::bail!(
                "SdpaVectorSink: sinks must be BF16 with {h} elements, got {} {:?}",
                self.sinks.elem_count(),
                self.sinks.dtype()
            );
        }

        let params = SdpaSinkParams {
            n_heads: h as u32,
            n_kv_heads: kvh as u32,
            kv_len: kv_len as u32,
            head_dim: d as u32,
            scale: self.scale,
        };

        let device = q.device();
        let out_elems = h * d;
        let output = device.new_buffer(out_elems, DType::BF16, "sdpa-vector-sink")?;

        let s_sl = self.sinks.storage_and_layout();
        let s_buf = match &*s_sl.0 {
            candle_core::Storage::Metal(ms) => ms.buffer(),
            _ => candle_core::bail!("SdpaVectorSink: sinks must be Metal-resident"),
        };

        let pipeline = get_or_compile_quant_pipeline(device.device(), "sdpa_vector_sink_bf16")?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(q.buffer()), q_l.start_offset() * 2);
        encoder.set_input_buffer(1, Some(k.buffer()), k_l.start_offset() * 2);
        encoder.set_input_buffer(2, Some(v.buffer()), v_l.start_offset() * 2);
        encoder.set_input_buffer(3, Some(s_buf), s_sl.1.start_offset() * 2);
        encoder.set_output_buffer(4, Some(&*output), 0);
        encoder.set_bytes(5, &params);

        encoder.dispatch_thread_groups(
            MTLSize {
                width: h,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        let storage = MetalStorage::new(output, device.clone(), out_elems, DType::BF16);
        Ok((storage, Shape::from(vec![1, h, 1, d])))
    }
}

/// Decode attention (q_len = 1) with a per-head sink logit in the softmax
/// denominator.
///
/// K/V are the unrepeated per-kv-head tensors (GQA handled in kernel).
/// Shapes: q `[1, H, 1, D]`, k/v `[1, KVH, L, D]`, sinks `H` elements.
///
/// ## Errors
/// Fails off-Metal, on non-BF16 inputs, a head dim above 128, or shape
/// mismatches.
pub fn sdpa_vector_sink(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    scale: f32,
) -> Result<Tensor> {
    q.apply_op3_no_bwd(
        k,
        v,
        &SdpaVectorSink {
            sinks: sinks.clone(),
            scale,
        },
    )
}

#[cfg(all(test, feature = "metal"))]
mod quantized_matmul_floor {
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::{Device, Module, Tensor};

    /// Contract: the staged TensorOps GEMM reads a GGUF weight of any block
    /// type through the buffer candle keeps it in and answers what candle
    /// answers from that same buffer, by two independent routes.
    ///
    /// The first reference is candle's quantized matmul, which unpacks the
    /// blocks in its own kernel; the second is candle's dequantisation to F32
    /// followed by a dense matmul, which shares no code with the first. A
    /// stager that misread a bit would have to agree with both by accident.
    /// The weight is built the way the loader builds it, so one buffer has two
    /// readers, and the shapes leave partial tiles at both edges and a batch
    /// taller than the tile.
    #[test]
    fn the_staged_gemm_matches_candle_on_a_shared_buffer() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        // The production path asks the same question before routing anything
        // here; a GPU without the TensorOps library takes candle's path.
        if !matches!(&dev, Device::Metal(md) if crate::common::metal_ops::mpp_gemm_available(md.device()))
        {
            eprintln!("TensorOps library unavailable on this GPU, skipping");
            return;
        }
        // A batch taller than the tile height catches a grid that stops short.
        let shapes = [
            (256usize, 512usize, 64usize),
            (200, 768, 37),
            (192, 512, 300),
        ];
        let dtypes = [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ];
        for (dtype, (n, k, m)) in dtypes
            .iter()
            .flat_map(|d| shapes.iter().map(move |s| (*d, *s)))
        {
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
                .collect();
            let w32 = Tensor::from_vec(w, (n, k), &dev).unwrap();
            let bytes = QTensor::quantize(&w32, dtype)
                .unwrap()
                .data()
                .unwrap()
                .into_owned();
            let (qt, staged) =
                crate::common::gguf_weights::qtensor_with_staged(dtype, &bytes, vec![n, k], &dev)
                    .unwrap();
            let staged = staged.expect("a weight with whole-block rows is stageable");

            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let x32 = Tensor::from_vec(x, (m, k), &dev).unwrap();
            let x_bf = x32.to_dtype(candle_core::DType::BF16).unwrap();

            let dense: Vec<f32> = x32
                .matmul(&qt.dequantize(&dev).unwrap().t().unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let atteso: Vec<f32> = QMatMul::from_arc(std::sync::Arc::new(qt))
                .unwrap()
                .forward(&x32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let ottenuto: Vec<f32> = crate::common::metal_ops::mpp_staged_matmul(&x_bf, &staged)
                .unwrap()
                .to_dtype(candle_core::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            assert_eq!(
                ottenuto.len(),
                atteso.len(),
                "{dtype:?} {n}x{k} m={m}: shape"
            );
            let peak = atteso
                .iter()
                .fold(0f32, |a: f32, &b: &f32| a.max(b.abs()))
                .max(1e-6);
            let worst = ottenuto
                .iter()
                .zip(atteso.iter())
                .fold(0f32, |a: f32, (&x, &y): (&f32, &f32)| a.max((x - y).abs()));
            assert!(
                worst / peak < 0.02,
                "{dtype:?} {n}x{k} m={m}: relative error {} against candle",
                worst / peak
            );
            let worst_dense = ottenuto
                .iter()
                .zip(dense.iter())
                .fold(0f32, |a: f32, (&x, &y): (&f32, &f32)| a.max((x - y).abs()));
            assert!(
                worst_dense / peak < 0.02,
                "{dtype:?} {n}x{k} m={m}: relative error {} against the dequantised weight",
                worst_dense / peak
            );
            eprintln!(
                "parity {dtype:?} {n}x{k} m={m}: {:.5} vs qmatmul, {:.5} vs dequantised",
                worst / peak,
                worst_dense / peak
            );
        }
    }

    /// Where the staged GEMM overtakes candle's quantized matmul, on the shapes
    /// the reference checkpoint actually runs and for both block types.
    ///
    /// Candle is timed the way production calls it, from BF16 activations
    /// through the F32 copy `QLinear` makes; the staged kernel is timed on the
    /// BF16 activations directly. The crossover this prints is what the
    /// threshold in [`maybe_staged_quant_matmul`] should be set from.
    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn staged_quant_crossover_probe() {
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let shapes = [
            ("ffn gate/up", 15360usize, 3840usize),
            ("ffn down", 3840, 15360),
            ("q sliding", 4096, 3840),
            ("q global", 8192, 3840),
            ("k/v sliding", 2048, 3840),
            ("k global", 512, 3840),
            ("o sliding", 3840, 4096),
            ("o global", 3840, 8192),
        ];
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K] {
            for (label, n, k) in shapes {
                let w: Vec<f32> = (0..n * k)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
                    .collect();
                let w32 = Tensor::from_vec(w, (n, k), &dev).unwrap();
                let bytes = QTensor::quantize(&w32, dtype)
                    .unwrap()
                    .data()
                    .unwrap()
                    .into_owned();
                drop(w32);
                let (qt, staged) = crate::common::gguf_weights::qtensor_with_staged(
                    dtype,
                    &bytes,
                    vec![n, k],
                    &dev,
                )
                .unwrap();
                let staged = staged.unwrap();
                let candle = QMatMul::from_arc(std::sync::Arc::new(qt)).unwrap();
                let mut crossover = None;
                for m in [1usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
                    let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
                    let x_bf = Tensor::from_vec(x, (m, k), &dev)
                        .unwrap()
                        .to_dtype(candle_core::DType::BF16)
                        .unwrap();
                    let run_candle = || {
                        candle
                            .forward(&x_bf.to_dtype(candle_core::DType::F32).unwrap())
                            .unwrap()
                    };
                    let run_staged =
                        || crate::common::metal_ops::mpp_staged_matmul(&x_bf, &staged).unwrap();
                    let time = |f: &dyn Fn() -> Tensor| -> f64 {
                        for _ in 0..3 {
                            f().to_device(&Device::Cpu).unwrap();
                        }
                        let iters = 10;
                        let t = Instant::now();
                        let mut sink = Vec::with_capacity(iters);
                        for _ in 0..iters {
                            sink.push(f());
                        }
                        sink.last().unwrap().to_device(&Device::Cpu).unwrap();
                        t.elapsed().as_secs_f64() / iters as f64
                    };
                    let t_c = time(&run_candle).min(time(&run_candle));
                    let t_s = time(&run_staged).min(time(&run_staged));
                    if crossover.is_none() && t_s < t_c {
                        crossover = Some(m);
                    }
                    let flops = 2.0 * m as f64 * n as f64 * k as f64;
                    println!(
                        "{dtype:?} {label:12} m={m:5}  candle {:8.1} us ({:5.2} TF)  staged {:8.1} us ({:5.2} TF)  {:.2}x",
                        t_c * 1e6,
                        flops / t_c / 1e12,
                        t_s * 1e6,
                        flops / t_s / 1e12,
                        t_c / t_s
                    );
                }
                println!(
                    "{dtype:?} {label:12} staged overtakes candle from m={}",
                    crossover.map_or("never".to_string(), |m| m.to_string())
                );
            }
        }
    }

    /// How fast candle's quantized matvec reads a weight at a single token,
    /// against a dense BF16 matvec of the same shape.
    ///
    /// The number to hold both against is the machine's own read rate, and
    /// that has to be measured with a kernel of one's own, on random bytes,
    /// with an explicit wait: a buffer of zeros is served from zero pages, a
    /// buffer of one repeated value compresses, and a timing that syncs on a
    /// scalar result can miss work still queued. Measured that way on the M5
    /// this was written on, a flat stream reads at 120 GB/s, and the
    /// quantized matvec below sits at two thirds to nine tenths of it; a
    /// matvec of this crate's own reached the same rate on the wide shape and
    /// no more on the narrow one, and lost two percent of decode end to end,
    /// so it was not kept.
    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn quantized_matvec_bandwidth_probe() {
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let time = |f: &dyn Fn() -> Tensor| -> f64 {
            for _ in 0..5 {
                f().to_device(&Device::Cpu).unwrap();
            }
            let iters = 50;
            let t = Instant::now();
            let mut sink = Vec::with_capacity(iters);
            for _ in 0..iters {
                sink.push(f());
            }
            sink.last().unwrap().to_device(&Device::Cpu).unwrap();
            t.elapsed().as_secs_f64() / iters as f64
        };
        let riempi = |rows: usize, cols: usize| -> Tensor {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
                .collect();
            Tensor::from_vec(v, (rows, cols), &dev).unwrap()
        };
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K] {
            for (label, n, k) in [
                ("ffn gate/up", 15360usize, 3840usize),
                ("ffn down", 3840, 15360),
            ] {
                let w32 = riempi(n, k);
                let bytes = QTensor::quantize(&w32, dtype)
                    .unwrap()
                    .data()
                    .unwrap()
                    .into_owned();
                let peso_byte = bytes.len();
                let (qt, _) = crate::common::gguf_weights::qtensor_with_staged(
                    dtype,
                    &bytes,
                    vec![n, k],
                    &dev,
                )
                .unwrap();
                let candle = QMatMul::from_arc(std::sync::Arc::new(qt)).unwrap();
                let x_bf = riempi(1, k).to_dtype(candle_core::DType::BF16).unwrap();
                let x32 = x_bf.to_dtype(candle_core::DType::F32).unwrap();
                let t_mv = time(&|| candle.forward(&x32).unwrap());
                let w_bf = w32
                    .t()
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .to_dtype(candle_core::DType::BF16)
                    .unwrap();
                let t_dense = time(&|| x_bf.matmul(&w_bf).unwrap());
                let gb = |b: usize, t: f64| b as f64 / t / 1e9;
                println!(
                    "{dtype:?} {label:12} | matvec quantizzato {:7.1} us = {:5.1} GB/s | denso BF16 {:7.1} us = {:5.1} GB/s",
                    t_mv * 1e6,
                    gb(peso_byte, t_mv),
                    t_dense * 1e6,
                    gb(n * k * 2, t_dense),
                );
            }
        }
    }

    /// The staged GEMM at the prefill chunk the pacer settles on, on the
    /// feed-forward shapes, for both block types: the number the tile
    /// constants in `mpp_gemm.metal` are tuned against.
    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn staged_gemm_at_the_chunk_probe() {
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let m = 1024usize;
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            for (label, n, k) in [
                ("ffn gate/up", 15360usize, 3840usize),
                ("ffn down", 3840, 15360),
            ] {
                let w: Vec<f32> = (0..n * k)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
                    .collect();
                let w32 = Tensor::from_vec(w, (n, k), &dev).unwrap();
                let bytes = QTensor::quantize(&w32, dtype)
                    .unwrap()
                    .data()
                    .unwrap()
                    .into_owned();
                drop(w32);
                let staged = crate::common::gguf_weights::qtensor_with_staged(
                    dtype,
                    &bytes,
                    vec![n, k],
                    &dev,
                )
                .unwrap()
                .1
                .unwrap();
                let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
                let x_bf = Tensor::from_vec(x, (m, k), &dev)
                    .unwrap()
                    .to_dtype(candle_core::DType::BF16)
                    .unwrap();
                let run = || crate::common::metal_ops::mpp_staged_matmul(&x_bf, &staged).unwrap();
                for _ in 0..3 {
                    run().to_device(&Device::Cpu).unwrap();
                }
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let iters = 10;
                    let t = Instant::now();
                    let mut sink = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        sink.push(run());
                    }
                    sink.last().unwrap().to_device(&Device::Cpu).unwrap();
                    best = best.min(t.elapsed().as_secs_f64() / iters as f64);
                }
                let flops = 2.0 * m as f64 * n as f64 * k as f64;
                println!(
                    "{dtype:?} {label:12} m={m}: {:8.1} us = {:5.2} TFLOPS",
                    best * 1e6,
                    flops / best / 1e12
                );
            }
        }
    }

    /// The global layers of Gemma 4 at the shape a prompt gives them: sixteen
    /// query heads over one key-value head of 512, a chunk of 1024 queries on
    /// top of a prefix, through the fused kernel and through the path the
    /// model took before it existed, scores materialised and softmaxed.
    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn wide_head_attention_probe() {
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (h, h_kv, d, t_q, prefix) = (16usize, 1usize, 512usize, 1024usize, 634usize);
        let t_kv = t_q + prefix;
        let mk = |dims: (usize, usize, usize, usize), salt: usize| -> Tensor {
            let n = dims.0 * dims.1 * dims.2 * dims.3;
            let v: Vec<f32> = (0..n)
                .map(|i| (((i + salt) % 19) as f32 - 9.0) * 0.05)
                .collect();
            Tensor::from_vec(v, dims, &dev)
                .unwrap()
                .to_dtype(candle_core::DType::BF16)
                .unwrap()
        };
        let q = mk((1, h, t_q, d), 1);
        let k = mk((1, h_kv, t_kv, d), 7);
        let v = mk((1, h_kv, t_kv, d), 13);
        let scale = 1.0 / (d as f32).sqrt();
        let time = |f: &dyn Fn() -> Tensor| -> f64 {
            for _ in 0..3 {
                f().to_device(&Device::Cpu).unwrap();
            }
            let iters = 10;
            let t = Instant::now();
            let mut sink = Vec::with_capacity(iters);
            for _ in 0..iters {
                sink.push(f());
            }
            sink.last().unwrap().to_device(&Device::Cpu).unwrap();
            t.elapsed().as_secs_f64() / iters as f64
        };
        let fused = || {
            crate::common::metal_ops::flash_attention_metal_prefill(
                &q,
                &k,
                &v,
                crate::common::metal_ops::FlashAttnCall {
                    scale,
                    softcap: None,
                    prefix_len: prefix,
                    window: 0,
                    sinks: None,
                },
            )
            .unwrap()
        };
        let naive = || {
            let kx = k.repeat((1, h, 1, 1)).unwrap();
            let vx = v.repeat((1, h, 1, 1)).unwrap();
            let s = (q
                .matmul(&kx.transpose(2, 3).unwrap().contiguous().unwrap())
                .unwrap()
                * scale as f64)
                .unwrap();
            let mask = crate::common::mask::causal_mask_prefixed(t_q, t_kv, &dev)
                .unwrap()
                .to_dtype(s.dtype())
                .unwrap();
            let s = s.broadcast_add(&mask).unwrap();
            let p = crate::common::linear::softmax_last_dim(&s).unwrap();
            p.matmul(&vx).unwrap()
        };
        let a = fused()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = naive()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let peak = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
        let worst = a
            .iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        let t_f = time(&fused);
        let t_n = time(&naive);
        println!(
            "testa 512, h={h} h_kv={h_kv} t_q={t_q} prefix={prefix}: fuso {:7.2} ms | percorso generico {:7.2} ms | {:.2}x | scarto relativo {:.4}",
            t_f * 1e3,
            t_n * 1e3,
            t_n / t_f,
            worst / peak
        );
    }

    /// Whether the TensorOps library compiles on this device, and the
    /// compiler's message when it does not.
    ///
    /// The production path treats a library that fails to compile as absent
    /// and takes candle's, and the contracts skip; a kernel edit that broke the
    /// source would therefore show up as nothing at all. This is where the
    /// message can be read.
    #[test]
    #[ignore = "diagnostic (prints the Metal compiler's verdict)"]
    fn the_tensor_ops_library_compiles_here() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let candle_core::Device::Metal(md) = &dev else {
            return;
        };
        use objc2_foundation::NSString;
        use objc2_metal::{MTLCompileOptions, MTLDevice, MTLLanguageVersion};
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        match md.device().as_ref().newLibraryWithSource_options_error(
            &NSString::from_str(crate::common::metal_ops::MPP_GEMM_SOURCE),
            Some(&opts),
        ) {
            Ok(_) => eprintln!("the TensorOps library compiles"),
            Err(e) => panic!(
                "the TensorOps library does not compile: {}",
                e.localizedDescription()
            ),
        }
    }

    /// Contract: the quantized matmul this crate leans on stays fast enough to
    /// be worth leaning on.
    ///
    /// This crate carried its own block-quant kernels until they were measured
    /// against candle's and found eight times slower at prefill shapes, having
    /// been written when the comparison went the other way and never rechecked.
    /// The floor is a quarter of what candle measured when those kernels were
    /// removed (3.1 TFLOPS at this shape): low enough to survive a busy machine
    /// or a slower GPU, high enough that a regression of that size fails here
    /// instead of quietly costing every user four times the prompt latency.
    ///
    /// A round is eight products read back once, and the first round over the
    /// floor passes. Whatever shares the GPU only slows a round, the other
    /// Metal tests of this suite on a hosted runner included, so one round
    /// over the floor shows the kernel is fast and a kernel that regressed
    /// never gives one. A single round measured 532 GFLOPS on the CI runner
    /// beside three other Metal tests, and passed when run again.
    #[test]
    fn candle_quantized_matmul_stays_fast() {
        const FLOOR_GFLOPS: f64 = 750.0;
        const ROUNDS: usize = 16;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k, m) = (8960usize, 1536usize, 512usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let w = Tensor::from_vec(w, (n, k), &dev).unwrap();
        let qt = std::sync::Arc::new(QTensor::quantize(&w, GgmlDType::Q4K).unwrap());
        let mm = QMatMul::from_arc(qt).unwrap();
        let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
        let x = Tensor::from_vec(x, (m, k), &dev).unwrap();

        let readback = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        readback(mm.forward(&x).unwrap());

        let round = || {
            let reps = 8;
            let t0 = std::time::Instant::now();
            let mut last = None;
            for _ in 0..reps {
                last = Some(mm.forward(&x).unwrap());
            }
            readback(last.unwrap());
            let secs = t0.elapsed().as_secs_f64() / reps as f64;
            2.0 * m as f64 * n as f64 * k as f64 / secs / 1e9
        };
        let mut under = Vec::new();
        for _ in 0..ROUNDS {
            let gflops = round();
            if gflops > FLOOR_GFLOPS {
                return;
            }
            under.push(gflops);
        }
        panic!(
            "quantized matmul stayed under {FLOOR_GFLOPS:.0} GFLOPS at {n}x{k} m={m} in each of {ROUNDS} rounds: {under:.0?}"
        );
    }
}

#[cfg(all(test, feature = "metal"))]
mod decode_batch_scaling_tests {
    use super::*;
    use candle_core::Device;

    /// Contract: both MXFP4 kernels (batched gemv m<=8, tiled mul_mm above)
    /// equal the CPU reference dequant + matmul, incl. unaligned N.
    #[test]
    fn mxfp4_matmul_matches_reference() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k) = (10usize, 64usize); // N unaligned to 8-row TGs; K = 2 blocks
        let nb = k / 32;
        let blocks: Vec<u8> = (0..n * nb * 16).map(|i| (i * 37 + 11) as u8).collect();
        // E8M0 around 127 so magnitudes stay ~1.
        let scales: Vec<u8> = (0..n * nb).map(|i| 125 + (i % 5) as u8).collect();
        let w_ref = crate::common::mxfp4::dequantize_mxfp4_f32(&blocks, &scales, n, k).unwrap();
        let w_ref_t = Tensor::from_vec(w_ref, (n, k), &Device::Cpu)
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap();
        let blocks_t = Tensor::from_vec(blocks, n * nb * 16, &dev).unwrap();
        let scales_t = Tensor::from_vec(scales, n * nb, &dev).unwrap();

        for m in [1usize, 4, 8, 33] {
            let x_data: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let x = Tensor::from_vec(x_data.clone(), (m, k), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let y = mxfp4_matmul(&x, &blocks_t, &scales_t, k, n).unwrap();
            let x_cpu = Tensor::from_vec(x_data, (m, k), &Device::Cpu).unwrap();
            let y_ref = x_cpu.matmul(&w_ref_t).unwrap();

            assert_eq!(y.dims2().unwrap(), (m, n), "M={m}: shape");
            let f = y
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let r = y_ref.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(f.iter().all(|v| v.is_finite()), "M={m}: non-finite");
            let max_abs = r.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let tol = 0.06 * max_abs + 1e-2;
            let diff = f
                .iter()
                .zip(&r)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(diff < tol, "M={m}: max_abs_diff {diff} (tol {tol})");
        }
    }

    /// Contract: sdpa_vector_sink equals the scalar reference, softmax over
    /// `[scores, sink]` with the sink column dropped, including GQA head
    /// mapping and kv lengths not aligned to the 32-thread stride.
    #[test]
    fn sdpa_vector_sink_matches_reference() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (h, kvh, d, l) = (4usize, 2usize, 64usize, 37usize);
        let scale = 1.0f32 / (d as f32).sqrt();

        let mk = |n: usize, salt: u64| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let r = (i as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(salt);
                    ((r >> 33) & 0xFFFF) as f32 / 65535.0 - 0.5
                })
                .collect()
        };
        let q_data = mk(h * d, 1);
        let k_data = mk(kvh * l * d, 2);
        let v_data = mk(kvh * l * d, 3);
        let sink_data: Vec<f32> = (0..h).map(|i| (i as f32) * 0.7 - 1.0).collect();

        let to_bf16 = |data: &[f32], shape: Vec<usize>| -> Tensor {
            Tensor::from_vec(data.to_vec(), shape, &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let q = to_bf16(&q_data, vec![1, h, 1, d]);
        let k = to_bf16(&k_data, vec![1, kvh, l, d]);
        let v = to_bf16(&v_data, vec![1, kvh, l, d]);
        let sinks = to_bf16(&sink_data, vec![h]);

        let out = sdpa_vector_sink(&q, &k, &v, &sinks, scale)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // Scalar reference (f32). BF16 inputs are exactly representable after
        // the round-trip, so only accumulation order differs.
        let bf = |x: f32| f32::from_bits(x.to_bits() & 0xFFFF_0000);
        for head in 0..h {
            let kv_head = head / (h / kvh);
            let scores: Vec<f32> = (0..l)
                .map(|j| {
                    (0..d)
                        .map(|x| bf(q_data[head * d + x]) * bf(k_data[(kv_head * l + j) * d + x]))
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let sink = bf(sink_data[head]);
            let m = scores.iter().fold(sink, |a, &b| a.max(b));
            let denom: f32 = scores.iter().map(|&s| (s - m).exp()).sum::<f32>() + (sink - m).exp();
            for x in 0..d {
                let expect: f32 = (0..l)
                    .map(|j| (scores[j] - m).exp() / denom * bf(v_data[(kv_head * l + j) * d + x]))
                    .sum();
                let got = out[head * d + x];
                assert!(
                    (got - expect).abs() < 0.02,
                    "head {head} dim {x}: got {got}, expected {expect}"
                );
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod owned_weights {
    use super::*;
    use crate::common::iq_quant;
    use candle_core::{DType, Device, Tensor};

    fn f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..31).contains(&exp), "{v} is not a normal half");
        ((b >> 16) & 0x8000) as u16 | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
    }

    /// Random block bytes for an `n` by `k` weight of `kind`, with each block's
    /// scale in the range real files use so nothing overflows.
    pub(crate) fn synthetic(kind: WeightKind, n: usize, k: usize, seed: u64) -> Vec<u8> {
        let blocks = n * k / kind.block_elems();
        let bb = kind.block_bytes();
        let mut s = seed;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        };
        let mut out: Vec<u8> = (0..blocks * bb).map(|_| next()).collect();
        for b in 0..blocks {
            let d = f16_bits(0.002 + 0.03 * f32::from(next()) / 255.0);
            out[b * bb..b * bb + 2].copy_from_slice(&d.to_le_bytes());
        }
        out
    }

    /// The weight `bytes` hold, by the CPU reference.
    pub(crate) fn dense(kind: WeightKind, bytes: &[u8], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * k];
        match kind {
            WeightKind::Iq4Nl => iq_quant::dequantize_iq4_nl(bytes, &mut out),
            WeightKind::Iq4Xs => iq_quant::dequantize_iq4_xs(bytes, &mut out),
            WeightKind::Iq3S => iq_quant::dequantize_iq3_s(bytes, &mut out),
            other => panic!("{other:?} is candle's"),
        }
        out
    }

    fn worst_relative(atteso: &[f32], ottenuto: &[f32]) -> f32 {
        assert_eq!(atteso.len(), ottenuto.len());
        let peak = atteso.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
        atteso
            .iter()
            .zip(ottenuto)
            .fold(0f32, |a, (x, y)| a.max((x - y).abs()))
            / peak
    }

    fn check(dev: &Device, kind: WeightKind, bytes: &[u8], n: usize, k: usize) {
        let Device::Metal(md) = dev else {
            return;
        };
        let cpu = Device::Cpu;
        let w = Tensor::from_vec(dense(kind, bytes, n, k), (n, k), &cpu).unwrap();
        let buffer = md.new_buffer_with_data(bytes).unwrap();
        let staged = StagedWeight::of_kind(buffer, kind, &[n, k]).unwrap();
        for m in [1usize, 3, MPP_MATVEC_MAX_M, MPP_MATVEC_MAX_M + 1, 64, 200] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let x_bf = Tensor::from_vec(x, (m, k), &cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let atteso = x_bf
                .to_dtype(DType::F32)
                .unwrap()
                .matmul(&w.t().unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let ottenuto = mpp_owned_matmul(&x_bf.to_device(dev).unwrap(), &staged)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let err = worst_relative(&atteso, &ottenuto);
            assert!(
                err < 0.02,
                "{kind:?} {n}x{k} m={m}: relative error {err} against the CPU reference"
            );
        }
    }

    /// Contract: on every kind candle cannot serve, both of this crate's
    /// paths, the matvec below its row limit and the staged GEMM from there
    /// up, answer what the CPU reference decoder says the weight is, on random
    /// blocks and on blocks taken from a published file.
    ///
    /// The two decoders were written apart, one in Rust from ggml's row
    /// dequantizer and one in Metal for the kernels, so agreement between them
    /// is agreement about the format and not about a shared mistake.
    #[test]
    fn the_owned_kernels_agree_with_the_cpu_reference() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        if !matches!(&dev, Device::Metal(md) if mpp_owned_kernels_available(md.device())) {
            eprintln!("this GPU does not build the owned kernels, skipping");
            return;
        }
        for (kind, n, k) in [
            (WeightKind::Iq4Nl, 256usize, 512usize),
            (WeightKind::Iq4Nl, 200, 736),
            (WeightKind::Iq4Xs, 256, 512),
            (WeightKind::Iq4Xs, 200, 768),
            (WeightKind::Iq3S, 192, 512),
            (WeightKind::Iq3S, 130, 1280),
        ] {
            check(&dev, kind, &synthetic(kind, n, k, 7 + n as u64), n, k);
        }
        for (kind, bytes, n, k) in [
            (
                WeightKind::Iq4Xs,
                iq_quant::FIXTURE_IQ4_XS,
                16usize,
                256usize,
            ),
            (WeightKind::Iq4Nl, iq_quant::FIXTURE_IQ4_NL, 16, 32),
            (WeightKind::Iq3S, iq_quant::FIXTURE_IQ3_S, 16, 256),
        ] {
            check(&dev, kind, bytes, n, k);
        }
    }

    /// Contract: every owned kernel is deterministic: the same weight and
    /// activations give bitwise the same output on every run, through the
    /// matvec, the staged GEMM and the embedding gather alike.
    #[test]
    fn the_owned_kernels_are_deterministic() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_owned_kernels_available(md.device()) {
            return;
        }
        let (n, k) = (1024usize, 3072usize);
        for kind in [WeightKind::Iq4Xs, WeightKind::Iq4Nl, WeightKind::Iq3S] {
            let bytes = synthetic(kind, n, k, 23);
            let staged =
                StagedWeight::of_kind(md.new_buffer_with_data(&bytes).unwrap(), kind, &[n, k])
                    .unwrap();
            for m in [1usize, 3, MPP_MATVEC_MAX_M, 64, 200] {
                let x: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.07).collect();
                let x_bf = Tensor::from_vec(x, (m, k), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let first = mpp_owned_matmul(&x_bf, &staged)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for run in 1..24 {
                    let again = mpp_owned_matmul(&x_bf, &staged)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    let differing = first.iter().zip(&again).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        differing,
                        0,
                        "{kind:?} m={m}: run {run} differs from run 0 in {differing} of {} outputs",
                        first.len()
                    );
                }
            }
            let ids = Tensor::from_vec(vec![3u32, 0, 511, 3, 17, 1000], (6,), &dev).unwrap();
            let first = mpp_owned_gather(&ids, &staged)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for run in 1..8 {
                let again = mpp_owned_gather(&ids, &staged)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_eq!(first, again, "{kind:?} gather: run {run} differs");
            }
        }
    }

    /// Contract: while an owned weight lives, candle's pool never hands its
    /// buffer out again.
    ///
    /// The pool reuses any buffer whose `Arc` count is one; a handle that
    /// kept a bare `Buffer` and dropped the `Arc` left its weight to be
    /// overwritten by the next allocation of a compatible size until the
    /// next drain. Every pool buffer of this size is taken and held here, so
    /// a reusable weight buffer would have to come back.
    #[test]
    fn an_owned_weight_keeps_its_buffer_out_of_the_pool() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        let kind = WeightKind::Iq4Xs;
        let (n, k) = (64usize, 512usize);
        let bytes = synthetic(kind, n, k, 5);
        let staged =
            StagedWeight::of_kind(md.new_buffer_with_data(&bytes).unwrap(), kind, &[n, k]).unwrap();
        let weight = staged.buffer.contents() as usize;
        let handed_out: Vec<_> = (0..16)
            .map(|_| md.allocate_buffer(bytes.len()).unwrap())
            .collect();
        assert!(
            handed_out.iter().all(|b| b.contents() as usize != weight),
            "the pool handed the weight's buffer out again"
        );
        assert_eq!(staged.bytes(), bytes, "the weight reads back intact");
    }

    /// Contract: the token embedding over a table candle cannot serve hands
    /// back, for a batch of token ids in any shape, exactly the rows the CPU
    /// reference decodes, in the model's dtype, and reads the last row for an
    /// id past the table rather than memory past it.
    #[test]
    fn an_owned_table_hands_back_the_rows_the_tokens_name() {
        use crate::common::linear::Embedding;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_owned_kernels_available(md.device()) {
            return;
        }
        let (vocab, k) = (64usize, 512usize);
        for kind in [WeightKind::Iq4Xs, WeightKind::Iq4Nl, WeightKind::Iq3S] {
            let bytes = synthetic(kind, vocab, k, 19);
            let table = dense(kind, &bytes, vocab, k);
            let buffer = md.new_buffer_with_data(&bytes).unwrap();
            let staged = StagedWeight::of_kind(buffer, kind, &[vocab, k]).unwrap();
            let embedding = Embedding::Owned {
                table: staged,
                dtype: DType::F32,
            };
            let ids: [u32; 6] = [3, 0, 63, 3, 17, 1000];
            let tokens = Tensor::from_slice(&ids, (2, 3), &dev).unwrap();
            let out = embedding.forward(&tokens).unwrap();
            assert_eq!(out.dims(), [2, 3, k], "{kind:?}: shape");
            assert_eq!(out.dtype(), DType::F32, "{kind:?}: dtype");
            let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (i, id) in ids.iter().enumerate() {
                let row = (*id as usize).min(vocab - 1);
                let atteso = &table[row * k..(row + 1) * k];
                let err = worst_relative(atteso, &got[i * k..(i + 1) * k]);
                assert!(err < 0.01, "{kind:?} token {id}: relative error {err}");
            }
        }
    }

    /// How the owned matvec reads against candle's Q4_K matvec on the shapes
    /// a 27B layer has, at a single token.
    ///
    /// Both are bound by reading the weight once, so the fair number is the
    /// bytes each reads over the time it takes. Candle's is the path every
    /// other decode goes through and the floor a kind of its own must not fall
    /// far below.
    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn owned_matvec_against_candle_s_probe() {
        use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        let time = |f: &dyn Fn() -> Tensor| -> f64 {
            for _ in 0..5 {
                f().to_device(&Device::Cpu).unwrap();
            }
            let iters = 50;
            let t = Instant::now();
            let mut sink = Vec::with_capacity(iters);
            for _ in 0..iters {
                sink.push(f());
            }
            sink.last().unwrap().to_device(&Device::Cpu).unwrap();
            t.elapsed().as_secs_f64() / iters as f64
        };
        for (n, k) in [(5120usize, 5120usize), (5120, 17408), (17408, 5120)] {
            for kind in [WeightKind::Iq4Xs, WeightKind::Iq4Nl, WeightKind::Iq3S] {
                let bytes = synthetic(kind, n, k, 11);
                let buffer = md.new_buffer_with_data(&bytes).unwrap();
                let staged = StagedWeight::of_kind(buffer, kind, &[n, k]).unwrap();
                let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
                let x_bf = Tensor::from_vec(x.clone(), (1, k), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let t_own = time(&|| mpp_owned_matmul(&x_bf, &staged).unwrap());
                println!(
                    "{kind:?} {n}x{k} | matvec proprio {:7.1} us = {:5.1} GB/s",
                    t_own * 1e6,
                    bytes.len() as f64 / t_own / 1e9
                );
            }
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
                .collect();
            let qt = QTensor::quantize(&Tensor::from_vec(w, (n, k), &dev).unwrap(), GgmlDType::Q4K)
                .unwrap();
            let peso = qt.storage_size_in_bytes();
            let candle = QMatMul::from_arc(std::sync::Arc::new(qt)).unwrap();
            let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let x32 = Tensor::from_vec(x, (1, k), &dev).unwrap();
            let t_candle = time(&|| candle_core::Module::forward(&candle, &x32).unwrap());
            println!(
                "Q4K   {n}x{k} | matvec candle  {:7.1} us = {:5.1} GB/s",
                t_candle * 1e6,
                peso as f64 / t_candle / 1e9
            );
        }
    }
}

#[cfg(test)]
mod gguf_matvec_tests {
    use super::*;
    use candle_core::Device;
    use candle_core::quantized::{GgmlDType, QTensor};

    const KINDS: [(GgmlDType, WeightKind); 10] = [
        (GgmlDType::Q4_0, WeightKind::Q4_0),
        (GgmlDType::Q4_1, WeightKind::Q4_1),
        (GgmlDType::Q5_0, WeightKind::Q5_0),
        (GgmlDType::Q5_1, WeightKind::Q5_1),
        (GgmlDType::Q8_0, WeightKind::Q8_0),
        (GgmlDType::Q2K, WeightKind::Q2K),
        (GgmlDType::Q3K, WeightKind::Q3K),
        (GgmlDType::Q4K, WeightKind::Q4K),
        (GgmlDType::Q5K, WeightKind::Q5K),
        (GgmlDType::Q6K, WeightKind::Q6K),
    ];

    /// A weight `[n, k]` of `dtype` as the staged handle the kernels read and
    /// as the dense matrix its blocks decode to.
    fn weight(
        md: &candle_core::MetalDevice,
        dtype: GgmlDType,
        kind: WeightKind,
        n: usize,
        k: usize,
    ) -> (StagedWeight, Tensor) {
        let cpu = Device::Cpu;
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                let h = (i as u64).wrapping_mul(2654435761).wrapping_add(7) % 97;
                (h as f32 - 48.0) * 0.02
            })
            .collect();
        let qt = QTensor::quantize(&Tensor::from_vec(w, (n, k), &cpu).unwrap(), dtype).unwrap();
        let bytes = qt.data().unwrap().into_owned();
        let staged =
            StagedWeight::of_kind(md.new_buffer_with_data(&bytes).unwrap(), kind, &[n, k]).unwrap();
        (staged, qt.dequantize(&cpu).unwrap())
    }

    /// `m` rows of `k` activations, every row different.
    fn activations(m: usize, k: usize) -> Tensor {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + (i / k) * 13) % 23) as f32 - 11.0) * 0.05)
            .collect();
        Tensor::from_vec(x, (m, k), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    }

    fn values(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        values(t).iter().map(|v| v.to_bits()).collect()
    }

    fn worst_relative(expected: &[f32], got: &[f32]) -> f32 {
        let peak = expected.iter().fold(0f32, |a, v| a.max(v.abs()));
        expected
            .iter()
            .zip(got)
            .fold(0f32, |a, (e, g)| a.max((e - g).abs()))
            / peak
    }

    /// Contract: one row through a weight of every kind agrees with the
    /// dequantized weight on every output, in BF16 and in F32, for row counts
    /// that are and are not multiples of a threadgroup's, and gives the same
    /// bits on every run.
    #[test]
    fn a_single_row_through_a_weight_of_every_kind_matches_the_dequantized_weight() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        for (dtype, kind) in KINDS {
            for (n, k) in [(37usize, 512usize), (256, 1536)] {
                let (staged, dequant) = weight(md, dtype, kind, n, k);
                let x = activations(1, k);
                let expected = values(
                    &x.to_dtype(DType::F32)
                        .unwrap()
                        .matmul(&dequant.t().unwrap())
                        .unwrap(),
                );
                let x = x.to_device(&dev).unwrap();
                for (out_dtype, tolerance) in [(DType::F32, 2e-3), (DType::BF16, 1e-2)] {
                    let out = maybe_staged_quant_matmul(&x, &staged, out_dtype)
                        .unwrap()
                        .expect("a single row is served by the crate's gemv");
                    assert_eq!(out.dtype(), out_dtype, "{kind:?}");
                    let got = values(&out);
                    let worst = worst_relative(&expected, &got);
                    assert!(
                        worst < tolerance,
                        "{kind:?} [{n}x{k}] {out_dtype:?}: relative error {worst}"
                    );
                    let again = values(
                        &maybe_staged_quant_matmul(&x, &staged, out_dtype)
                            .unwrap()
                            .unwrap(),
                    );
                    assert_eq!(
                        got, again,
                        "{kind:?} [{n}x{k}]: the gemv must be deterministic"
                    );
                }
            }
        }
    }

    /// Kernel time of the crate's gemv at one and eight rows, of the staged
    /// GEMM and of candle's quantized matmul at the row counts a short prompt
    /// prefills, on the shapes of Qwen2.5-1.5B (findings 7 and 8 of the
    /// October 2026 audit). With `GGUF_PROBE_BITS=write` the output bits of
    /// every kernel and row count go to `/tmp/gemv_bits_*` and
    /// `/tmp/staged_bits_*`; with `=check` they are compared against those
    /// files, which is how a retuned tile is shown to keep them.
    #[test]
    #[ignore = "perf probe (requires macOS 26 / Metal 4)"]
    fn gguf_kernel_time_probe() {
        use candle_core::Module;
        use candle_core::quantized::QMatMul;
        use std::time::Instant;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let mode = std::env::var("GGUF_PROBE_BITS").unwrap_or_default();
        let time = |f: &dyn Fn() -> Tensor| -> f64 {
            for _ in 0..5 {
                f().to_device(&Device::Cpu).unwrap();
            }
            let iters = 50;
            let t = Instant::now();
            let mut sink = Vec::with_capacity(iters);
            for _ in 0..iters {
                sink.push(f());
            }
            sink.last().unwrap().to_device(&Device::Cpu).unwrap();
            t.elapsed().as_secs_f64() / iters as f64
        };
        let mut rows = Vec::new();
        for (dtype, _) in KINDS {
            for (n, k) in [(8960usize, 1536usize), (1536, 8960), (1536, 1536)] {
                let w: Vec<f32> = (0..n * k)
                    .map(|i| {
                        let h = (i as u64).wrapping_mul(2654435761).wrapping_add(7) % 97;
                        (h as f32 - 48.0) * 0.02
                    })
                    .collect();
                let bytes =
                    QTensor::quantize(&Tensor::from_vec(w, (n, k), &Device::Cpu).unwrap(), dtype)
                        .unwrap()
                        .data()
                        .unwrap()
                        .into_owned();
                let (qt, staged) = crate::common::gguf_weights::qtensor_with_staged(
                    dtype,
                    &bytes,
                    vec![n, k],
                    &dev,
                )
                .unwrap();
                let candle = QMatMul::from_arc(std::sync::Arc::new(qt)).unwrap();
                rows.push((dtype, n, k, bytes.len() as f64, staged.unwrap(), candle));
            }
        }
        let spin = activations(GGUF_BATCH_MAX, rows[0].2)
            .to_device(&dev)
            .unwrap();
        let t = Instant::now();
        while t.elapsed().as_millis() < 400 {
            maybe_staged_quant_matmul(&spin, &rows[0].4, DType::BF16)
                .unwrap()
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
        }
        for (dtype, n, k, weight_bytes, staged, candle) in &rows {
            let (n, k, weight_bytes) = (*n, *k, *weight_bytes);
            let mut line = format!("{dtype:?} [{n}x{k}]");
            for m in [1usize, 4, GGUF_BATCH_MAX] {
                let x = activations(m, k).to_device(&dev).unwrap();
                let run = || {
                    maybe_staged_quant_matmul(&x, staged, DType::BF16)
                        .unwrap()
                        .unwrap()
                };
                let t = time(&run).min(time(&run));
                line += &format!(
                    "  gemv{m}: {:6.1} us {:4.0} GB/s",
                    t * 1e6,
                    weight_bytes / t / 1e9
                );
                let path = format!("/tmp/gemv_bits_{dtype:?}_{n}x{k}_m{m}.bin");
                let got: Vec<u8> = bits(&run()).iter().flat_map(|b| b.to_le_bytes()).collect();
                if mode == "write" {
                    std::fs::write(&path, &got).unwrap();
                } else if mode == "check" {
                    let same = std::fs::read(&path).map(|r| r == got).unwrap_or(false);
                    line += if same { " same" } else { " DIFFER" };
                }
            }
            for m in [16usize, 32, 128, 512, 640] {
                let x = activations(m, k).to_device(&dev).unwrap();
                if m <= 32 {
                    let x32 = x.to_dtype(DType::F32).unwrap();
                    let run = || candle.forward(&x32).unwrap();
                    let t = time(&run).min(time(&run));
                    line += &format!("  candle{m}: {:6.1} us", t * 1e6);
                }
                if let Ok(out) = mpp_staged_matmul(&x, staged) {
                    let run = || mpp_staged_matmul(&x, staged).unwrap();
                    let t = time(&run).min(time(&run));
                    line += &format!("  staged{m}: {:6.1} us", t * 1e6);
                    let path = format!("/tmp/staged_bits_{dtype:?}_{n}x{k}_m{m}.bin");
                    let got: Vec<u8> = bits(&out).iter().flat_map(|b| b.to_le_bytes()).collect();
                    if mode == "write" {
                        std::fs::write(&path, &got).unwrap();
                    } else if mode == "check" {
                        let same = std::fs::read(&path).map(|r| r == got).unwrap_or(false);
                        line += if same { " same" } else { " DIFFER" };
                    }
                }
            }
            println!("{line}");
        }
    }

    /// Contract: a batch of rows gives, row by row, the bits the single-row
    /// kernel gives, for every kind and every batch size up to the kernels'
    /// eight, so a token decoded beside others gets the logits it gets alone.
    #[test]
    fn a_batch_of_rows_gives_the_bits_of_the_rows_one_at_a_time() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        let (n, k) = (70usize, 768usize);
        let mut differing = Vec::new();
        for (dtype, kind) in KINDS {
            let (staged, _) = weight(md, dtype, kind, n, k);
            for m in [2usize, 5, GGUF_BATCH_MAX] {
                let x = activations(m, k).to_device(&dev).unwrap();
                let batched = maybe_staged_quant_matmul(&x, &staged, DType::F32)
                    .unwrap()
                    .expect("up to eight rows are served by the crate's gemv");
                for i in 0..m {
                    let single =
                        maybe_staged_quant_matmul(&x.narrow(0, i, 1).unwrap(), &staged, DType::F32)
                            .unwrap()
                            .unwrap();
                    if bits(&batched.narrow(0, i, 1).unwrap()) != bits(&single) {
                        differing.push(format!("{kind:?} row {i} of {m}"));
                    }
                }
            }
        }
        assert!(
            differing.is_empty(),
            "rows that differ from the row alone: {differing:?}"
        );
    }

    /// Contract: more rows than the batch kernels take go to the staged
    /// GEMM, in BF16, and the F32 logits of that many rows stay with
    /// candle's matmul.
    #[test]
    fn more_rows_than_the_batch_kernels_take_go_to_the_staged_gemm() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_gemm_available(md.device()) {
            return;
        }
        let (staged, _) = weight(md, GgmlDType::Q4K, WeightKind::Q4K, 64, 512);
        let x = Tensor::zeros((GGUF_BATCH_MAX + 1, 512), DType::BF16, &dev).unwrap();
        let out = maybe_staged_quant_matmul(&x, &staged, DType::BF16)
            .unwrap()
            .expect("nine rows take the staged GEMM");
        assert_eq!(out.dtype(), DType::BF16);
        assert!(
            maybe_staged_quant_matmul(&x, &staged, DType::F32)
                .unwrap()
                .is_none()
        );
    }
}

#[cfg(test)]
mod row_invariance_tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::{Device, Module};

    type Run<'a> = Box<dyn Fn(&Tensor) -> Tensor + 'a>;

    fn activations(m: usize, k: usize, dev: &Device) -> Tensor {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + (i / k) * 13) % 23) as f32 - 11.0) * 0.05)
            .collect();
        Tensor::from_vec(x, (m, k), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .to_device(dev)
            .unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Rows of `batched` that differ from the same row computed alone by `one`.
    fn differing_rows(batched: &Tensor, x: &Tensor, one: impl Fn(&Tensor) -> Tensor) -> Vec<usize> {
        (0..x.dim(0).unwrap())
            .filter(|&i| {
                bits(&batched.narrow(0, i, 1).unwrap()) != bits(&one(&x.narrow(0, i, 1).unwrap()))
            })
            .collect()
    }

    /// Contract: the TensorOps GEMM over a staged quantized weight gives a
    /// row the same bits whatever rows share the forward, from one row to a
    /// prefill's worth, through each of the short tiles and through two of
    /// them cut one under the other, which is what lets a prompt prefilled
    /// beside others, or behind a cached prefix, get the logits it gets alone.
    #[test]
    fn the_staged_gemm_gives_a_row_the_same_bits_in_any_batch() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_gemm_available(md.device()) {
            return;
        }
        for (n, k) in [(256usize, 1536usize), (1536, 8960), (8960, 1536)] {
            let w: Vec<f32> = (0..n * k)
                .map(|i| (((i as u64).wrapping_mul(2654435761) % 97) as f32 - 48.0) * 0.02)
                .collect();
            for dtype in [
                GgmlDType::Q4_0,
                GgmlDType::Q8_0,
                GgmlDType::Q2K,
                GgmlDType::Q3K,
                GgmlDType::Q4K,
                GgmlDType::Q5K,
                GgmlDType::Q6K,
            ] {
                let qt = QTensor::quantize(
                    &Tensor::from_vec(w.clone(), (n, k), &Device::Cpu).unwrap(),
                    dtype,
                )
                .unwrap();
                let staged = StagedWeight::new(
                    md.new_buffer_with_data(&qt.data().unwrap()).unwrap(),
                    dtype,
                    &[n, k],
                )
                .unwrap();
                for m in [1usize, 4, 33, 70, 150, 180] {
                    let x = activations(m, k, &dev);
                    let batched = mpp_staged_matmul(&x, &staged).unwrap();
                    let bad = differing_rows(&batched, &x, |row| {
                        mpp_staged_matmul(row, &staged).unwrap()
                    });
                    assert!(
                        bad.is_empty(),
                        "{dtype:?} [{n}x{k}] m={m}: rows {bad:?} differ from the row alone"
                    );
                }
            }
        }
    }

    /// Contract: the cut of a prompt's rows serves every row, starts no
    /// dispatch past the last one and pads under 64 rows. A tile that is not
    /// full costs what a full one costs, so the padding is what a prompt pays
    /// for nothing.
    #[test]
    fn the_cut_serves_every_row_and_pads_under_64() {
        for n in [1536usize, 18944] {
            for m in 1..=1300usize {
                let mut served = 0;
                for (tile, tile_rows) in StagedTile::cut(m, n) {
                    assert!(
                        served < m && tile_rows > 0,
                        "m={m} n={n}: a dispatch of {tile:?} serves no row"
                    );
                    served += tile_rows * tile.rows();
                }
                assert!(
                    (m..m + 64).contains(&served),
                    "m={m} n={n}: {served} rows served"
                );
            }
        }
    }

    /// Contract: a long prefill, cut into whole 256x32 tiles (128x64 for a
    /// weight too wide for them past 512 rows) and one or two shorter tiles
    /// under them, gives a row the bits it gets alone, at the first and the
    /// last row of every tile. A prompt prefilled in one chunk, in two, or
    /// behind a cached prefix lands its rows in other tiles and must get the
    /// same logits.
    #[test]
    fn the_long_prefill_tiles_give_a_row_the_bits_of_the_row_alone() {
        use StagedTile::{M64N32, M128N32, M128N64, M256N32};
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_gemm_available(md.device()) {
            return;
        }
        for (n, k, m, cut) in [
            (
                1536usize,
                2048usize,
                300usize,
                vec![(M256N32, 1), (M64N32, 1)],
            ),
            (
                1536,
                2048,
                690,
                vec![(M256N32, 2), (M128N32, 1), (M64N32, 1)],
            ),
            (10496, 256, 300, vec![(M256N32, 1), (M64N32, 1)]),
            (10496, 256, 600, vec![(M128N64, 4), (M128N32, 1)]),
        ] {
            assert_eq!(StagedTile::cut(m, n), cut, "[{n}x{k}] m={m}");
            let mut edges = Vec::new();
            let mut row0 = 0;
            for (tile, tile_rows) in cut {
                for _ in 0..tile_rows {
                    let end = (row0 + tile.rows()).min(m);
                    edges.extend([row0, end - 1]);
                    row0 = end;
                }
            }
            let w: Vec<f32> = (0..n * k)
                .map(|i| (((i as u64).wrapping_mul(2654435761) % 97) as f32 - 48.0) * 0.02)
                .collect();
            for dtype in [
                GgmlDType::Q4_0,
                GgmlDType::Q8_0,
                GgmlDType::Q2K,
                GgmlDType::Q3K,
                GgmlDType::Q4K,
                GgmlDType::Q5K,
                GgmlDType::Q6K,
            ] {
                let qt = QTensor::quantize(
                    &Tensor::from_vec(w.clone(), (n, k), &Device::Cpu).unwrap(),
                    dtype,
                )
                .unwrap();
                let staged = StagedWeight::new(
                    md.new_buffer_with_data(&qt.data().unwrap()).unwrap(),
                    dtype,
                    &[n, k],
                )
                .unwrap();
                let x = activations(m, k, &dev);
                let batched = mpp_staged_matmul(&x, &staged).unwrap();
                let bad: Vec<usize> = edges
                    .iter()
                    .copied()
                    .filter(|&i| {
                        let alone =
                            mpp_staged_matmul(&x.narrow(0, i, 1).unwrap(), &staged).unwrap();
                        bits(&batched.narrow(0, i, 1).unwrap()) != bits(&alone)
                    })
                    .collect();
                assert!(
                    bad.is_empty(),
                    "{dtype:?} [{n}x{k}] m={m}: rows {bad:?} differ from the row alone"
                );
            }
        }
    }

    /// Contract: the dense TensorOps GEMM gives a row the same bits whatever
    /// rows share the forward.
    #[test]
    fn the_dense_gemm_gives_a_row_the_same_bits_in_any_batch() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_gemm_available(md.device()) {
            return;
        }
        let (n, k) = (256usize, 1536usize);
        let w = activations(n, k, &dev).t().unwrap().contiguous().unwrap();
        for m in [1usize, 7, 64, 100] {
            let x = activations(m, k, &dev);
            let batched = mpp_matmul(&x, &w).unwrap();
            let bad = differing_rows(&batched, &x, |row| mpp_matmul(row, &w).unwrap());
            assert!(
                bad.is_empty(),
                "m={m}: rows {bad:?} differ from the row alone"
            );
        }
    }

    /// Contract: the staged packed-quant TensorOps GEMM, which serves AWQ
    /// and GPTQ prefills, gives a row the same bits whatever rows share the
    /// forward, on the projection shapes of a 4B model, across the 64-row
    /// tile boundary: a prompt prefilled beside others lands its rows in
    /// other tiles than alone.
    #[test]
    fn the_packed_quant_gemm_gives_a_row_the_same_bits_in_any_batch() {
        use crate::common::awq::PackDim;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_gemm_available(md.device()) {
            return;
        }
        for (k, n) in [(2560usize, 256usize), (1536, 8960)] {
            let awq =
                super::fused_kernel_parity_tests::build_awq_triplet(&dev, DType::BF16, k, n, 128);
            let gptq = super::fused_kernel_parity_tests::build_gptq_triplet(
                &dev,
                DType::BF16,
                4,
                k,
                n,
                128,
            );
            let kernels: [(&str, Run); 2] = [
                (
                    "awq4",
                    Box::new(|x: &Tensor| {
                        mpp_quant_matmul(
                            x,
                            &awq.qweight,
                            awq.qzeros.as_ref().unwrap(),
                            &awq.scales,
                            4,
                            PackDim::Out,
                        )
                        .unwrap()
                    }),
                ),
                (
                    "gptq4",
                    Box::new(|x: &Tensor| {
                        mpp_quant_matmul(
                            x,
                            &gptq.qweight,
                            gptq.qzeros.as_ref().unwrap(),
                            &gptq.scales,
                            4,
                            PackDim::In,
                        )
                        .unwrap()
                    }),
                ),
            ];
            for (name, run) in &kernels {
                for m in [1usize, 7, 60, 67, 100, 191] {
                    let x = activations(m, k, &dev);
                    let batched = run(&x);
                    let bad = differing_rows(&batched, &x, |row| run(row));
                    assert!(
                        bad.is_empty(),
                        "{name} [{k}->{n}] m={m}: rows {bad:?} differ from the row alone"
                    );
                }
            }
        }
    }

    /// Contract: the tiled MXFP4 mul_mm, which serves every gpt-oss expert
    /// in a prefill, gives a row the same bits whatever rows share the
    /// forward, and the phase decides the kernel: a prefill of four rows
    /// gets the mul_mm bits of a prefill of a hundred, a decode step of
    /// four rows the gemv's. On this data the two kernels happen to agree;
    /// the contract is the choice, not their disagreement.
    #[test]
    fn the_mxfp4_mul_mm_gives_a_row_the_same_bits_in_any_batch_and_the_phase_routes() {
        use crate::common::phase::{Phase, with_phase};
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k) = (256usize, 512usize);
        let nb = k / 32;
        let blocks: Vec<u8> = (0..n * nb * 16)
            .map(|i| ((i as u64).wrapping_mul(2654435761) >> 7) as u8)
            .collect();
        let scales: Vec<u8> = (0..n * nb).map(|i| 124 + (i % 7) as u8).collect();
        let blocks = Tensor::from_vec(blocks, n * nb * 16, &dev).unwrap();
        let scales = Tensor::from_vec(scales, n * nb, &dev).unwrap();
        let rough: Vec<f32> = (0..100 * k)
            .map(|i| {
                let h = (i as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(23);
                let mantissa = (h & 0xFFFF) as f32 / 65536.0 + 1.0;
                let sign = if (h >> 20) & 1 == 0 { 1.0 } else { -1.0 };
                sign * mantissa * (2f32).powi(((h >> 16) & 3) as i32 - 2)
            })
            .collect();
        let wide = Tensor::from_vec(rough, (100, k), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let mm = |x: &Tensor| {
            with_phase(Phase::Prefill, || {
                mxfp4_matmul(x, &blocks, &scales, k, n).unwrap()
            })
        };
        let batched = mm(&wide);
        let bad = differing_rows(&batched, &wide, |row| mm(row));
        assert!(
            bad.is_empty(),
            "mul_mm: rows {bad:?} differ from the row alone"
        );

        let four = wide.narrow(0, 0, 4).unwrap().contiguous().unwrap();
        let in_prefill = mm(&four);
        assert_eq!(bits(&in_prefill), bits(&batched.narrow(0, 0, 4).unwrap()));
        let in_decode = with_phase(Phase::Decode, || {
            mxfp4_matmul(&four, &blocks, &scales, k, n).unwrap()
        });
        let gemv = mxfp4_matmul(&four, &blocks, &scales, k, n).unwrap();
        assert_eq!(
            bits(&in_decode),
            bits(&gemv),
            "a decode step takes the gemv"
        );
        let differing = bits(&in_decode)
            .iter()
            .zip(bits(&in_prefill))
            .filter(|(a, b)| *a != b)
            .count();
        eprintln!(
            "mxfp4 gemv against mul_mm on four rows: {differing} of {} values differ",
            4 * n
        );
    }

    /// Contract: candle's BF16 GEMM, which serves dense decode, gives a row
    /// the same bits whatever rows share the forward, up to the eight rows a
    /// decode batch holds and beyond, on the shapes of a dense model's
    /// projections, the vocabulary included.
    #[test]
    fn candles_dense_gemm_gives_a_row_the_same_bits_in_any_batch() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        for (n, k) in [
            (256usize, 1536usize),
            (3072, 1024),
            (1024, 1024),
            (6144, 1024),
            (1024, 3072),
            (151936, 1024),
        ] {
            let w = activations(n, k, &dev).t().unwrap();
            for m in [2usize, 4, 8, 9, 33] {
                let x = activations(m, k, &dev);
                let batched = x.matmul(&w).unwrap();
                let bad = differing_rows(&batched, &x, |row| row.matmul(&w).unwrap());
                assert!(
                    bad.is_empty(),
                    "[{n}x{k}] m={m}: rows {bad:?} differ from the row alone"
                );
            }
        }
    }

    /// Contract: candle's quantized tiled GEMM, which serves prefill where
    /// the TensorOps path is unavailable, gives a row the same bits whatever
    /// rows share the forward, from two rows up.
    #[test]
    fn candles_quantized_gemm_gives_a_row_the_same_bits_in_any_batch() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k) = (256usize, 1536usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| (((i as u64).wrapping_mul(2654435761) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let qt =
            QTensor::quantize(&Tensor::from_vec(w, (n, k), &dev).unwrap(), GgmlDType::Q4K).unwrap();
        let qm = QMatMul::from_qtensor(qt).unwrap();
        let two = activations(2, k, &dev).to_dtype(DType::F32).unwrap();
        let reference = qm.forward(&two).unwrap();
        for m in [7usize, 64, 100] {
            let x = activations(m, k, &dev).to_dtype(DType::F32).unwrap();
            let batched = qm.forward(&x).unwrap();
            let bad: Vec<usize> = (0..2)
                .filter(|&i| {
                    bits(&batched.narrow(0, i, 1).unwrap())
                        != bits(&reference.narrow(0, i, 1).unwrap())
                })
                .collect();
            assert!(
                bad.is_empty(),
                "m={m}: rows {bad:?} differ from the same rows in a batch of two"
            );
        }
    }
}

#[cfg(test)]
mod kernel_inventory_tests {
    /// Contract: every kernel the quant library compiles is dispatched from
    /// this module by name, so a kernel that loses its caller is noticed
    /// rather than compiled for nothing. Twenty-six GGUF kernels once sat
    /// unreferenced while the path they were written for cast through candle.
    #[test]
    fn every_quant_kernel_is_dispatched_from_rust() {
        let rust = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/common/metal_ops.rs"
        ))
        .expect("read this module's source");
        let mut orphans = Vec::new();
        let mut previous = "";
        for line in super::QUANT_METAL_SOURCE.lines() {
            let name = if let Some(rest) = line.strip_prefix("kernel void ") {
                (!previous.starts_with("template <"))
                    .then(|| {
                        rest.split(|c: char| !c.is_alphanumeric() && c != '_')
                            .next()
                    })
                    .flatten()
            } else if let Some(rest) = line.strip_prefix("template [[host_name(\"") {
                rest.split('"').next()
            } else {
                None
            };
            previous = line;
            if let Some(name) = name
                .map(str::trim)
                .filter(|n| !n.is_empty() && *n != "NAME")
                && !rust.contains(&format!("\"{name}\""))
            {
                orphans.push(name.to_string());
            }
        }
        assert!(
            orphans.is_empty(),
            "kernels no Rust code dispatches: {orphans:?}"
        );
    }
}

#[cfg(test)]
mod decode_op_invariance_tests {
    use super::*;
    use candle_core::Device;

    fn rows(m: usize, k: usize, dev: &Device) -> Tensor {
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + (i / k) * 13) % 23) as f32 - 11.0) * 0.05)
            .collect();
        Tensor::from_vec(x, (m, k), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .to_device(dev)
            .unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Contract: the fused rotary embedding, the fused gated activation and
    /// the decode attention kernel give a token the same bits whatever tokens
    /// share the tensor.
    #[test]
    fn the_fused_rope_activation_and_decode_attention_are_the_same_in_any_batch() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (heads, d, inter) = (12usize, 128usize, 1536usize);
        let cos = rows(64, d / 2, &dev);
        let sin = rows(64, d / 2, &dev).affine(0.5, 0.1).unwrap();
        for m in [2usize, 4, 8] {
            let x = rows(m, heads * d, &dev)
                .reshape((1, m, heads, d))
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap();
            let positions =
                Tensor::from_vec((10..10 + m as u32).collect::<Vec<_>>(), m, &dev).unwrap();
            let batched = rope_fused(
                &x,
                &cos.index_select(&positions, 0)
                    .unwrap()
                    .contiguous()
                    .unwrap(),
                &sin.index_select(&positions, 0)
                    .unwrap()
                    .contiguous()
                    .unwrap(),
            )
            .unwrap();
            for i in 0..m {
                let one = rope_fused(
                    &x.narrow(2, i, 1).unwrap().contiguous().unwrap(),
                    &cos.index_select(&positions.narrow(0, i, 1).unwrap(), 0)
                        .unwrap()
                        .contiguous()
                        .unwrap(),
                    &sin.index_select(&positions.narrow(0, i, 1).unwrap(), 0)
                        .unwrap()
                        .contiguous()
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(
                    bits(&batched.narrow(2, i, 1).unwrap()),
                    bits(&one),
                    "rope token {i} of {m}"
                );
            }

            let packed = rows(m, 2 * inter, &dev);
            let batched = gated_silu_fused(&packed, inter).unwrap();
            for i in 0..m {
                let one = gated_silu_fused(
                    &packed.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                    inter,
                )
                .unwrap();
                assert_eq!(
                    bits(&batched.narrow(0, i, 1).unwrap()),
                    bits(&one),
                    "silu row {i} of {m}"
                );
            }
            let (gate, up) = (
                rows(m, inter, &dev),
                rows(m, inter, &dev).affine(0.7, 0.2).unwrap(),
            );
            let batched = silu_mul_fused(&gate, &up).unwrap();
            for i in 0..m {
                let one = silu_mul_fused(
                    &gate.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                    &up.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                )
                .unwrap();
                assert_eq!(
                    bits(&batched.narrow(0, i, 1).unwrap()),
                    bits(&one),
                    "silu_mul row {i} of {m}"
                );
            }
        }

        let kv_len = 300;
        let q_all = rows(4, heads * d, &dev)
            .reshape((1, 4, heads, d))
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap();
        let k = rows(kv_len, 2 * d, &dev)
            .reshape((1, kv_len, 2, d))
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap();
        let v = rows(kv_len, 2 * d, &dev)
            .affine(0.9, 0.05)
            .unwrap()
            .reshape((1, kv_len, 2, d))
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap();
        if !sdpa_available(&q_all, d) {
            return;
        }
        let reference = sdpa(
            &q_all.narrow(2, 0, 1).unwrap().contiguous().unwrap(),
            &k,
            &v,
            None,
            false,
            0.088,
            1.0,
        )
        .unwrap();
        for i in 1..4 {
            let again = sdpa(
                &q_all.narrow(2, 0, 1).unwrap().contiguous().unwrap(),
                &k,
                &v,
                None,
                false,
                0.088,
                1.0,
            )
            .unwrap();
            assert_eq!(
                bits(&reference),
                bits(&again),
                "decode attention run {i} is not deterministic"
            );
        }
    }

    /// Contract: the fused RMSNorm gives a row the same bits whatever rows
    /// share the tensor, in the two and the four-dimensional layouts the
    /// models hand it.
    #[test]
    fn the_fused_rms_norm_gives_a_row_the_same_bits_in_any_batch() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let k = 1536;
        let w = rows(1, k, &dev).squeeze(0).unwrap();
        for m in [2usize, 4, 8] {
            let x = rows(m, k, &dev);
            let batched = rms_norm_fused(&x, &w, 1e-6).unwrap();
            for i in 0..m {
                let one =
                    rms_norm_fused(&x.narrow(0, i, 1).unwrap().contiguous().unwrap(), &w, 1e-6)
                        .unwrap();
                assert_eq!(
                    bits(&batched.narrow(0, i, 1).unwrap()),
                    bits(&one),
                    "row {i} of {m}"
                );
            }
            let x4 = x.reshape((1, m, 12, k / 12)).unwrap().contiguous().unwrap();
            let w4 = rows(1, k / 12, &dev).squeeze(0).unwrap();
            let batched4 = rms_norm_fused(&x4, &w4, 1e-6).unwrap();
            for i in 0..m {
                let one = rms_norm_fused(
                    &x4.narrow(1, i, 1).unwrap().contiguous().unwrap(),
                    &w4,
                    1e-6,
                )
                .unwrap();
                assert_eq!(
                    bits(&batched4.narrow(1, i, 1).unwrap()),
                    bits(&one),
                    "head row {i} of {m}"
                );
            }
        }
    }
}

#[cfg(test)]
mod owned_matvec_instantiation_tests {
    use super::*;
    use candle_core::Device;

    /// Contract: the single-row and the batch instantiation of the owned
    /// matvec give a row the same bits, on weights the size of a model's,
    /// which holds only while the library compiles without fast math.
    #[test]
    fn the_single_row_and_batch_instantiations_agree_bit_for_bit() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !mpp_owned_kernels_available(md.device()) {
            return;
        }
        let mut report = Vec::new();
        for (n, k) in [(8960usize, 1536usize), (1536, 8960)] {
            for kind in [WeightKind::Iq4Xs, WeightKind::Iq4Nl, WeightKind::Iq3S] {
                let bytes = super::owned_weights::synthetic(kind, n, k, 11);
                let staged =
                    StagedWeight::of_kind(md.new_buffer_with_data(&bytes).unwrap(), kind, &[n, k])
                        .unwrap();
                for seed in 0..3u64 {
                    let x: Vec<f32> = (0..4 * k)
                        .map(|i| {
                            ((((i as u64) * 2654435761 + seed * 97) % 211) as f32 - 105.0) * 0.011
                        })
                        .collect();
                    let x = Tensor::from_vec(x, (4, k), &dev)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    let batched = mpp_owned_matmul(&x, &staged).unwrap();
                    for i in 0..4 {
                        let single = mpp_owned_matmul(
                            &x.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                            &staged,
                        )
                        .unwrap();
                        let a: Vec<f32> = batched
                            .narrow(0, i, 1)
                            .unwrap()
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1()
                            .unwrap();
                        let b: Vec<f32> = single
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1()
                            .unwrap();
                        let diff = a
                            .iter()
                            .zip(&b)
                            .filter(|(x, y)| x.to_bits() != y.to_bits())
                            .count();
                        if diff > 0 {
                            report.push(format!(
                                "{kind:?} [{n}x{k}] seed {seed} row {i}: {diff} of {n} differ"
                            ));
                        }
                    }
                }
            }
        }
        assert!(report.is_empty(), "{report:?}");
    }
}

#[cfg(test)]
mod packed_quant_instantiation_tests {
    use super::*;
    use candle_core::Device;

    /// A hidden-state-like value from a hash: full mantissa, four octaves
    /// of magnitude and the odd outlier, so that sums of its products are
    /// inexact and a kernel pair that associates differently shows it.
    fn rough(h: u64) -> f32 {
        let h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
        let mantissa = (h & 0xFFFF) as f32 / 65536.0 + 1.0;
        let octave = ((h >> 16) & 3) as i32 - 2;
        let sign = if (h >> 20) & 1 == 0 { 1.0 } else { -1.0 };
        let outlier = if (h >> 21) & 0x3F == 0 { 32.0 } else { 1.0 };
        sign * mantissa * (2f32).powi(octave) * outlier
    }

    /// Contract: the single-row and the batch W4A16 kernels give a row the
    /// same bits, on the shapes of a model's projections, so an AWQ token
    /// decoded in a batch gets the logits it gets alone; holds while the
    /// library compiles without fast math.
    #[test]
    fn awq_single_row_and_batch_kernels_agree_bit_for_bit() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let mut report = Vec::new();
        for (in_features, out_features, group) in [
            (256usize, 128usize, 64usize),
            (2048, 1024, 128),
            (1536, 8960, 128),
            (2560, 4096, 128),
            (2560, 6144, 128),
            (9728, 2560, 128),
            (2560, 19456, 128),
        ] {
            let raw = super::fused_kernel_parity_tests::build_awq_triplet(
                &dev,
                DType::BF16,
                in_features,
                out_features,
                group,
            );
            for seed in 0..3u64 {
                let x: Vec<f32> = (0..4 * in_features)
                    .map(|i| rough(i as u64 * 2654435761 + seed * 97))
                    .collect();
                let x = Tensor::from_vec(x, (4, in_features), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let qz = raw.qzeros.as_ref().unwrap();
                let batched = w4a16_matmul(&x, &raw.qweight, qz, &raw.scales).unwrap();
                for i in 0..4 {
                    let single = w4a16_matmul(
                        &x.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                        &raw.qweight,
                        qz,
                        &raw.scales,
                    )
                    .unwrap();
                    let a: Vec<f32> = batched
                        .narrow(0, i, 1)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let b: Vec<f32> = single
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let diff = a
                        .iter()
                        .zip(&b)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    if diff > 0 {
                        report.push(format!("[{in_features}->{out_features}] seed {seed} row {i}: {diff} of {out_features} differ"));
                    }
                }
            }
        }
        assert!(report.is_empty(), "{report:?}");
    }

    /// Contract: the single-row and the batch GPTQ kernels, 4-bit and
    /// 8-bit, give a row the same bits, on the shapes of a model's
    /// projections.
    #[test]
    fn gptq_single_row_and_batch_kernels_agree_bit_for_bit() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let mut report = Vec::new();
        for bits in [4u32, 8] {
            for (in_features, out_features) in [(256usize, 128usize), (2048, 1024), (1536, 8960)] {
                let qw = super::fused_kernel_parity_tests::build_gptq_triplet(
                    &dev,
                    DType::BF16,
                    bits,
                    in_features,
                    out_features,
                    128,
                );
                let qz = qw.qzeros.as_ref().unwrap();
                for seed in 0..3u64 {
                    let x: Vec<f32> = (0..4 * in_features)
                        .map(|i| rough(i as u64 * 2654435761 + seed * 97))
                        .collect();
                    let x = Tensor::from_vec(x, (4, in_features), &dev)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    let batched = gptq_matmul(&x, &qw.qweight, qz, &qw.scales, bits).unwrap();
                    for i in 0..4 {
                        let single = gptq_matmul(
                            &x.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                            &qw.qweight,
                            qz,
                            &qw.scales,
                            bits,
                        )
                        .unwrap();
                        let a: Vec<f32> = batched
                            .narrow(0, i, 1)
                            .unwrap()
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1()
                            .unwrap();
                        let b: Vec<f32> = single
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1()
                            .unwrap();
                        let diff = a
                            .iter()
                            .zip(&b)
                            .filter(|(x, y)| x.to_bits() != y.to_bits())
                            .count();
                        if diff > 0 {
                            report.push(format!(
                                "gptq{bits} [{in_features}->{out_features}] seed {seed} row {i}: {diff} of {out_features} differ"
                            ));
                        }
                    }
                }
            }
        }
        assert!(report.is_empty(), "{report:?}");
    }

    fn bits_of(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Contract: the deterministic AWQ and GPTQ kernels store the hidden
    /// states in the activation dtype themselves, as the F32 result rounded
    /// once, so the zeroed accumulator and the cast they replaced left no
    /// trace in the bits; in BF16 and F16, for one row and for a batch.
    #[test]
    fn packed_kernels_store_the_rounded_accumulator_in_the_activation_dtype() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (in_features, out_features) = (1536usize, 2048usize);
        for dtype in [DType::BF16, DType::F16] {
            let awq = super::fused_kernel_parity_tests::build_awq_triplet(
                &dev,
                dtype,
                in_features,
                out_features,
                128,
            );
            let gptq = super::fused_kernel_parity_tests::build_gptq_triplet(
                &dev,
                dtype,
                4,
                in_features,
                out_features,
                128,
            );
            let (awq_z, gptq_z) = (awq.qzeros.as_ref().unwrap(), gptq.qzeros.as_ref().unwrap());
            for m in [1usize, 5] {
                let x: Vec<f32> = (0..m * in_features)
                    .map(|i| ((((i as u64) * 2654435761) % 211) as f32 - 105.0) * 0.011)
                    .collect();
                let x = Tensor::from_vec(x, (m, in_features), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let awq_in =
                    |d| wna16_matmul_to(&x, &awq.qweight, awq_z, &awq.scales, 4, d).unwrap();
                let gptq_in =
                    |d| gptq_matmul_to(&x, &gptq.qweight, gptq_z, &gptq.scales, 4, d).unwrap();
                for (name, accumulated, stored) in [
                    ("awq", awq_in(DType::F32), awq_in(dtype)),
                    ("gptq", gptq_in(DType::F32), gptq_in(dtype)),
                ] {
                    assert_eq!(stored.dtype(), dtype, "{name} {dtype:?} m={m}");
                    let rounded = bits_of(&accumulated.to_dtype(dtype).unwrap());
                    let direct = bits_of(&stored);
                    let diff = rounded.iter().zip(&direct).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        diff,
                        0,
                        "{name} {dtype:?} m={m}: {diff} of {} stored values differ from the rounded accumulator",
                        direct.len()
                    );
                }
            }
        }
    }

    /// Contract: the single-row and the batch F8 kernels give a row the same
    /// bits, on the Qwen3.6 expert shapes.
    #[test]
    fn f8_single_row_and_batch_kernels_agree_bit_for_bit() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let mut report = Vec::new();
        for (out_f, in_f, s_r, s_c) in [
            (512usize, 2048usize, 4usize, 16usize),
            (2048, 512, 16, 4),
            (96, 160, 3, 5),
        ] {
            let bytes: Vec<u8> = (0..out_f * in_f)
                .map(|i| {
                    let b = (i as u32 * 29 + 13) as u8;
                    if b & 0x7F == 0x7F { b ^ 0x08 } else { b }
                })
                .collect();
            let scales: Vec<f32> = (0..s_r * s_c).map(|i| 0.2 + (i % 7) as f32 * 0.3).collect();
            let w_dev = Tensor::from_raw_buffer(&bytes, DType::U8, &[out_f, in_f], &dev).unwrap();
            let sc_dev = Tensor::from_vec(scales, (s_r, s_c), &dev).unwrap();
            for seed in 0..3u64 {
                let x: Vec<f32> = (0..4 * in_f)
                    .map(|i| ((((i as u64) * 2654435761 + seed * 97) % 211) as f32 - 105.0) * 0.011)
                    .collect();
                let x = Tensor::from_vec(x, (4, in_f), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let batched = f8_gemv(&x, &w_dev, &sc_dev).unwrap();
                for r in 0..4 {
                    let single = f8_gemv(
                        &x.narrow(0, r, 1).unwrap().contiguous().unwrap(),
                        &w_dev,
                        &sc_dev,
                    )
                    .unwrap();
                    let a: Vec<f32> = batched
                        .narrow(0, r, 1)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let b: Vec<f32> = single
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap();
                    let diff = a
                        .iter()
                        .zip(&b)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    if diff > 0 {
                        report.push(format!(
                            "f8 [{in_f}->{out_f}] seed {seed} row {r}: {diff} of {out_f} differ"
                        ));
                    }
                }
            }
        }
        assert!(report.is_empty(), "{report:?}");
    }
}

#[cfg(test)]
mod dense_gemv_tests {
    use super::*;
    use crate::common::phase::{Phase, with_phase};
    use candle_core::Device;

    fn rows(m: usize, k: usize, seed: u64, dev: &Device) -> Tensor {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((((i as u64) * 2654435761 + seed * 97) % 211) as f32 - 105.0) * 0.011)
            .collect();
        Tensor::from_vec(x, (m, k), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .to_device(dev)
            .unwrap()
    }

    fn values(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        values(t).iter().map(|v| v.to_bits()).collect()
    }

    fn gemv(x: &Tensor, w: &Tensor, out_dtype: DType) -> Tensor {
        x.apply_op1_no_bwd(&Bf16Gemv {
            weight: w.clone(),
            out_dtype,
        })
        .unwrap()
    }

    /// Contract: one row through a dense weight of a model's shapes agrees
    /// with the F32 reference on every output, in F32 and rounded to BF16,
    /// for row counts that are and are not multiples of a threadgroup's four,
    /// and gives the same bits on every run.
    #[test]
    fn a_single_row_matches_the_reference_on_every_output() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        for (n, k) in [
            (37usize, 512usize),
            (3072, 1024),
            (1024, 3072),
            (151936, 1024),
        ] {
            let w = rows(n, k, 3, &dev);
            let x = rows(1, k, 5, &dev);
            let expected = values(
                &x.to_dtype(DType::F32)
                    .unwrap()
                    .matmul(&w.to_dtype(DType::F32).unwrap().t().unwrap())
                    .unwrap(),
            );
            let peak = expected.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (out_dtype, tolerance) in [(DType::F32, 1e-5), (DType::BF16, 8e-3)] {
                let out = gemv(&x, &w, out_dtype);
                assert_eq!(out.dtype(), out_dtype);
                let got = values(&out);
                let worst = expected
                    .iter()
                    .zip(&got)
                    .fold(0f32, |a, (e, g)| a.max((e - g).abs()))
                    / peak;
                assert!(
                    worst < tolerance,
                    "[{n}x{k}] {out_dtype:?}: relative error {worst}"
                );
                assert_eq!(
                    got,
                    values(&gemv(&x, &w, out_dtype)),
                    "[{n}x{k}]: deterministic"
                );
            }
        }
    }

    /// Contract: a batch of rows gives, row by row, the bits the single-row
    /// instantiation gives, for every batch size up to eight.
    #[test]
    fn a_batch_of_rows_gives_the_bits_of_the_rows_one_at_a_time() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k) = (1030usize, 1536usize);
        let w = rows(n, k, 3, &dev);
        let mut differing = Vec::new();
        for m in [2usize, 5, GGUF_BATCH_MAX] {
            let x = rows(m, k, 11, &dev);
            let batched = gemv(&x, &w, DType::F32);
            for i in 0..m {
                let single = gemv(
                    &x.narrow(0, i, 1).unwrap().contiguous().unwrap(),
                    &w,
                    DType::F32,
                );
                if bits(&batched.narrow(0, i, 1).unwrap()) != bits(&single) {
                    differing.push(format!("row {i} of {m}"));
                }
            }
        }
        assert!(
            differing.is_empty(),
            "rows that differ from the row alone: {differing:?}"
        );
    }

    /// Contract: the dense gemv serves a decode step of up to eight rows on
    /// a transposed contiguous weight, and nothing else: a prefill, a
    /// forward outside the engine, a ninth row or a weight whose row length
    /// is not a multiple of eight stay on candle.
    #[test]
    fn the_gemv_serves_decode_steps_only() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k) = (256usize, 512usize);
        let w = rows(n, k, 3, &dev);
        let w_t = w.t().unwrap();
        let x = rows(4, k, 7, &dev);
        let served = with_phase(Phase::Decode, || {
            maybe_bf16_gemv(&x, &w_t, DType::BF16).unwrap()
        });
        assert_eq!(
            bits(served.as_ref().unwrap()),
            bits(&gemv(&x, &w, DType::BF16))
        );
        assert!(
            with_phase(Phase::Prefill, || maybe_bf16_gemv(&x, &w_t, DType::BF16)
                .unwrap())
            .is_none()
        );
        assert!(maybe_bf16_gemv(&x, &w_t, DType::BF16).unwrap().is_none());
        let nine = rows(9, k, 7, &dev);
        assert!(
            with_phase(Phase::Decode, || maybe_bf16_gemv(&nine, &w_t, DType::BF16)
                .unwrap())
            .is_none()
        );
        let odd = rows(n, 12, 3, &dev).t().unwrap();
        let x12 = rows(2, 12, 7, &dev);
        assert!(
            with_phase(Phase::Decode, || maybe_bf16_gemv(&x12, &odd, DType::BF16)
                .unwrap())
            .is_none()
        );
    }
}
