#[cfg(feature = "metal")]
use crate::common::awq::PackDim;
#[cfg(any(feature = "metal", test))]
use crate::common::awq::{AwqRawTensors, dequantize_awq};
use crate::common::awq::{QuantWeight, dequantize_quant};
use crate::common::gguf_weights::LinearWeight;
use crate::common::weights::apply_scale_inv;
use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{DType, Device, Result, Tensor};
use std::sync::Arc;

/// A GGUF weight the staged TensorOps GEMM reads where candle keeps it.
#[cfg(feature = "metal")]
pub use super::metal_ops::StagedWeight;

/// Off Metal no kernel of this crate reads a quantized weight in place, so
/// nothing can be one.
#[cfg(not(feature = "metal"))]
#[derive(Clone, Debug)]
pub enum StagedWeight {}

/// The token embedding table, kept in whatever form the checkpoint gave it.
///
/// A quantized table stays quantized and hands back only the rows a batch asks
/// for. Materialising it instead costs its full dense size for as long as the
/// model lives, which on a 262144-token vocabulary is two gigabytes, and costs
/// the dequantisation up front: five seconds on the checkpoint that motivated
/// this, against a per-forward gather that reads a few thousand rows.
pub enum Embedding {
    Dense {
        weight: Tensor,
    },
    Quantized {
        table: Arc<QTensor>,
        dtype: DType,
    },
    /// A table in a layout candle has no name for, gathered by this crate's
    /// own kernel.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    Owned {
        table: StagedWeight,
        dtype: DType,
    },
}

impl Embedding {
    pub fn new(weight: Tensor) -> Self {
        Self::Dense { weight }
    }

    /// Keeps the table quantized and gathers rows from it per forward.
    pub fn quantized(table: Arc<QTensor>, dtype: DType) -> Self {
        Self::Quantized { table, dtype }
    }

    /// The table as the GGUF loader holds it: gathered from where it lies when
    /// a kernel can, materialised when none can.
    pub fn from_gguf(weight: &LinearWeight, device: &Device, dtype: DType) -> Result<Self> {
        match weight {
            LinearWeight::Candle { tensor, .. } => {
                if Self::can_gather(tensor.dtype()) {
                    Ok(Self::quantized(tensor.clone(), dtype))
                } else {
                    Self::from_qtensor(tensor, device, dtype)
                }
            }
            LinearWeight::Owned(table) => {
                #[cfg(feature = "metal")]
                {
                    Ok(Self::Owned {
                        table: table.clone(),
                        dtype,
                    })
                }
                #[cfg(not(feature = "metal"))]
                match *table {}
            }
        }
    }

    /// Whether rows can be gathered from a table of this type without
    /// materialising it. Two of GGUF's types have no gather kernel, and a table
    /// in one of those has to be dequantized as before.
    pub fn can_gather(dtype: candle_core::quantized::GgmlDType) -> bool {
        use candle_core::quantized::GgmlDType as G;
        !matches!(dtype, G::Q8_1 | G::Q8K)
    }

    pub fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        let (batch, seq) = tokens.dims2()?;
        let flat = tokens.flatten_all()?;
        match self {
            Self::Dense { weight } => {
                let hidden = weight.dims()[1];
                weight.index_select(&flat, 0)?.reshape((batch, seq, hidden))
            }
            Self::Quantized { table, dtype } => {
                let hidden = table.shape().dims()[1];
                let rows = table.embedding(&flat)?.to_dtype(*dtype)?;
                rows.reshape((batch, seq, hidden))
            }
            Self::Owned { table, dtype } => {
                #[cfg(feature = "metal")]
                {
                    let rows =
                        super::metal_ops::mpp_owned_gather(&flat, table)?.to_dtype(*dtype)?;
                    rows.reshape((batch, seq, table.dims().1))
                }
                #[cfg(not(feature = "metal"))]
                {
                    let _ = dtype;
                    match *table {}
                }
            }
        }
    }

    pub fn from_qtensor(qtensor: &QTensor, device: &Device, dtype: DType) -> Result<Self> {
        let weight = qtensor.dequantize(device)?.to_dtype(dtype)?;
        Ok(Self::new(weight))
    }
}
pub struct Linear {
    weight_t: Tensor,
    bias: Option<Tensor>,
}

fn matmul_with_bias(x: &Tensor, weight_t: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    let mm = |x2: &Tensor| -> Result<Tensor> {
        if let Some(y) = super::metal_ops::maybe_mpp_matmul(x2, weight_t)? {
            return Ok(y);
        }
        if let Some(y) = super::metal_ops::maybe_bf16_gemv(x2, weight_t, x2.dtype())? {
            return Ok(y);
        }
        x2.matmul(weight_t)
    };
    #[cfg(not(feature = "metal"))]
    let mm = |x2: &Tensor| x2.matmul(weight_t);

    let out = if x.rank() > 2 {
        let original_dims = x.dims().to_vec();
        let in_features = *original_dims.last().unwrap();
        let batch_flat: usize = original_dims[..original_dims.len() - 1].iter().product();
        let o = mm(&x.reshape((batch_flat, in_features))?)?;
        let out_features = o.dim(1)?;
        let mut new_dims = original_dims;
        *new_dims.last_mut().unwrap() = out_features;
        o.reshape(new_dims)?
    } else {
        mm(x)?
    };

    match bias {
        Some(b) => out.broadcast_add(b),
        None => Ok(out),
    }
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        let weight_t = weight.t()?;
        Ok(Self { weight_t, bias })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        matmul_with_bias(x, &self.weight_t, self.bias.as_ref())
    }
}

pub struct Fp8Linear {
    weight: Tensor,
    scale_inv: Option<Tensor>,
    bias: Option<Tensor>,
}

impl Fp8Linear {
    pub fn new(weight: Tensor, scale_inv: Option<Tensor>, bias: Option<Tensor>) -> Self {
        Self {
            weight,
            scale_inv,
            bias,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // candle 0.11 ships no Metal cast kernels for F8E4M3; widen through
        // the dedicated kernel there, and candle's native cast on CPU.
        #[cfg(feature = "metal")]
        let mut weight_f32 = if self.weight.device().is_metal() {
            super::metal_ops::cast_f8e4m3_to_f32(&self.weight)?
        } else {
            self.weight.to_dtype(DType::F32)?
        };
        #[cfg(not(feature = "metal"))]
        let mut weight_f32 = self.weight.to_dtype(DType::F32)?;

        if let Some(scale_inv) = &self.scale_inv {
            let scale_inv_f32 = if scale_inv.dtype() == DType::F32 {
                scale_inv.clone()
            } else {
                scale_inv.to_dtype(DType::F32)?
            };

            let scale_for_mul = match scale_inv_f32.rank() {
                2 => scale_inv_f32,
                1 => {
                    let out_features = weight_f32.dim(0)?;
                    let n = scale_inv_f32.dim(0)?;
                    if n == out_features {
                        scale_inv_f32.reshape((out_features, 1))?
                    } else if n == 1 {
                        scale_inv_f32.reshape((1, 1))?
                    } else {
                        candle_core::bail!(
                            "invalid FP8 scale_inv shape {:?}: expected [out_features, 1], [out_features], or scalar",
                            scale_inv_f32.shape().dims()
                        )
                    }
                }
                0 => scale_inv_f32,
                _ => {
                    candle_core::bail!(
                        "invalid FP8 scale_inv rank {}: expected rank 0, 1, or 2",
                        scale_inv_f32.rank()
                    )
                }
            };

            weight_f32 = apply_scale_inv(&weight_f32, &scale_for_mul)?;
        }

        let weight_t = weight_f32.to_dtype(x.dtype())?.t()?;
        matmul_with_bias(x, &weight_t, self.bias.as_ref())
    }
}

pub fn silu(x: &Tensor) -> Result<Tensor> {
    x.silu()
}

pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    x.gelu()
}

pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    ((x.neg()?.exp()? + 1.0)?).recip()
}

/// Softmax over the last dimension, in the dtype of `x`.
///
/// Half-precision rows are widened to F32 for the exponentials and their sum
/// and narrowed at the end, as the fused Metal kernel does internally. Summed
/// in BF16 the denominator stops growing once it is 256 times a term, so a row
/// over a few hundred keys comes out with weights that do not add up to one.
pub fn softmax_last_dim(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if x.device().is_metal() {
        let x_c = x.contiguous()?;
        return super::metal_ops::softmax_fused(&x_c);
    }
    let dtype = x.dtype();
    let half = matches!(dtype, DType::BF16 | DType::F16);
    let x = if half {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let max = x.max_keepdim(candle_core::D::Minus1)?;
    let x = x.broadcast_sub(&max)?;
    let exp_x = x.exp()?;
    let sum = exp_x.sum_keepdim(candle_core::D::Minus1)?;
    let probs = exp_x.broadcast_div(&sum)?;
    if half {
        probs.to_dtype(dtype)
    } else {
        Ok(probs)
    }
}

/// A quantized linear layer over GGUF `QTensor` weights.
///
/// Small batches go to candle's `QMatMul`, which is memory bound down to a
/// single token and serves decode. Large batches go to the staged TensorOps
/// GEMM when the loader produced a [`StagedWeight`] for this weight: it reads
/// the same buffer, takes the activations in their own dtype instead of
/// through an F32 copy, and dequantizes one tile at a time on the way to the
/// tensor units. An optional `bias` is added and the output is produced in
/// `out_dtype`.
pub struct QLinear {
    inner: GgufMatmul,
    staged: Option<StagedWeight>,
    bias: Option<Tensor>,
    out_dtype: DType,
}

/// Who multiplies by the weight: candle, or this crate's kernels alone for a
/// weight candle cannot hold.
enum GgufMatmul {
    Candle(QMatMul),
    Owned(StagedWeight),
    /// A float weight, transposed and in BF16, multiplied as a safetensors
    /// model's is.
    Dense(Tensor),
}

impl QLinear {
    pub fn from_arc_with_bias(
        qtensor: Arc<QTensor>,
        bias: Option<Tensor>,
        out_dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            inner: GgufMatmul::Candle(QMatMul::from_arc(qtensor)?),
            staged: None,
            bias,
            out_dtype,
        })
    }

    /// A layer over a weight as the GGUF loader holds it, in either form.
    pub fn from_gguf(weight: LinearWeight, bias: Option<Tensor>, out_dtype: DType) -> Result<Self> {
        match weight {
            LinearWeight::Candle { tensor, .. } if Self::runs_dense(&tensor, out_dtype) => {
                let weight = tensor.dequantize(&tensor.device())?.to_dtype(DType::BF16)?;
                Ok(Self {
                    inner: GgufMatmul::Dense(weight.t()?),
                    staged: None,
                    bias,
                    out_dtype,
                })
            }
            LinearWeight::Candle { tensor, staged } => {
                Ok(Self::from_arc_with_bias(tensor, bias, out_dtype)?.with_staged(staged))
            }
            LinearWeight::Owned(w) => Ok(Self {
                inner: GgufMatmul::Owned(w),
                staged: None,
                bias,
                out_dtype,
            }),
        }
    }

    /// Whether a weight is stored as floats on Metal.
    /// Candle multiplies such a weight in half precision with a GEMM whose
    /// rounding follows the row count, so a prompt read cold and its last
    /// token recomputed from the cache disagreed in the second decimal of a
    /// logprob; the kernels of the safetensors path give a row the same bits
    /// in any batch.
    fn runs_dense(tensor: &QTensor, out_dtype: DType) -> bool {
        use candle_core::quantized::GgmlDType as G;
        matches!(out_dtype, DType::BF16 | DType::F32)
            && tensor.device().is_metal()
            && tensor.rank() == 2
            && matches!(tensor.dtype(), G::F16 | G::BF16 | G::F32)
    }

    /// Attaches the handle the staged GEMM reads this weight through, when the
    /// loader produced one.
    pub fn with_staged(mut self, staged: Option<StagedWeight>) -> Self {
        self.staged = staged;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let original_dims = x.dims().to_vec();
        let in_features = *original_dims.last().unwrap();
        let batch_flat: usize = original_dims[..original_dims.len() - 1].iter().product();

        let inner = match &self.inner {
            GgufMatmul::Candle(inner) => inner,
            GgufMatmul::Dense(weight_t) if self.out_dtype == x.dtype() => {
                return matmul_with_bias(x, weight_t, self.bias.as_ref());
            }
            GgufMatmul::Dense(weight_t) => {
                let x_2d = x.reshape((batch_flat, in_features))?;
                #[cfg(feature = "metal")]
                {
                    use super::metal_ops::{GGUF_BATCH_MAX, bf16_gemv};
                    let mut chunks = Vec::with_capacity(batch_flat.div_ceil(GGUF_BATCH_MAX));
                    for start in (0..batch_flat).step_by(GGUF_BATCH_MAX) {
                        let rows = x_2d.narrow(0, start, GGUF_BATCH_MAX.min(batch_flat - start))?;
                        match bf16_gemv(&rows.contiguous()?, weight_t, self.out_dtype)? {
                            Some(out) => chunks.push(out),
                            None => break,
                        }
                    }
                    if chunks.len() * GGUF_BATCH_MAX >= batch_flat {
                        return self.finish(Tensor::cat(&chunks, 0)?, &original_dims);
                    }
                }
                return self.finish(x_2d.matmul(weight_t)?, &original_dims);
            }
            GgufMatmul::Owned(w) => {
                #[cfg(feature = "metal")]
                {
                    let x_2d = x.reshape((batch_flat, in_features))?;
                    let out = super::metal_ops::mpp_owned_matmul(&x_2d, w)?;
                    return self.finish(out, &original_dims);
                }
                #[cfg(not(feature = "metal"))]
                match *w {}
            }
        };

        #[cfg(feature = "metal")]
        if let Some(staged) = &self.staged {
            let x_2d = x.reshape((batch_flat, in_features))?;
            if let Some(out) =
                super::metal_ops::maybe_staged_quant_matmul(&x_2d, staged, self.out_dtype)?
            {
                return self.finish(out, &original_dims);
            }
        }

        let x_f32_owned;
        let x_f32: &Tensor = if x.dtype() != DType::F32 {
            x_f32_owned = x.to_dtype(DType::F32)?;
            &x_f32_owned
        } else {
            x
        };
        let x_2d = if x_f32.rank() > 2 {
            x_f32.reshape((batch_flat, in_features))?
        } else {
            x_f32.clone()
        };
        let out = candle_core::Module::forward(inner, &x_2d)?;
        self.finish(out, &original_dims)
    }

    /// Gives `out` the leading dimensions of the input, the output dtype and
    /// the bias.
    fn finish(&self, out: Tensor, original_dims: &[usize]) -> Result<Tensor> {
        let out = if original_dims.len() > 2 {
            let out_features = out.dim(candle_core::D::Minus1)?;
            let mut new_dims = original_dims.to_vec();
            *new_dims.last_mut().unwrap() = out_features;
            out.reshape(new_dims)?
        } else {
            out
        };
        let out = if out.dtype() != self.out_dtype {
            out.to_dtype(self.out_dtype)?
        } else {
            out
        };
        match &self.bias {
            Some(b) => out.broadcast_add(b),
            None => Ok(out),
        }
    }
}

/// A resident packed-int linear layer (AWQ / GPTQ) for Metal.
///
/// Runs the W4A16 / W8A16 fused kernels directly on the packed `qweight` +
/// `qzeros` + `scales`, with bit width `bits` (4 or 8). `pack_dim` records the
/// layout: AWQ packs along out-features (`PackDim::Out`), GPTQ along in-features
/// (`PackDim::In`).
#[cfg(feature = "metal")]
pub struct PackedQuantLinear {
    qweight: Tensor,
    qzeros: Tensor,
    scales: Tensor,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
    bits: u32,
    pack_dim: PackDim,
    /// The dtype the layer answers in: the scales' dtype, or F32 for the
    /// vocabulary projection, whose logits then skip the BF16 rounding that
    /// lands tokens on exact ties.
    out_dtype: DType,
}

#[cfg(feature = "metal")]
impl PackedQuantLinear {
    pub fn new(raw: AwqRawTensors, bias: Option<Tensor>, dtype: DType) -> Result<Self> {
        if !matches!(raw.bits, 4 | 8) {
            candle_core::bail!("PackedQuantLinear: bits must be 4 or 8, got {}", raw.bits,);
        }
        let qzeros = raw
            .qzeros
            .ok_or_else(|| candle_core::Error::Msg("PackedQuantLinear: qzeros missing".into()))?;
        let pack_factor = 32usize / raw.bits as usize;
        let (qw_dim0, qw_dim1) = raw.qweight.dims2()?;
        let (in_features, out_features) = match raw.pack_dim {
            // AWQ: qweight = [in_features, out_features / pack_factor]
            PackDim::Out => (qw_dim0, qw_dim1 * pack_factor),
            // GPTQ: qweight = [in_features / pack_factor, out_features]
            PackDim::In => (qw_dim0 * pack_factor, qw_dim1),
        };
        let (_groups, scales_out) = raw.scales.dims2()?;
        if scales_out != out_features {
            candle_core::bail!(
                "PackedQuantLinear: scales out_features {scales_out} != derived {out_features}"
            );
        }
        let scales = raw.scales.to_dtype(dtype)?;
        Ok(Self {
            qweight: raw.qweight,
            qzeros,
            scales,
            bias,
            in_features,
            out_features,
            bits: raw.bits,
            pack_dim: raw.pack_dim,
            out_dtype: dtype,
        })
    }

    /// The layer answering in `out_dtype` rather than in the scales' dtype.
    pub fn with_out_dtype(mut self, out_dtype: DType) -> Self {
        self.out_dtype = out_dtype;
        self
    }

    fn gemv_max_m(&self) -> usize {
        match self.pack_dim {
            PackDim::Out => 16,
            PackDim::In => 32,
        }
    }

    fn chunked_batch_gemv(&self, x_2d: &Tensor, m: usize) -> Result<Tensor> {
        let gemv = |xc: &Tensor| match self.pack_dim {
            PackDim::Out => super::metal_ops::wna16_matmul_to(
                xc,
                &self.qweight,
                &self.qzeros,
                &self.scales,
                self.bits,
                self.out_dtype,
            ),
            PackDim::In => super::metal_ops::gptq_matmul_to(
                xc,
                &self.qweight,
                &self.qzeros,
                &self.scales,
                self.bits,
                self.out_dtype,
            ),
        };
        if m <= 8 {
            return gemv(x_2d);
        }
        let mut parts = Vec::with_capacity(m.div_ceil(8));
        let mut row = 0;
        while row < m {
            let rows = (m - row).min(8);
            parts.push(gemv(&x_2d.narrow(0, row, rows)?)?);
            row += rows;
        }
        Tensor::cat(&parts, 0)
    }

    /// The kernel family follows the phase of the forward (see
    /// [`crate::common::phase`]), as the GGUF path's does: a decode step of
    /// up to the gemv's row count takes the fused gemv in chunks of eight
    /// rows, the same reduction alone or in a batch, and a prefill takes the
    /// TensorOps GEMM whatever its row count, except the F32 vocabulary
    /// projection, which keeps the gemv in chunks of eight rows however many
    /// sequences finish their prefill together, so a first token gets the
    /// logits its successors get. Outside the engine the row count alone
    /// decides.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let in_features = *dims.last().unwrap();
        if in_features != self.in_features {
            candle_core::bail!(
                "PackedQuantLinear: input last dim {in_features} != in_features {}",
                self.in_features
            );
        }
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x_2d = x.reshape((m, in_features))?.contiguous()?;
        let prefill = super::phase::current() == Some(super::phase::Phase::Prefill);

        let gemv = if prefill {
            self.out_dtype == DType::F32
        } else {
            m <= self.gemv_max_m()
        };
        let y_2d = if gemv {
            self.chunked_batch_gemv(&x_2d, m)?
        } else if let Some(y) = super::metal_ops::maybe_mpp_quant_matmul(
            &x_2d,
            &self.qweight,
            &self.qzeros,
            &self.scales,
            self.bits,
            self.pack_dim,
        )? {
            y
        } else {
            let w = match (self.pack_dim, self.bits) {
                (PackDim::Out, 8) => {
                    super::metal_ops::dequantize_w8(&self.qweight, &self.qzeros, &self.scales)?
                }
                (PackDim::Out, _) => {
                    super::metal_ops::dequantize_w4(&self.qweight, &self.qzeros, &self.scales)?
                }
                (PackDim::In, bits) => super::metal_ops::dequantize_gptq_packed(
                    &self.qweight,
                    &self.qzeros,
                    &self.scales,
                    bits,
                )?,
            };
            match super::metal_ops::maybe_mpp_matmul(&x_2d, &w)? {
                Some(y) => y,
                None => x_2d.matmul(&w)?,
            }
        };
        let y_2d = if y_2d.dtype() == self.out_dtype {
            y_2d
        } else {
            y_2d.to_dtype(self.out_dtype)?
        };

        let mut out_dims = dims;
        *out_dims.last_mut().unwrap() = self.out_features;
        let y = y_2d.reshape(out_dims)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

pub enum AnyLinear {
    Float(Linear),
    Fp8(Fp8Linear),
    Quantized(QLinear),
    #[cfg(feature = "metal")]
    PackedQuant(PackedQuantLinear),
}

impl AnyLinear {
    /// A packed-quant layer answering in `out_dtype`; the other kinds keep
    /// theirs.
    #[cfg(feature = "metal")]
    pub fn with_out_dtype(self, out_dtype: DType) -> Self {
        match self {
            Self::PackedQuant(p) => Self::PackedQuant(p.with_out_dtype(out_dtype)),
            other => other,
        }
    }

    pub fn from_weight(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        Self::from_weight_with_scale_inv(weight, None, bias)
    }

    pub fn from_weight_with_scale_inv(
        weight: Tensor,
        scale_inv: Option<Tensor>,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        if weight.dtype() == DType::F8E4M3 {
            Ok(Self::Fp8(Fp8Linear::new(weight, scale_inv, bias)))
        } else {
            Ok(Self::Float(Linear::new(weight, bias)?))
        }
    }

    #[cfg(any(feature = "metal", test))]
    pub fn from_awq(
        raw: &AwqRawTensors,
        bias: Option<Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        #[cfg(feature = "metal")]
        if device.is_metal() && matches!(dtype, DType::F16 | DType::BF16) {
            let resident = raw
                .to_device(device)
                .map_err(|e| candle_core::Error::Msg(format!("AWQ to Metal failed: {e:#}")))?;
            return Ok(Self::PackedQuant(PackedQuantLinear::new(
                resident, bias, dtype,
            )?));
        }
        let weight = dequantize_awq(raw, device, dtype)
            .map_err(|e| candle_core::Error::Msg(format!("AWQ dequantization failed: {e:#}")))?;
        Ok(Self::Float(Linear::new(weight, bias)?))
    }

    pub fn from_quant(
        raw: &QuantWeight,
        bias: Option<Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        #[cfg(feature = "metal")]
        if device.is_metal() && matches!(dtype, DType::F16 | DType::BF16) {
            let resident = raw.to_device(device).map_err(|e| {
                candle_core::Error::Msg(format!("packed-quant to Metal failed: {e:#}"))
            })?;
            return Ok(Self::PackedQuant(PackedQuantLinear::new(
                resident, bias, dtype,
            )?));
        }
        let weight = dequantize_quant(raw, device, dtype).map_err(|e| {
            candle_core::Error::Msg(format!("packed-quant dequantization failed: {e:#}"))
        })?;
        Ok(Self::Float(Linear::new(weight, bias)?))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Float(l) => l.forward(x),
            Self::Fp8(l) => l.forward(x),
            Self::Quantized(q) => q.forward(x),
            #[cfg(feature = "metal")]
            Self::PackedQuant(q) => q.forward(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Probe, not a contract: which operations candle's CUDA backend runs on
    /// an F8E4M3 tensor. With candle 0.11.1 every one fails with "named symbol
    /// not found" (kernels compiled as `cast_f8_e4m3_f32`, looked up as
    /// `cast_f8e4m3_f32`), which is why FP8 checkpoints are widened on the CPU
    /// at load. Run on a card after a candle upgrade with
    /// `cargo test --features cuda fp8_cuda_op_probe -- --ignored --nocapture`.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn fp8_cuda_op_probe() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let wide = Tensor::rand(-1f32, 1f32, (8, 16), &Device::Cpu)?;
        let cpu = wide.to_dtype(DType::F8E4M3)?;
        let w = cpu.to_device(&device)?;
        let ids = Tensor::new(&[1u32, 3], &device)?;
        let scale = Tensor::new(&[0.5f32], &device)?;
        let report = |name: &str, r: Result<Tensor>| match r
            .and_then(|t| t.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>())
        {
            Ok(v) => println!("fp8 probe: {name:<28} ok ({v:.3})"),
            Err(e) => println!("fp8 probe: {name:<28} FAILED {e}"),
        };
        report("to_dtype F32", w.to_dtype(DType::F32));
        report("to_dtype BF16", w.to_dtype(DType::BF16));
        report(
            "to_dtype F32 then BF16",
            w.to_dtype(DType::F32).and_then(|t| t.to_dtype(DType::BF16)),
        );
        report("t contiguous", w.t().and_then(|t| t.contiguous()));
        report(
            "narrow contiguous",
            w.narrow(1, 2, 4).and_then(|t| t.contiguous()),
        );
        report("copy", w.copy());
        report("cat dim 0", Tensor::cat(&[&w, &w], 0));
        report("cat dim 1", Tensor::cat(&[&w, &w], 1));
        report("index_select", w.index_select(&ids, 0));
        report("reshape", w.reshape((16, 8)));
        report("zeros_like", w.zeros_like());
        report("affine", w.affine(1.0, 0.0));
        report(
            "broadcast_mul F32 scale",
            w.to_dtype(DType::F32).and_then(|t| t.broadcast_mul(&scale)),
        );
        report(
            "f32 to fp8 on device",
            wide.to_device(&device)
                .and_then(|t| t.to_dtype(DType::F8E4M3)),
        );
        let x = Tensor::rand(-1f32, 1f32, (2, 3, 16), &device)?.to_dtype(DType::BF16)?;
        report(
            "Fp8Linear forward",
            Fp8Linear::new(w.clone(), Some(scale.clone()), None).forward(&x),
        );
        report(
            "Fp8Linear scalar scale",
            Fp8Linear::new(w.clone(), Some(scale.reshape(())?), None).forward(&x),
        );
        Ok(())
    }

    /// Contract: the softmax of a half-precision row is the F32 softmax of
    /// the same values, rounded once, so its weights add up to one however
    /// many keys the row has.
    ///
    /// Summed in BF16, 2048 equal terms stop at 256 and every weight comes
    /// out eight times too large.
    #[test]
    fn a_half_precision_softmax_is_the_f32_one_rounded() -> Result<()> {
        let device = Device::Cpu;
        let keys = 2048;
        let values: Vec<f32> = (0..keys).map(|i| ((i * 37) % 11) as f32 * 0.25).collect();
        let wide = Tensor::from_vec(values, (1, keys), &device)?;
        let half = wide.to_dtype(DType::BF16)?;

        let got = softmax_last_dim(&half)?;
        assert_eq!(got.dtype(), DType::BF16);
        let want = softmax_last_dim(&half.to_dtype(DType::F32)?)?.to_dtype(DType::BF16)?;
        let got = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let want = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got, want);
        let total: f32 = got.iter().sum();
        assert!((total - 1.0).abs() < 0.01, "weights add up to {total}");
        Ok(())
    }

    /// Contract: a GGUF weight stored as floats is multiplied by the kernels
    /// a safetensors weight is, so a row gets the bits that path gives it at
    /// any row count, and the vocabulary projection answers in F32.
    #[cfg(feature = "metal")]
    #[test]
    fn a_float_gguf_weight_multiplies_as_a_safetensors_weight() {
        use candle_core::quantized::GgmlDType;
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let (n, k) = (96usize, 256usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
            .collect();
        let w = Tensor::from_vec(w, (n, k), &dev).unwrap();
        let dense = Linear::new(w.to_dtype(DType::BF16).unwrap(), None).unwrap();
        let bits = |t: &Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        for stored in [GgmlDType::F16, GgmlDType::F32] {
            let weight = || LinearWeight::Candle {
                tensor: Arc::new(QTensor::quantize(&w, stored).unwrap()),
                staged: None,
            };
            let layer = QLinear::from_gguf(weight(), None, DType::BF16).unwrap();
            let head = QLinear::from_gguf(weight(), None, DType::F32).unwrap();
            for m in [1usize, 9, 200] {
                let x: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
                let x = Tensor::from_vec(x, (1, m, k), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let out = layer.forward(&x).unwrap();
                assert_eq!(out.dtype(), DType::BF16);
                assert_eq!(
                    bits(&out),
                    bits(&dense.forward(&x).unwrap()),
                    "{stored:?} m={m}"
                );
                assert_eq!(head.forward(&x).unwrap().dtype(), DType::F32);
            }
            let rows: Vec<f32> = (0..20 * k)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.07)
                .collect();
            let rows = Tensor::from_vec(rows, (20, k), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let together = bits(&head.forward(&rows).unwrap());
            for r in 0..20 {
                let alone = bits(&head.forward(&rows.narrow(0, r, 1).unwrap()).unwrap());
                assert_eq!(alone, together[r * n..(r + 1) * n], "{stored:?} row {r}");
            }
        }
    }

    /// Contract: a layer over a weight candle cannot hold answers through this
    /// crate's kernels alone, on a three-dimensional input, in the output
    /// dtype, with its bias, and agrees with the CPU reference decoder to the
    /// precision of a BF16 path.
    #[cfg(feature = "metal")]
    #[test]
    fn a_weight_candle_cannot_hold_answers_through_the_engine_s_kernels() {
        use crate::common::metal_ops::owned_weights::{dense, synthetic};
        use crate::common::metal_ops::{StagedWeight, WeightKind};
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !crate::common::metal_ops::mpp_owned_kernels_available(md.device()) {
            return;
        }
        let (n, k) = (192usize, 512usize);
        let kind = WeightKind::Iq4Xs;
        let bytes = synthetic(kind, n, k, 3);
        let w = Tensor::from_vec(dense(kind, &bytes, n, k), (n, k), &Device::Cpu).unwrap();
        let bias: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.1).collect();
        let bias_t = Tensor::from_vec(bias, n, &Device::Cpu).unwrap();
        let buffer = md.new_buffer_with_data(&bytes).unwrap();
        let staged = StagedWeight::of_kind(buffer, kind, &[n, k]).unwrap();
        let layer = QLinear::from_gguf(
            LinearWeight::Owned(staged),
            Some(
                bias_t
                    .to_device(&dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap(),
            ),
            DType::BF16,
        )
        .unwrap();

        for m in [1usize, 9, 200] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let x_bf = Tensor::from_vec(x, (1, m, k), &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let atteso = x_bf
                .to_dtype(DType::F32)
                .unwrap()
                .reshape((m, k))
                .unwrap()
                .matmul(&w.t().unwrap())
                .unwrap()
                .broadcast_add(&bias_t)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let out = layer.forward(&x_bf.to_device(&dev).unwrap()).unwrap();
            assert_eq!(out.dims(), [1, m, n], "m={m}: shape");
            assert_eq!(out.dtype(), DType::BF16, "m={m}: dtype");
            let ottenuto = out
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let peak = atteso.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
            let worst = atteso
                .iter()
                .zip(&ottenuto)
                .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(
                worst / peak < 0.02,
                "m={m}: relative error {}",
                worst / peak
            );
        }
    }

    /// Contract: a quantized linear answers the same with and without the
    /// staged handle, on both sides of the batch-size threshold and on a
    /// three-dimensional input.
    ///
    /// The handle changes which kernel runs, never what comes out. Below the
    /// threshold the two share candle's path outright; above it the staged
    /// GEMM reads the same buffer, so the outputs have to agree to the
    /// precision of a BF16 activation path against an F32 one.
    #[cfg(feature = "metal")]
    #[test]
    fn a_staged_handle_changes_the_kernel_and_not_the_answer() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        use candle_core::quantized::GgmlDType;
        let (n, k) = (192usize, 512usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let w32 = Tensor::from_vec(w, (n, k), &dev).unwrap();
        let bytes = candle_core::quantized::QTensor::quantize(&w32, GgmlDType::Q4K)
            .unwrap()
            .data()
            .unwrap()
            .into_owned();
        let (qt, staged) = crate::common::gguf_weights::qtensor_with_staged(
            GgmlDType::Q4K,
            &bytes,
            vec![n, k],
            &dev,
        )
        .unwrap();
        assert!(
            staged.is_some(),
            "a Q4_K weight with whole-block rows is stageable"
        );
        let qt = Arc::new(qt);
        let plain = QLinear::from_arc_with_bias(qt.clone(), None, DType::BF16).unwrap();
        let routed = QLinear::from_arc_with_bias(qt, None, DType::BF16)
            .unwrap()
            .with_staged(staged);

        for m in [1usize, 8, super::super::metal_ops::MPP_GEMM_MIN_M, 200] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let x = Tensor::from_vec(x, (1, m, k), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let a = plain.forward(&x).unwrap();
            let b = routed.forward(&x).unwrap();
            assert_eq!(a.dims(), b.dims(), "m={m}: shape");
            assert_eq!(b.dtype(), DType::BF16, "m={m}: output dtype");
            let a = a
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = b
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let peak = a.iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-6);
            let worst = a
                .iter()
                .zip(&b)
                .fold(0f32, |acc, (x, y)| acc.max((x - y).abs()));
            assert!(
                worst / peak < 0.02,
                "m={m}: relative error {} between the two paths",
                worst / peak
            );
        }
    }

    /// Contract: gathering rows from the quantized table gives what
    /// materialising it and indexing would have given.
    ///
    /// The table stays quantized because materialising a vocabulary-sized one
    /// costs its dense size for the life of the process, two gigabytes on the
    /// checkpoint that motivated this, and five seconds of the load to build.
    /// That is only worth having if the rows come back the same.
    #[test]
    fn gathering_from_a_quantized_table_matches_materialising_it() {
        use candle_core::quantized::{GgmlDType, QTensor};
        let dev = Device::Cpu;
        let (vocab, hidden) = (512usize, 256usize);
        let valori: Vec<f32> = (0..vocab * hidden)
            .map(|i| ((i % 91) as f32 - 45.0) * 0.017)
            .collect();
        let denso = Tensor::from_vec(valori, (vocab, hidden), &dev).unwrap();
        for gtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let qt = std::sync::Arc::new(QTensor::quantize(&denso, gtype).unwrap());
            let materializzato = Embedding::from_qtensor(&qt, &dev, DType::F32).unwrap();
            let quantizzato = Embedding::quantized(qt.clone(), DType::F32);
            assert!(
                Embedding::can_gather(gtype),
                "{gtype:?} should be gatherable"
            );

            let ids = Tensor::from_vec(vec![0u32, 7, 63, 200, 511, 1], (1, 6), &dev).unwrap();
            let flat = |e: &Embedding| -> Vec<f32> {
                e.forward(&ids)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            assert_eq!(
                flat(&quantizzato),
                flat(&materializzato),
                "{gtype:?}: the gathered rows differ from the materialised ones"
            );
        }
    }

    // Repro for the candle-metal-kernels 0.10.2 command-buffer-pool data race
    // (root cause of intermittent Metal gibberish). Each thread runs the same
    // deterministic chain, so any divergence/NaN is the race. Proven on M5:
    // 8 threads + POOL_SIZE=5 -> corruption; POOL_SIZE=1 -> 64/64 identical.
    //   RUN_POOL_REPRO=1 POOL_REPRO_THREADS=8 cargo test --release \
    //     metal_pool_ordering_race_repro --features metal -- --nocapture
    #[cfg(feature = "metal")]
    #[test]
    fn metal_pool_ordering_race_repro() -> Result<()> {
        if std::env::var("RUN_POOL_REPRO").is_err() {
            return Ok(());
        }
        let dev = Device::new_metal(0)?;
        // One deterministic chain alternating candle matmul and this repo's custom
        // Metal rms_norm. Same input/ops every time => identical result, so any
        // divergence is the race.
        let chain = |dev: &Device| -> Result<f32> {
            let mk = |rows: usize, cols: usize, seed: usize| -> Result<Tensor> {
                let v: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i + seed) % 7) as f32 - 3.0) * 0.02)
                    .collect();
                Tensor::from_vec(v, (rows, cols), dev)?.to_dtype(DType::BF16)
            };
            let (h_dim, id) = (2560usize, 9728usize);
            let wq = mk(h_dim, h_dim, 1)?;
            let wg = mk(id, h_dim, 3)?;
            let wd = mk(h_dim, id, 5)?;
            let nw: Vec<f32> = (0..h_dim).map(|i| 0.5 + ((i % 5) as f32) * 0.1).collect();
            let norm_w = Tensor::from_vec(nw, h_dim, dev)?.to_dtype(DType::BF16)?;
            let mut h = mk(8, h_dim, 9)?;
            for _ in 0..60 {
                let a = h.matmul(&wq.t()?)?.contiguous()?;
                let a = crate::common::metal_ops::rms_norm_fused(&a, &norm_w, 1e-6)?;
                let g = a.matmul(&wg.t()?)?;
                let d = g.matmul(&wd.t()?)?.contiguous()?;
                h = crate::common::metal_ops::rms_norm_fused(
                    &(h + d)?.contiguous()?,
                    &norm_w,
                    1e-6,
                )?;
            }
            h.to_dtype(DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()
        };

        let n_threads: usize = std::env::var("POOL_REPRO_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);

        if n_threads <= 1 {
            eprintln!("POOL_REPRO single sumabs={}", chain(&dev)?);
            return Ok(());
        }

        // Many threads share ONE Metal device (mirrors the server: multiple
        // threads hitting candle's command-buffer pool concurrently).
        let handles: Vec<_> = (0..n_threads)
            .map(|_| {
                let d = dev.clone();
                std::thread::spawn(move || chain(&d).unwrap_or(f32::NAN))
            })
            .collect();
        let results: Vec<f32> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let first = results[0];
        let all_equal = results.iter().all(|&r| r == first);
        eprintln!("POOL_REPRO threads={n_threads} all_equal={all_equal} results={results:?}");
        Ok(())
    }

    #[test]
    fn any_linear_from_awq_matches_reference_linear() -> Result<()> {
        use crate::common::awq::{AWQ_PACK_FACTOR, AWQ_PACK_ORDER, AwqRawTensors};

        let device = Device::Cpu;
        let in_features = 4;
        let out_features = 8;
        let group_size = 2;
        let groups = in_features / group_size;
        let packed_out = out_features / AWQ_PACK_FACTOR;

        let mut iweight: Vec<Vec<u8>> = Vec::with_capacity(in_features);
        for i in 0..in_features {
            iweight.push(
                (0..out_features)
                    .map(|j| ((i * 5 + j) & 0xF) as u8)
                    .collect(),
            );
        }
        let izero: Vec<Vec<u8>> = (0..groups)
            .map(|g| (0..out_features).map(|j| ((g + j) & 0xF) as u8).collect())
            .collect();
        let scales: Vec<f32> = (0..groups)
            .flat_map(|g| (0..out_features).map(move |j| 0.05 * (g as f32 + 1.0) + 0.01 * j as f32))
            .collect();

        let mut qweight_words: Vec<u32> = vec![0; in_features * packed_out];
        for (i, row) in iweight.iter().enumerate().take(in_features) {
            for j in 0..packed_out {
                let mut word: u32 = 0;
                for (k, &offset) in AWQ_PACK_ORDER.iter().enumerate() {
                    let orig_col = j * AWQ_PACK_FACTOR + offset;
                    word |= (row[orig_col] as u32 & 0xF) << (4 * k as u32);
                }
                qweight_words[i * packed_out + j] = word;
            }
        }
        let mut qzero_words: Vec<u32> = vec![0; groups * packed_out];
        for (g, row) in izero.iter().enumerate().take(groups) {
            for j in 0..packed_out {
                let mut word: u32 = 0;
                for (k, &offset) in AWQ_PACK_ORDER.iter().enumerate() {
                    let orig_col = j * AWQ_PACK_FACTOR + offset;
                    word |= (row[orig_col] as u32 & 0xF) << (4 * k as u32);
                }
                qzero_words[g * packed_out + j] = word;
            }
        }

        let qweight = Tensor::from_vec(
            qweight_words
                .into_iter()
                .map(|w| w as i32)
                .collect::<Vec<_>>(),
            (in_features, packed_out),
            &device,
        )?;
        let qzeros = Tensor::from_vec(
            qzero_words
                .into_iter()
                .map(|w| w as i32)
                .collect::<Vec<_>>(),
            (groups, packed_out),
            &device,
        )?;
        let scales_t = Tensor::from_vec(scales.clone(), (groups, out_features), &device)?;

        let raw = AwqRawTensors::new_awq(4, qweight, qzeros, scales_t);
        let bias_vec: Vec<f32> = (0..out_features).map(|j| 0.1 * j as f32).collect();
        let bias = Tensor::from_vec(bias_vec.clone(), (out_features,), &device)?;
        let awq_linear = AnyLinear::from_awq(&raw, Some(bias.clone()), &device, DType::F32)?;

        // Build reference [out, in] weight from the unpacked int4 matrix.
        let mut ref_weight = vec![0f32; out_features * in_features];
        for i in 0..in_features {
            let g = i / group_size;
            for j in 0..out_features {
                let w = iweight[i][j] as i32 - izero[g][j] as i32;
                ref_weight[j * in_features + i] = w as f32 * scales[g * out_features + j];
            }
        }
        let ref_weight_t = Tensor::from_vec(ref_weight, (out_features, in_features), &device)?;
        let ref_linear = Linear::new(ref_weight_t, Some(bias))?;

        let x = Tensor::from_vec(
            (0..in_features)
                .map(|v| 0.1 * (v as f32) - 0.05)
                .collect::<Vec<_>>(),
            (1, in_features),
            &device,
        )?;
        let out_awq = awq_linear.forward(&x)?.to_vec2::<f32>()?;
        let out_ref = ref_linear.forward(&x)?.to_vec2::<f32>()?;

        for (a_row, r_row) in out_awq.iter().zip(out_ref.iter()) {
            for (a, r) in a_row.iter().zip(r_row.iter()) {
                assert!((a - r).abs() < 1e-6, "awq={a} ref={r}");
            }
        }
        Ok(())
    }

    #[test]
    fn any_linear_selects_fp8_variant_for_fp8_weights() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::from_vec(vec![0.5f32, -1.0, 1.5, 0.25], (2, 2), &device)?
            .to_dtype(DType::F8E4M3)?;

        let linear = AnyLinear::from_weight(weight, None)?;
        assert!(matches!(linear, AnyLinear::Fp8(_)));
        Ok(())
    }

    #[test]
    fn fp8_linear_matches_reference_dequant_path() -> Result<()> {
        let device = Device::Cpu;

        let weight_fp8 =
            Tensor::from_vec(vec![1.0f32, -2.0, 3.0, 0.5, -0.25, 2.5], (2, 3), &device)?
                .to_dtype(DType::F8E4M3)?;
        let scale_inv = Tensor::from_vec(vec![0.5f32, 2.0], (2, 1), &device)?;
        let bias = Tensor::from_vec(vec![0.1f32, -0.2], (2,), &device)?;
        let x = Tensor::from_vec(vec![0.75f32, -1.0, 0.25, 1.5, 0.5, -0.5], (2, 3), &device)?;

        let out = AnyLinear::from_weight_with_scale_inv(
            weight_fp8.clone(),
            Some(scale_inv.clone()),
            Some(bias.clone()),
        )?
        .forward(&x)?;

        let ref_weight = weight_fp8.to_dtype(DType::F32)?.broadcast_mul(&scale_inv)?;
        let expected = Linear::new(ref_weight, Some(bias))?.forward(&x)?;

        let out_vals = out.to_vec2::<f32>()?;
        let expected_vals = expected.to_vec2::<f32>()?;

        for (out_row, exp_row) in out_vals.iter().zip(expected_vals.iter()) {
            for (o, e) in out_row.iter().zip(exp_row.iter()) {
                assert!((o - e).abs() < 1e-5, "o={o}, e={e}");
            }
        }

        Ok(())
    }

    #[test]
    fn fp8_linear_accepts_rank1_per_row_scale_inv() -> Result<()> {
        let device = Device::Cpu;

        let weight_fp8 = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &device)?
            .to_dtype(DType::F8E4M3)?;
        let scale_inv_rank1 = Tensor::from_vec(vec![0.5f32, 2.0], (2,), &device)?;
        let x = Tensor::from_vec(vec![1.0f32, -1.0, 0.5, 2.0], (2, 2), &device)?;

        let out = AnyLinear::from_weight_with_scale_inv(
            weight_fp8.clone(),
            Some(scale_inv_rank1.clone()),
            None,
        )?
        .forward(&x)?;

        let ref_scale = scale_inv_rank1.reshape((2, 1))?;
        let ref_weight = weight_fp8.to_dtype(DType::F32)?.broadcast_mul(&ref_scale)?;
        let expected = Linear::new(ref_weight, None)?.forward(&x)?;

        let out_vals = out.to_vec2::<f32>()?;
        let expected_vals = expected.to_vec2::<f32>()?;
        for (out_row, exp_row) in out_vals.iter().zip(expected_vals.iter()) {
            for (o, e) in out_row.iter().zip(exp_row.iter()) {
                assert!((o - e).abs() < 1e-5, "o={o}, e={e}");
            }
        }

        Ok(())
    }

    #[test]
    fn fp8_linear_accepts_scalar_scale_inv() -> Result<()> {
        let device = Device::Cpu;

        let weight_fp8 = Tensor::from_vec(vec![1.0f32, -2.0, 0.25, 4.0], (2, 2), &device)?
            .to_dtype(DType::F8E4M3)?;
        let scalar_scale_inv = Tensor::from_vec(vec![0.5f32], (1,), &device)?;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, -1.0, 0.5], (2, 2), &device)?;

        let out = AnyLinear::from_weight_with_scale_inv(
            weight_fp8.clone(),
            Some(scalar_scale_inv.clone()),
            None,
        )?
        .forward(&x)?;

        let ref_weight = weight_fp8
            .to_dtype(DType::F32)?
            .broadcast_mul(&scalar_scale_inv)?;
        let expected = Linear::new(ref_weight, None)?.forward(&x)?;

        let out_vals = out.to_vec2::<f32>()?;
        let expected_vals = expected.to_vec2::<f32>()?;
        for (out_row, exp_row) in out_vals.iter().zip(expected_vals.iter()) {
            for (o, e) in out_row.iter().zip(exp_row.iter()) {
                assert!((o - e).abs() < 1e-5, "o={o}, e={e}");
            }
        }

        Ok(())
    }

    #[test]
    fn fp8_linear_rejects_invalid_rank1_scale_inv_shape() -> Result<()> {
        let device = Device::Cpu;

        let weight_fp8 = Tensor::from_vec(vec![1.0f32, -2.0, 0.25, 4.0], (2, 2), &device)?
            .to_dtype(DType::F8E4M3)?;
        let invalid_scale_inv = Tensor::from_vec(vec![0.5f32, 1.0, 2.0], (3,), &device)?;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, -1.0, 0.5], (2, 2), &device)?;

        let err = AnyLinear::from_weight_with_scale_inv(weight_fp8, Some(invalid_scale_inv), None)?
            .forward(&x)
            .expect_err("expected invalid rank-1 scale_inv shape to fail");
        assert!(
            err.to_string().contains("invalid FP8 scale_inv shape"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    #[test]
    fn fp8_linear_dequantizes_block_wise_scale_grid() -> Result<()> {
        let device = Device::Cpu;

        let weight_fp8 = Tensor::from_vec(
            (1..=16).map(|v| v as f32).collect::<Vec<_>>(),
            (4, 4),
            &device,
        )?
        .to_dtype(DType::F8E4M3)?;
        let scale_inv = Tensor::from_vec(vec![0.5f32, 2.0, 4.0, 0.25], (2, 2), &device)?;
        let x = Tensor::ones((1, 4), DType::F32, &device)?;

        let out = AnyLinear::from_weight_with_scale_inv(
            weight_fp8.clone(),
            Some(scale_inv.clone()),
            None,
        )?
        .forward(&x)?;

        let expanded = scale_inv
            .reshape((2, 1, 2, 1))?
            .broadcast_as((2, 2, 2, 2))?
            .contiguous()?
            .reshape((4, 4))?;
        let ref_weight = weight_fp8.to_dtype(DType::F32)?.mul(&expanded)?;
        let ref_out = x.matmul(&ref_weight.t()?)?;

        let diff = (out - ref_out)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "block-wise FP8 output diverged: {diff}");
        Ok(())
    }
}

#[cfg(all(test, feature = "metal"))]
mod packed_quant_phase_tests {
    use super::*;
    use crate::common::phase::{Phase, with_phase};

    fn layer(dev: &Device, out_dtype: DType) -> PackedQuantLinear {
        let (out_features, in_features) = (256usize, 512usize);
        let w: Vec<f32> = (0..out_features * in_features)
            .map(|i| ((((i as u64) * 2654435761) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let w = Tensor::from_vec(w, (out_features, in_features), &Device::Cpu).unwrap();
        let raw = crate::common::awq::rtn_quantize_awq(&w, 128)
            .unwrap()
            .to_device(dev)
            .unwrap();
        PackedQuantLinear::new(raw, None, DType::BF16)
            .unwrap()
            .with_out_dtype(out_dtype)
    }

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

    /// Contract: a layer asked for F32 answers in the F32 its kernel
    /// accumulates in, the same values the BF16 layer rounds, so the
    /// vocabulary projection's logits never land on BF16 ties.
    #[test]
    fn the_vocabulary_projection_answers_in_f32() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let x = rows(3, 512, &dev);
        let logits = layer(&dev, DType::F32).forward(&x).unwrap();
        assert_eq!(logits.dtype(), DType::F32);
        let rounded = layer(&dev, DType::BF16).forward(&x).unwrap();
        assert_eq!(rounded.dtype(), DType::BF16);
        assert_eq!(bits(&logits.to_dtype(DType::BF16).unwrap()), bits(&rounded));
    }

    /// Contract: in a decode step every row of a batch, past the gemv's
    /// eight rows included, gets the bits it gets decoded alone.
    #[test]
    fn a_decode_batch_gives_each_row_the_bits_it_gets_alone() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let layer = layer(&dev, DType::BF16);
        let x = rows(12, 512, &dev);
        let batched = with_phase(Phase::Decode, || layer.forward(&x).unwrap());
        for i in 0..12 {
            let alone = with_phase(Phase::Decode, || {
                layer
                    .forward(&x.narrow(0, i, 1).unwrap().contiguous().unwrap())
                    .unwrap()
            });
            assert_eq!(
                bits(&batched.narrow(0, i, 1).unwrap()),
                bits(&alone),
                "row {i}"
            );
        }
    }

    /// Contract: a prefill gives a row the same bits whatever rows share it,
    /// four or seventy, since it takes the one GEMM whatever its row count;
    /// the F32 vocabulary projection of a few rows keeps the gemv, so its
    /// first logits are the decode step's bits.
    #[test]
    fn a_prefill_takes_one_kernel_family_whatever_its_row_count() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !crate::common::metal_ops::mpp_gemm_available(md.device()) {
            return;
        }
        let layer = layer(&dev, DType::BF16);
        let x = rows(70, 512, &dev);
        let wide = with_phase(Phase::Prefill, || layer.forward(&x).unwrap());
        let narrow = with_phase(Phase::Prefill, || {
            layer
                .forward(&x.narrow(0, 0, 4).unwrap().contiguous().unwrap())
                .unwrap()
        });
        assert_eq!(bits(&wide.narrow(0, 0, 4).unwrap()), bits(&narrow));

        let head = self::layer(&dev, DType::F32);
        let few = x.narrow(0, 0, 4).unwrap().contiguous().unwrap();
        let in_prefill = with_phase(Phase::Prefill, || head.forward(&few).unwrap());
        let in_decode = with_phase(Phase::Decode, || head.forward(&few).unwrap());
        assert_eq!(bits(&in_prefill), bits(&in_decode));
    }

    /// Contract: the F32 vocabulary projection keeps the gemv's bits in a
    /// prefill of any width, past the gemv's own row cap, so the first token
    /// of a sequence that finishes its prefill beside many others gets the
    /// logits it gets alone and its successors get in decode.
    #[test]
    fn the_f32_head_of_a_wide_prefill_gives_each_row_the_bits_it_gets_alone() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };
        let Device::Metal(md) = &dev else {
            return;
        };
        if !crate::common::metal_ops::mpp_gemm_available(md.device()) {
            return;
        }
        let head = layer(&dev, DType::F32);
        let x = rows(20, 512, &dev);
        let wide = with_phase(Phase::Prefill, || head.forward(&x).unwrap());
        assert_eq!(wide.dtype(), DType::F32);
        for i in 0..20 {
            let row = x.narrow(0, i, 1).unwrap().contiguous().unwrap();
            let alone = with_phase(Phase::Decode, || head.forward(&row).unwrap());
            assert_eq!(
                bits(&wide.narrow(0, i, 1).unwrap()),
                bits(&alone),
                "row {i} of a 20-row prefill differs from the row decoded alone"
            );
        }
    }
}
