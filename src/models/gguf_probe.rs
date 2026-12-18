//! Reading a GGUF file's header to decide, before downloading it, whether the
//! engine can load it at all.
//!
//! A GGUF file states its architecture and the quantization of every tensor in
//! a header at the very start, so a range request over a few tens of megabytes
//! answers in seconds what a full download answers in half an hour. That
//! matters because publishers ship "dynamic" builds that mix quantizations per
//! tensor: unsloth's `UD-*` and AtomicChat's `AD-*` variants of Qwen3.8-27B put
//! importance-quantization types next to ordinary K-quants, and a single tensor
//! in a format the engine cannot decode rejects the entire file.
//!
//! [`inspect_header`] parses bytes already in hand; [`probe_remote`] fetches
//! them over HTTP. Both are best-effort by design: a probe that cannot reach the
//! network, or that needs more header than it was given, reports
//! [`HeaderVerdict::Unknown`] so a download proceeds rather than being blocked
//! by a diagnostic.

use crate::common::gguf_header::type_name;
use std::collections::BTreeMap;

/// Quantizations every build decodes, the ones candle names. Numbers are the
/// ggml type ids.
const SUPPORTED_TYPES: &[u32] = &[0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 30];

/// The importance-quantized types (IQ4_NL, IQ3_S, IQ4_XS), which this crate's
/// own kernels read and only Metal has: a CUDA or CPU build downloaded such a
/// file whole and refused it at load.
const METAL_ONLY_TYPES: &[u32] = &[20, 21, 23];

/// Whether this build decodes a tensor of ggml type `dtype`.
fn decodes(dtype: u32) -> bool {
    SUPPORTED_TYPES.contains(&dtype)
        || (cfg!(feature = "metal") && METAL_ONLY_TYPES.contains(&dtype))
}

/// What a file holds, tensor by tensor, as the header states it.
///
/// A label like `Q4_K_M` names a recipe, and publishers disagree on the
/// recipe: the same label from one keeps three quarters of the tensors in a
/// type another never uses. The header is the only thing that says, so this is
/// what a download decision and a quality figure should rest on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Composition {
    pub tensors: usize,
    pub by_type: BTreeMap<String, usize>,
    pub embedding: Option<String>,
    pub output: Option<String>,
}

impl Composition {
    /// Counts one tensor of ggml type `type_id` named `name`.
    pub fn add(&mut self, name: &str, type_id: u32) {
        let tname = type_name(type_id);
        self.tensors += 1;
        *self.by_type.entry(tname.clone()).or_default() += 1;
        if name == "token_embd.weight" {
            self.embedding = Some(tname);
        } else if name == "output.weight" {
            self.output = Some(tname);
        }
    }

    /// One line: the count per type, most numerous first, then the types of
    /// the token embedding and the output projection where the file has them.
    pub fn line(&self) -> String {
        let mut types: Vec<(&String, &usize)> = self.by_type.iter().collect();
        types.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let list = types
            .iter()
            .map(|(k, n)| format!("{k} {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut line = format!("{} tensors: {list}", self.tensors);
        if let Some(e) = &self.embedding {
            line.push_str(&format!("; token_embd {e}"));
        }
        if let Some(o) = &self.output {
            line.push_str(&format!("; output {o}"));
        }
        line
    }
}

/// What a header says about a file's loadability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderVerdict {
    /// Every tensor is in a quantization the engine decodes.
    Loadable {
        architecture: Option<String>,
        /// The file's `{arch}.expert_count`, where it states one.
        experts: Option<u32>,
        composition: Composition,
    },
    /// At least one tensor is not, with a count per offending type.
    Unreadable {
        architecture: Option<String>,
        experts: Option<u32>,
        offenders: BTreeMap<String, usize>,
        composition: Composition,
    },
    /// The header could not be read far enough to tell.
    Unknown,
}

impl HeaderVerdict {
    /// The file's composition, where the header could be read.
    pub fn composition_line(&self) -> Option<String> {
        match self {
            Self::Loadable { composition, .. } | Self::Unreadable { composition, .. } => {
                Some(composition.line())
            }
            Self::Unknown => None,
        }
    }

    /// A message naming why the file cannot be served and what to do instead,
    /// or `None` when there is nothing to warn about: a quantization the
    /// engine cannot decode, an architecture it does not know, or experts,
    /// which the GGUF runtime does not serve. Qwen3-30B-A3B was downloaded
    /// whole, 13.8 GB, to be refused at load.
    pub fn refusal(&self) -> Option<String> {
        let (architecture, experts) = match self {
            Self::Unreadable { offenders, .. } => {
                let list = offenders
                    .iter()
                    .map(|(k, n)| format!("{k} ({n})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Some(format!(
                    "this file stores tensors in quantizations the engine cannot decode: {list}. \
                     The same label from a publisher that quantizes uniformly, or a variant \
                     without a UD, AD or IQ marker in its name, will usually load"
                ));
            }
            Self::Loadable {
                architecture,
                experts,
                ..
            } => (architecture, experts),
            Self::Unknown => return None,
        };
        if let Some(arch) = architecture
            && crate::models::arch_defaults::arch_defaults(arch).is_none()
        {
            return Some(format!(
                "its architecture, '{arch}', is not one this build serves"
            ));
        }
        if let Some(n) = experts
            && *n > 0
        {
            return Some(format!(
                "it is a mixture of {n} experts, and the GGUF runtime serves dense models \
                 only; a safetensors checkpoint of the same model is served, with its \
                 experts resident or streamed"
            ));
        }
        None
    }
}

/// A cursor that refuses to read past the bytes it was given, so a truncated
/// header ends the walk instead of misreading it.
struct Cursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.i.checked_add(n)?;
        let s = self.b.get(self.i..end)?;
        self.i = end;
        Some(s)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn string(&mut self) -> Option<String> {
        let n = self.u64()? as usize;
        Some(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    /// Steps over one metadata value of the given GGUF type tag.
    fn skip_value(&mut self, tag: u32) -> Option<()> {
        match tag {
            0 | 1 | 7 => self.take(1).map(|_| ()),
            2 | 3 => self.take(2).map(|_| ()),
            4..=6 => self.take(4).map(|_| ()),
            10..=12 => self.take(8).map(|_| ()),
            8 => self.string().map(|_| ()),
            9 => {
                let elem = self.u32()?;
                let n = self.u64()?;
                for _ in 0..n {
                    self.skip_value(elem)?;
                }
                Some(())
            }
            _ => None,
        }
    }
}

/// Reads architecture and tensor quantizations out of GGUF header bytes.
///
/// Returns [`HeaderVerdict::Unknown`] when `bytes` stops before the tensor
/// table ends, which is the expected outcome for a header larger than the slice
/// the caller fetched.
pub fn inspect_header(bytes: &[u8]) -> HeaderVerdict {
    let mut c = Cursor { b: bytes, i: 0 };
    if c.take(4) != Some(b"GGUF") {
        return HeaderVerdict::Unknown;
    }
    let (Some(_version), Some(n_tensors), Some(n_kv)) = (c.u32(), c.u64(), c.u64()) else {
        return HeaderVerdict::Unknown;
    };

    let mut architecture = None;
    let mut experts = None;
    for _ in 0..n_kv {
        let (Some(key), Some(tag)) = (c.string(), c.u32()) else {
            return HeaderVerdict::Unknown;
        };
        if key == "general.architecture" && tag == 8 {
            match c.string() {
                Some(v) => architecture = Some(v),
                None => return HeaderVerdict::Unknown,
            }
        } else if key.ends_with(".expert_count") && tag == 4 {
            match c.u32() {
                Some(v) => experts = Some(v),
                None => return HeaderVerdict::Unknown,
            }
        } else if c.skip_value(tag).is_none() {
            return HeaderVerdict::Unknown;
        }
    }

    let mut offenders: BTreeMap<String, usize> = BTreeMap::new();
    let mut composition = Composition::default();
    for _ in 0..n_tensors {
        let Some(name) = c.string() else {
            return HeaderVerdict::Unknown;
        };
        let Some(n_dims) = c.u32() else {
            return HeaderVerdict::Unknown;
        };
        for _ in 0..n_dims {
            if c.u64().is_none() {
                return HeaderVerdict::Unknown;
            }
        }
        let (Some(dtype), Some(_offset)) = (c.u32(), c.u64()) else {
            return HeaderVerdict::Unknown;
        };
        if !decodes(dtype) {
            *offenders.entry(type_name(dtype)).or_default() += 1;
        }
        composition.add(&name, dtype);
    }

    if offenders.is_empty() {
        HeaderVerdict::Loadable {
            architecture,
            experts,
            composition,
        }
    } else {
        HeaderVerdict::Unreadable {
            architecture,
            experts,
            offenders,
            composition,
        }
    }
}

/// Bytes of `url` to ask for. A vocabulary of a few hundred thousand tokens and
/// its merge table dominate the header, so this is generous on purpose; the
/// server sends only what exists.
const HEADER_PROBE_BYTES: u64 = 96 * 1024 * 1024;

/// Fetches the head of a remote GGUF file and reports whether it can be loaded.
///
/// Never fails: any transport problem is [`HeaderVerdict::Unknown`], since this
/// exists to save a wasted download, not to become a new way for one to be
/// refused.
pub fn probe_remote(
    client: &reqwest::blocking::Client,
    url: &str,
    token: Option<&str>,
) -> HeaderVerdict {
    let mut req = client.get(url).header(
        reqwest::header::RANGE,
        format!("bytes=0-{}", HEADER_PROBE_BYTES - 1),
    );
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    match req.send().and_then(|r| r.bytes()) {
        Ok(b) => inspect_header(&b),
        Err(_) => HeaderVerdict::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(tensor_types: &[u32]) -> Vec<u8> {
        let named: Vec<(String, u32)> = tensor_types
            .iter()
            .enumerate()
            .map(|(i, t)| (format!("blk.{i}.weight"), *t))
            .collect();
        header_named(&named)
    }

    fn header_named(tensors: &[(String, u32)]) -> Vec<u8> {
        header_of("qwen35", None, tensors)
    }

    fn header_of(arch: &str, experts: Option<u32>, tensors: &[(String, u32)]) -> Vec<u8> {
        let tensor_types: Vec<u32> = tensors.iter().map(|(_, t)| *t).collect();
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensor_types.len() as u64).to_le_bytes());
        b.extend_from_slice(&(1 + u64::from(experts.is_some())).to_le_bytes());

        let key = b"general.architecture";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        b.extend_from_slice(arch.as_bytes());
        if let Some(n) = experts {
            let key = format!("{arch}.expert_count");
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&n.to_le_bytes());
        }

        for (i, t) in tensor_types.iter().enumerate() {
            let name = tensors[i].0.clone();
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&64u64.to_le_bytes());
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
        }
        b
    }

    /// Bytes from a seed, mixing pure noise with headers that are structurally
    /// plausible but hostile in their declared values.
    fn hostile_bytes(seed: u64) -> Vec<u8> {
        let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next = |lo: usize, hi: usize| -> usize {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((rng >> 33) as usize) % (hi - lo + 1)
        };
        let mut b = Vec::new();
        match seed % 3 {
            // Pure noise: nothing should get past the magic, but prove it.
            0 => {
                for _ in 0..next(0, 512) {
                    b.push(next(0, 255) as u8);
                }
            }
            // Past the magic, then noise: exercises the metadata walk.
            1 => {
                b.extend_from_slice(b"GGUF");
                for _ in 0..next(0, 512) {
                    b.push(next(0, 255) as u8);
                }
            }
            // A header whose declared counts and lengths are chosen to be
            // absurd: the point is that the work stays bounded by the bytes in
            // hand rather than by a number the file asked for.
            _ => {
                b.extend_from_slice(b"GGUF");
                b.extend_from_slice(&3u32.to_le_bytes());
                let n_tensors = [0u64, 1, 1 << 20, u64::MAX][next(0, 3)];
                let n_kv = [0u64, 1, 1 << 20, u64::MAX][next(0, 3)];
                b.extend_from_slice(&n_tensors.to_le_bytes());
                b.extend_from_slice(&n_kv.to_le_bytes());
                for _ in 0..next(0, 6) {
                    let len = [0u64, 4, 1 << 40, u64::MAX][next(0, 3)];
                    b.extend_from_slice(&len.to_le_bytes());
                    for _ in 0..next(0, 8) {
                        b.push(next(0, 255) as u8);
                    }
                    b.extend_from_slice(&(next(0, 20) as u32).to_le_bytes());
                }
                b.truncate(next(0, b.len().max(1)));
            }
        }
        b
    }

    /// Contract: any sequence of bytes produces a verdict.
    ///
    /// These bytes arrive over the network, from a range request against a file
    /// nobody in this project wrote, and they are read by a hand-rolled cursor
    /// whose every bound comes from the file itself: counts of tensors, counts
    /// of metadata entries, lengths of strings. The properties that matter are
    /// that no input panics, that the work stays proportional to the bytes in
    /// hand rather than to a number the file declared, and that a verdict of
    /// unreadable always names something.
    /// Contract: the header's composition comes back type by type, most
    /// numerous first, with the embedding and output types named, whether or
    /// not the file loads.
    #[test]
    fn a_header_reports_what_the_file_holds() {
        let tensors: Vec<(String, u32)> = vec![
            ("token_embd.weight".to_string(), 14),
            ("blk.0.attn_q.weight".to_string(), 12),
            ("blk.0.attn_k.weight".to_string(), 12),
            ("blk.0.ffn_down.weight".to_string(), 16),
            ("output.weight".to_string(), 8),
        ];
        let verdict = inspect_header(&header_named(&tensors));
        let HeaderVerdict::Unreadable {
            offenders,
            composition,
            ..
        } = &verdict
        else {
            panic!("an IQ2_XXS tensor must make the file unreadable, got {verdict:?}");
        };
        assert_eq!(offenders.get("IQ2_XXS"), Some(&1));
        assert_eq!(composition.tensors, 5);
        assert_eq!(
            composition.line(),
            "5 tensors: Q4_K 2, IQ2_XXS 1, Q6_K 1, Q8_0 1; token_embd Q6_K; output Q8_0"
        );
        let loadable = inspect_header(&header(&[12, 12, 14]));
        assert_eq!(
            loadable.composition_line().as_deref(),
            Some("3 tensors: Q4_K 2, Q6_K 1")
        );
        assert_eq!(inspect_header(b"junk").composition_line(), None);
    }

    #[test]
    fn fuzz_inspect_header_survives_any_bytes() {
        for seed in 0u64..512 {
            let bytes = hostile_bytes(seed);
            let verdict = inspect_header(&bytes);
            match &verdict {
                HeaderVerdict::Unreadable { offenders, .. } => {
                    assert!(
                        !offenders.is_empty(),
                        "seed {seed}: unreadable names nothing"
                    );
                    assert!(verdict.refusal().is_some(), "seed {seed}: no message");
                }
                _ => assert!(
                    verdict.refusal().is_none(),
                    "seed {seed}: a readable verdict produced a refusal"
                ),
            }
        }
    }

    /// Contract: a declared count the bytes cannot back is answered from the
    /// bytes, not from the count.
    ///
    /// A header claiming four billion tensors in forty bytes must come back
    /// unknown rather than iterating four billion times or reserving room for
    /// them. The assertion is that this returns at all; a loop driven by the
    /// declared count would never reach it.
    #[test]
    fn fuzz_a_declared_count_cannot_drive_the_work() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&[0u8; 16]);
        assert_eq!(inspect_header(&b), HeaderVerdict::Unknown);

        // The same for a string longer than any machine has memory for.
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(inspect_header(&b), HeaderVerdict::Unknown);
    }

    /// Contract: a file whose tensors are all decodable is reported loadable,
    /// with the architecture the caller may want to show.
    #[test]
    fn plain_k_quants_are_loadable() {
        let v = inspect_header(&header(&[12, 14, 0]));
        let HeaderVerdict::Loadable {
            architecture,
            composition,
            ..
        } = &v
        else {
            panic!("plain K-quants must load, got {v:?}");
        };
        assert_eq!(architecture.as_deref(), Some("qwen35"));
        assert_eq!(composition.line(), "3 tensors: F32 1, Q4_K 1, Q6_K 1");
        assert!(v.refusal().is_none());
    }

    /// Contract: one undecodable tensor among many condemns the file, because
    /// the loader cannot skip it.
    #[test]
    fn a_single_bad_tensor_is_enough() {
        let mut types = vec![12u32; 40];
        types.push(16);
        match inspect_header(&header(&types)) {
            HeaderVerdict::Unreadable { offenders, .. } => {
                assert_eq!(offenders.get("IQ2_XXS"), Some(&1));
            }
            other => panic!("expected Unreadable, got {other:?}"),
        }
    }

    /// Contract: the importance-quantized types this crate's kernels decode
    /// make a file loadable, so a mixed-precision build that uses only them
    /// beside the K-quants is not turned away. unsloth's UD-Q4_K_M files hold
    /// exactly these three.
    #[cfg(feature = "metal")]
    #[test]
    fn the_importance_types_the_engine_decodes_load() {
        let v = inspect_header(&header(&[23, 20, 21, 12, 14]));
        assert!(matches!(v, HeaderVerdict::Loadable { .. }), "{v:?}");
        assert_eq!(
            v.composition_line().as_deref(),
            Some("5 tensors: IQ3_S 1, IQ4_NL 1, IQ4_XS 1, Q4_K 1, Q6_K 1")
        );
        assert!(v.refusal().is_none());
    }

    /// Contract: a build without the Metal kernels refuses a file holding an
    /// importance-quantized tensor from its header, before the download.
    ///
    /// 0.1.2 on CUDA pulled Qwen3-0.6B IQ4_XS whole and answered 500 at load
    /// with "tensor type IQ4_XS is decoded on Metal only".
    #[cfg(not(feature = "metal"))]
    #[test]
    fn the_importance_types_are_refused_without_metal() {
        match inspect_header(&header(&[23, 20, 21, 12, 14])) {
            HeaderVerdict::Unreadable { offenders, .. } => {
                assert_eq!(offenders.len(), 3, "{offenders:?}");
                assert_eq!(offenders.get("IQ4_XS"), Some(&1));
            }
            other => panic!("expected Unreadable, got {other:?}"),
        }
    }

    /// Contract: a file the runtime cannot serve is refused from its header,
    /// before the download: an architecture this build does not know, and a
    /// mixture of experts, which the GGUF runtime does not serve; a dense file
    /// of a known architecture that states zero experts is not.
    #[test]
    fn an_unserved_architecture_or_a_mixture_is_refused_from_the_header() {
        let plain: Vec<(String, u32)> = vec![("blk.0.weight".to_string(), 12)];
        let moe = inspect_header(&header_of("qwen3moe", Some(128), &plain));
        assert!(matches!(moe, HeaderVerdict::Loadable { .. }), "{moe:?}");
        let msg = moe.refusal().expect("refused");
        assert!(msg.contains("qwen3moe"), "{msg}");

        let unknown = inspect_header(&header_of("mamba2", None, &plain));
        assert!(unknown.refusal().expect("refused").contains("mamba2"));

        let known_moe = inspect_header(&header_of("llama", Some(8), &plain));
        assert!(known_moe.refusal().expect("refused").contains("8 experts"));

        let dense = inspect_header(&header_of("llama", Some(0), &plain));
        assert!(dense.refusal().is_none());
    }

    /// Contract: the refusal names every offending quantization with its count,
    /// so the reader can tell a stray tensor from a wholesale rebuild.
    #[test]
    fn refusal_names_each_offending_type() {
        let v = inspect_header(&header(&[16, 16, 19, 12]));
        let msg = v.refusal().expect("a refusal");
        assert!(msg.contains("IQ2_XXS (2)"), "{msg}");
        assert!(msg.contains("IQ1_S (1)"), "{msg}");
        // The advice must not name the very label the caller asked for: in
        // these repositories "Q4_K_M" is itself the mixed-precision build.
        assert!(!msg.contains("such as Q4_K_M"), "{msg}");
    }

    /// Contract: a header cut short reports Unknown rather than guessing, so a
    /// probe that fetched too few bytes cannot block a good download.
    #[test]
    fn a_truncated_header_is_unknown() {
        let full = header(&[12, 12, 12]);
        assert_eq!(
            inspect_header(&full[..full.len() / 2]),
            HeaderVerdict::Unknown
        );
        assert_eq!(inspect_header(b"not a gguf"), HeaderVerdict::Unknown);
        assert!(HeaderVerdict::Unknown.refusal().is_none());
    }
}
