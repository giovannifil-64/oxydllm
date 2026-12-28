<p align="center">
  <img width="450" alt="oxydLLM Dynamic Logo" src=".github/res/oxydLLM.svg">
</p>

<br>

<p align="center">
    <a href="https://github.com/giovannifil-64/oxydllm/actions/workflows/ci.yml">
        <img src="https://github.com/giovannifil-64/oxydllm/actions/workflows/ci.yml/badge.svg?branch=main" />
    </a>
    <a href="https://github.com/giovannifil-64/oxydllm/actions/workflows/nightly.yml">
        <img src="https://github.com/giovannifil-64/oxydllm/actions/workflows/nightly.yml/badge.svg?branch=main" />
    </a>
    <a href="https://github.com/giovannifil-64/oxydllm/releases">
        <img src="https://img.shields.io/github/v/release/giovannifil-64/oxydllm?include_prereleases&sort=semver&label=release&logo=github" />
    </a>
</p>

<p align="center">
    <img src="https://img.shields.io/github/repo-size/giovannifil-64/oxydllm" />
</p>

<br>

A rust-based inference engine for Large Language Models.

> [!NOTE]
> For transparency, the engine has been developed with the assistant of Claude. The code has been reviewed and edited, but may still contain inaccuracies, suboptimal implementations, or other kind of issues not yet identified.
> 
> The engine has been tested primarily on Apple Silicon, so Metal support is more mature than CUDA. Contributions to improve NVIDIA GPU support are welcome.
> 
> GGUF support is available, but compatibility still depends on architecture and quantization variant.
>
> At the moment it only supports text input/output and a limited set of models.

## Contents
- [Features](#features)
- [Architecture](#architecture)
- [Supported Models](#supported-models)
- [Unsupported Model Families](#unsupported-model-families)
- [Installation](#installation)
- [Usage](#usage)
- [Server Options](#server-options)
- [Security](#security)
- [Run Options](#run-options)
- [Known Limitations and Work in Progress](#known-limitations-and-work-in-progress)
- [CUDA Status](#cuda-status)
- [Benchmarks](#benchmarks)
- [Contributing](#contributing)
- [License](#license)

## Features
- OpenAI-compatible chat completions endpoint (`/v1/chat/completions`) with streaming via Server-Sent Events
- Text embeddings endpoint (`/v1/embeddings`) for encoder-only models (BERT/RoBERTa family, e.g. granite-embedding), CLS/mean pooling with L2-normalised output, verified against sentence-transformers
- Function calling / tool use: `tools`, `tool_choice` (`auto`, `required`, `none`, forced function, `allowed_tools`), `parallel_tool_calls`, with incremental tool-call deltas in streaming
- Structured output: `response_format` with `json_object` and `json_schema` (strict mode, recursive `$ref`/`$defs`, `anyOf`, enums, nested objects/arrays, nullable unions). Output is grammar-constrained at sampling time: on `finish_reason: "stop"` the JSON is valid by construction, and for `json_schema` the mask is schema-guided (keys, types, enums, required; unsupported constructs fall back to syntax-only). Applies to byte-level BPE and SentencePiece models generating content directly, with post-hoc validation as the second layer everywhere
- Thinking/reasoning models with a separated `reasoning_content` field: `<think>`-style (Qwen3/Qwen3.5, toggled with `enable_thinking`) and harmony channels (gpt-oss, scaled with `reasoning_effort`)
- Metal acceleration on Apple Silicon with fused attention, RMSNorm, RoPE, and Softmax kernels; on macOS 26+ prefill matmuls use Metal 4 TensorOps (M5 neural accelerator) automatically
- Continuous batching: all active sequences share each GPU forward pass; `max_num_seqs` is auto-computed at load and can be overridden with `--max-num-seqs`
- Batch-invariant decoding: a request gets the same logits bit for bit whether its prompt is prefilled alone, beside other prompts or behind a cached prefix, whether its tokens decode alone or in a batch (Metal; see Known Limitations for the batch sizes it holds for)
- Paged KV cache with prefix caching, plus optional KV cache quantization (Lossless/Balanced/Aggressive, 2-4× smaller)
- Multi-model server with LRU eviction and configurable memory budgets
- Quantized checkpoint support, auto-detected per checkpoint with no flags:
  - **GGUF**: every ggml quant type candle decodes, with the engine's own gemv kernels for decode and the TensorOps GEMM for prefill, plus a zero-copy mmap loader and sharded files
  - **AWQ** 4/8-bit and **GPTQ** 4/8-bit (`desc_act=false`): packed weights stay resident on Metal with fused GEMV kernels (batched across concurrent sequences for AWQ-layout checkpoints)
  - **compressed-tensors** pack-quantized INT4 (llm-compressor): converted to the AWQ layout at load, fully-quantized or mixed-precision
  - **FP8** (E4M3) block-wise and **MXFP4** (GPT-OSS experts, packed-resident)
- Mixture-of-Experts: `Qwen3MoeForCausalLM`, `OlmoeForCausalLM`, `GptOssForCausalLM` (attention sinks, alternating sliding/full attention, harmony channels), `Qwen3_5MoeForConditionalGeneration` (Qwen3.6, shared expert)
- SSD expert streaming: MoE checkpoints larger than memory run by streaming the router-selected experts from disk through an LRU cache; engages automatically when the model does not fit, with `--stream-experts` / `--expert-cache-mb` as overrides only. FP8 experts cache in their file encoding and run native F8 GEMV kernels
- Hybrid linear-attention models (Qwen3.5 / Qwen3.6 families, text-only): Gated DeltaNet + gated full attention, in BF16 safetensors, compressed-tensors INT4, and GGUF (`qwen35`) formats
- Model download directly from HuggingFace with interactive variant selection

## Architecture
oxydLLM is built on top of the Candle tensor library. The model layer implements a unified transformer architecture that covers most supported model families with minimal per-architecture branching. The inference engine uses paged KV allocation with a shared block pool, a prefix cache keyed on rolling block hashes, and a scheduler that handles concurrent prefill and decode across multiple sequences.

KV cache quantization uses TurboQuant with MSE-based quantization during the decode phase, reducing memory overhead without significant quality loss. Metal kernels provide fused operations for attention, normalization, and positional embeddings on Apple Silicon.

> Note on `--kv-quant`: the default is `auto`. Blocks stay unquantized while the capacity a model asks for fits the memory it may safely use, and drop to `lossless` when it does not, which buys roughly four times the capacity rather than serving fewer sequences. Packing runs on the CPU: on unified-memory Apple Silicon that costs about 1 percent of decode throughput (measured 32.6 vs 32.9 tok/s on Phi-3-mini), so `auto` chooses it freely there; across a discrete GPU's bus the per-write transfer is unmeasured, so `auto` never chooses it and blocks stay exact. Set the mode explicitly to override either way. On-device packing kernels are on the roadmap.

## Supported Models
Support is per architecture (the `architectures` field in a checkpoint's `config.json`): every checkpoint of a supported architecture loads through the same code path. "Verified" marks the checkpoints that are part of the E2E regression sweep on Apple Silicon; other sizes and finetunes of the same architecture are expected to work but are not regularly tested. See [Benchmarks](#benchmarks) for formats and measured throughput.

### Text generation

| Architecture | Example models | Verified checkpoint |
|---|---|---|
| `LlamaForCausalLM` | Llama 3.x, TinyLlama, DeepSeek-R1 Llama distills | meta-llama/Llama-3.2-1B and 3B-Instruct (BF16 + GGUF), Meta-Llama-3.1-8B-Instruct (GGUF Q4_K_M), DeepSeek-R1-Distill-Llama-8B (GGUF), TinyLlama-1.1B (GGUF) |
| `MistralForCausalLM` | Mistral 7B v0.3, Mistral Nemo, Mistral Small 3.x | Mistral-7B-Instruct-v0.3, Mistral-Nemo-Instruct-2407 and Mistral-Small-3.2-24B-Instruct-2506 (GGUF Q4_K_M; the 7B in BF16 does not fit 24 GB) |
| `Mistral3ForConditionalGeneration` | Ministral 3 | mistralai/Ministral-3-3B-Instruct-2512 |
| `Qwen2ForCausalLM` | Qwen2, Qwen2.5, DeepSeek-R1 Qwen distills | Qwen/Qwen2.5-1.5B and 3B-Instruct (BF16 + GGUF + GPTQ-Int4), Qwen2.5-7B and 14B-Instruct (GGUF Q4_K_M), Qwen2-1.5B (GGUF), DeepSeek-R1-Distill-Qwen-7B (GGUF) |
| `Qwen3ForCausalLM` | Qwen3 dense | Qwen/Qwen3-0.6B, 1.7B, 4B (BF16, GGUF incl. IQ3_M, IQ4_NL, IQ4_XS, AWQ, GPTQ, FP8), Qwen3-8B and 14B (GGUF Q4_K_M) |
| `Qwen3MoeForCausalLM` | Qwen3-30B-A3B | safetensors runtime unverified; GGUF files of this architecture are refused at `pull`, since the GGUF runtime serves dense models only |
| `Qwen3_5ForConditionalGeneration` | Qwen3.5, Qwen3.8 (hybrid GDN + gated attention, text-only) | Qwen/Qwen3.5-0.8B (GGUF), Qwen3.5-4B (BF16, INT4, GGUF), Qwen3.8-27B (GGUF Q2_K; the Q4_K_M needs more than 24 GB) |
| `Qwen3_5MoeForConditionalGeneration` | Qwen3.6 MoE hybrid | Qwen/Qwen3.6-35B-A3B-FP8 (24 GB via automatic SSD expert streaming) |
| `GemmaForCausalLM` | Gemma 1 | google/gemma-2b-it |
| `Gemma2ForCausalLM` | Gemma 2 | google/gemma-2-2b-it (BF16 + GGUF), gemma-2-9b-it (GGUF Q4_K_M) |
| `Gemma3ForCausalLM` | Gemma 3 | google/gemma-3-1b-it (BF16 + GGUF), gemma-3-4b-it and 12b-it (GGUF Q4_K_M) |
| `Gemma4ForConditionalGeneration` | Gemma 4 (text) | google/gemma-4-E2B-it (BF16), gemma-4-12b-it (GGUF Q4_K_M) |
| `Phi3ForCausalLM` | Phi-3, Phi-3.5, Phi-4 | microsoft/Phi-3.5-mini-instruct (BF16 + GGUF), Phi-3-mini (GGUF), Phi-4-mini-instruct (BF16), phi-4 (GGUF Q4_K_M) |
| `GraniteForCausalLM` | Granite 3.x dense | ibm-granite/granite-3.3-2b-instruct (BF16 + GGUF), granite-3.3-8b-instruct (GGUF Q4_K_M) |
| `OlmoeForCausalLM` | OLMoE | allenai/OLMoE-1B-7B-0924-Instruct |
| `GptOssForCausalLM` | gpt-oss | openai/gpt-oss-20b (MXFP4, harmony channels, function calls through the commentary channel) |

On a 24 GB Apple Silicon machine, checkpoints up to about 13 GB of weights serve 4096-token requests with room for several concurrent sequences; the loader refuses what cannot hold a 256-block KV pool beside its weights (Qwen3.8-27B Q4_K_M at 15.3 GB, Mistral 7B in BF16 at 14.5 GB) rather than fail on the first long prompt.

### Embeddings (`/v1/embeddings`)

| Architecture | Example models | Verified checkpoint |
|---|---|---|
| `RobertaModel` / `BertModel` | granite-embedding r1, BERT-family sentence encoders | ibm-granite/granite-embedding-125m-english |
| `qwen3` (causal, last-token pooling) | Qwen3-Embedding | Qwen/Qwen3-Embedding-0.6B |

### Multimodal input (planned)

Not supported yet. Vision input (image + text prompt, text-only output) is the next major work item; audio input may follow. No image/video generation is planned.

### Reranking (planned)

Not supported yet. A cross-encoder scoring endpoint reusing the embeddings runtime is on the roadmap.

Formats span BF16 safetensors, GGUF, AWQ/GPTQ, compressed-tensors INT4, FP8, and MXFP4, auto-detected per checkpoint. A float checkpoint converted by MLX is an ordinary safetensors one and loads as such.

> [!NOTE]
> Qwen3, Qwen3.5, Qwen3.8, Gemma 4, the DeepSeek-R1 distills and gpt-oss have been tested with and without thinking enabled, with reasoning separated into `reasoning_content` in both streaming and non-streaming responses; a model that reasons whether or not it was asked (the R1 distills, gpt-oss) has its reasoning returned in `reasoning_content` unless the request sets `enable_thinking` to `false`, which drops it.

## Unsupported Model Families
The following model families are not currently supported:
- Mixtral (`MixtralForCausalLM`): uses `block_sparse_moe.experts.{e}.{w1,w2,w3}` tensor naming, not yet routed in the loader (the MoE infrastructure itself is in place via `Qwen3MoeForCausalLM` and `OlmoeForCausalLM`).
- DeepSeek-V2/V3: Mixture-of-Experts plus Multi-head Latent Attention (MLA); MLA is not implemented yet.
- GGUF MoE checkpoints: quant-per-expert tensor layout not yet wired, so `pull` refuses them from the header before downloading; safetensors MoE works.
- Checkpoints quantized by MLX (the `-4bit`, `-8bit` and mixed repositories of `mlx-community` and LM Studio): their packing is not read yet, so `pull` refuses them from `config.json` before downloading (from 0.1.4; 0.1.3 and earlier fetch them and fail at load); the float MLX checkpoint or a GGUF of the same model loads.
- Multimodal inference (vision+language) is not supported yet; text-only paths from some multimodal checkpoints may work.
- Encoder-only models beyond the BERT/RoBERTa embedding family (e.g. ModernBERT-based granite-embedding r2)

## Installation
To use oxydLLM, build from source or use the provided installers.

### Building from source
Clone the repository and install the [Rust toolchain](https://rust-lang.org/tools/install/):
```bash
git clone https://github.com/giovannifil-64/oxydllm
cd oxydllm
```

Requires Rust 1.94 or newer (candle's NEON f16 intrinsics stabilized there). rustup installs are always current; package-manager installs such as Homebrew can lag, so run `brew upgrade rust` or switch to rustup if the build reports an unsupported rustc. CI enforces the 1.94 floor on every push and runs the full test suite across every supported stable toolchain weekly.

#### Apple Silicon
```bash
cargo build --release --features metal
```

Requires macOS 14 (Sonoma) or newer: the Metal kernels rely on bfloat support introduced with Metal 3.1. Supported releases: macOS 14 (Sonoma), 15 (Sequoia), and 26 (Tahoe).

#### NVIDIA CUDA
```bash
CUDA_COMPUTE_CAP=<value> cargo build --release --features cuda
```

Replace `<value>` with the compute capability of your GPU:

| Compute Capability | Data Center | Workstation / Consumer | Jetson |
|---|---|---|---|
| 12.1 | | NVIDIA GB10 (DGX Spark) | |
| 12.0 | NVIDIA RTX PRO 6000 Blackwell Server Edition<br>NVIDIA RTX PRO 4500 Blackwell Server Edition | NVIDIA RTX PRO 6000/5000/4500/4000/2000 Blackwell<br>GeForce RTX 5090, 5080, 5070 Ti, 5070, 5060 Ti, 5060, 5050 | |
| 11.0 | | | Jetson T5000<br>Jetson T4000 |
| 10.3 | NVIDIA GB300<br>NVIDIA B300 | | |
| 10.0 | NVIDIA GB200<br>NVIDIA B200 | | |
| 9.0 | NVIDIA GH200<br>NVIDIA H200<br>NVIDIA H100 | | |
| 8.9 | NVIDIA L4<br>NVIDIA L40<br>NVIDIA L40S | NVIDIA RTX 6000/5000/4500/4000/2000 Ada<br>GeForce RTX 4090, 4080, 4070 Ti, 4070, 4060 Ti, 4060, 4050 | |

> [!NOTE]
> `CUDA_COMPUTE_CAP` is validated at compile time: passing an unsupported value is a build error. If not set, Candle attempts auto-detection via `nvidia-smi`.

Run the server

```bash
cargo run --release -- start
```

Run `cargo run --release -- help` to see all the options.

### Installers
Platform-specific installers are made available with pre-built binaries for supported configurations. The installers bundle the server executable and its dependencies, but **not** the models.

You can use the provided `install.sh` script to download and install the appropriate binary for your system. The script detects your platform and GPU (if applicable) to select the correct installer.

Simply run:

```bash
curl -fsSL https://github.com/giovannifil-64/oxydllm/raw/main/install.sh | sh
```

> [!TIP]
> You can override the automatic GPU detection by setting the `OXYDLLM_CUDA_TARGET` environment variable to one of the supported targets before running the installer script. This is useful if you want to install a specific CUDA variant or if automatic detection fails.
> 
> ```bash
> # x86_64
> OXYDLLM_CUDA_TARGET=ada|hopper|blackwell|blackwell-ultra|blackwell-desktop curl -fsSL https://github.com/giovannifil-64/oxydllm/raw/main/install.sh | sh
> # arm64
> OXYDLLM_CUDA_TARGET=hopper|blackwell|blackwell-ultra|thor|blackwell-desktop curl -fsSL https://github.com/giovannifil-64/oxydllm/raw/main/install.sh | sh
> ```

If you prefer to manually download the installer, you can find the latest releases on GitHub:

#### macOS (Apple Silicon)
> [!IMPORTANT]
> Apple Silicon only. Intel Macs are not supported. Same macOS 14+ requirement as building from source.
- `oxydllm-macos-arm64`

#### Linux (CUDA)

Pick by architecture (the compute-capability table above maps each one to its GPUs):

> [!IMPORTANT]
> The CUDA builds link against the CUDA 13 runtime (`libcublas.so.13`, `libcudart.so.13`, `libcurand.so.10`) and need an NVIDIA driver 570 or newer. An older CUDA toolkit on the machine does not provide them, and the binary then stops at start with `error while loading shared libraries`. With NVIDIA's apt repository configured, `sudo apt-get install libcublas-13-2 cuda-cudart-13-2 libcurand-13-2` adds them beside whatever is installed; if they land under `/usr/local/cuda-13.2`, put `/usr/local/cuda-13.2/lib64` on `LD_LIBRARY_PATH`. The installer script checks for them and says so.

##### x86_64
- `oxydllm-linux-x86_64-cuda-ada.tar.gz`: Ada Lovelace (sm_89)
- `oxydllm-linux-x86_64-cuda-hopper.tar.gz`: Hopper (sm_90)
- `oxydllm-linux-x86_64-cuda-blackwell.tar.gz`: Blackwell datacenter (sm_100)
- `oxydllm-linux-x86_64-cuda-blackwell-ultra.tar.gz`: Blackwell Ultra (sm_103)
- `oxydllm-linux-x86_64-cuda-blackwell-desktop.tar.gz`: Blackwell Desktop (sm_120)

##### arm64
- `oxydllm-linux-arm64-cuda-hopper.tar.gz`: Hopper (sm_90)
- `oxydllm-linux-arm64-cuda-blackwell.tar.gz`: Blackwell datacenter (sm_100)
- `oxydllm-linux-arm64-cuda-blackwell-ultra.tar.gz`: Blackwell Ultra (sm_103)
- `oxydllm-linux-arm64-cuda-thor.tar.gz`: Jetson Thor (sm_110)
- `oxydllm-linux-arm64-cuda-blackwell-desktop.tar.gz`: Blackwell Desktop (sm_121)

## Usage
Download a model from HuggingFace using the `user/model` repo ID. For GGUF repos, an interactive prompt lists available quantizations and lets you pick one; variants already on disk are shown with a check mark and excluded from the numbered choices. Use `--variant Q4_K_M` to skip the prompt (a repository with two builds of one quantization lists them apart, as `Q4_K_M` and `UD-Q4_K_M`), `--token` for gated models (without it `pull` uses `HF_TOKEN`, then, from 0.1.4, the token saved by `huggingface-cli login`), and `--name` to save under a custom local name instead of the default `user/model` path. A download that stops, whether the machine slept, the network dropped or the process was killed, resumes from the bytes already on disk: a stalled connection is reopened on its own, and re-running the same `pull` after a shutdown picks up where it stopped. `--force` starts from zero.
```bash
oxydllm pull Qwen/Qwen3-4B-GGUF
oxydllm pull Qwen/Qwen3-4B-GGUF --variant Q4_K_M
oxydllm pull meta-llama/Llama-3.1-8B-Instruct --token hf_xxxxxxxxxxxx
```

List locally available models. Each model is identified by its HuggingFace `user/model` ID, which is the same string you pass to `run`, `estimate`, and `rm`, and the same one the API expects in the `model` field. Multiple GGUF quantizations stored in the same folder each appear as a separate entry.
```bash
oxydllm list
oxydllm list --models-dir /path/to/models
```

Estimate memory requirements for a model before downloading or running it. Accepts both local model IDs and HuggingFace repo IDs for remote estimation. Both `estimate` and `run` accept partial model names: `oxydllm run Qwen/Qwen3-4B` resolves to the first matching local model.
```bash
oxydllm estimate Qwen/Qwen3-4B-GGUF --context-len 8192 --num-sequences 4
```

Start an interactive chat session in the terminal, loading the model directly without starting an HTTP server.
```bash
oxydllm run Qwen/Qwen3-0.6B
```

Remove a model from disk and deregister it from the local registry.
```bash
oxydllm rm Qwen/Qwen3-0.6B
```

> [!IMPORTANT]
> Models are loaded on demand when the first request for that model arrives.

Update oxydllm to a newer release. Without flags it targets the latest stable release; `--pre` targets the most recent pre-release, `--nightly` the rolling nightly build. It is a no-op when already current, and is only available in binaries installed via `install.sh` (source builds receive an informational error).
```bash
oxydllm update
oxydllm update --pre
oxydllm update --nightly
```

Remove oxydllm from the system: it stops and removes the OS service (launchd on macOS, systemd on Linux) and self-deletes the binary, after a confirmation prompt. `--purge` also removes `~/.oxydllm/` and all downloaded models (irreversible). Only available in binaries installed via `install.sh`.
```bash
oxydllm uninstall
oxydllm uninstall --purge
```

### API
The fastest way to interact with the server is through the OpenAI-compatible API. The following endpoints are available:
- `GET /health`
- `GET /metrics`
- `GET /v1/models`
- `GET /v1/models/running`
- `GET /v1/models/{model_id}`
- `POST /v1/chat/completions`

```bash
curl http://localhost:11313/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

Thinking mode (for models that support it):

```bash
curl http://localhost:11313/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain quantum entanglement"}],
    "enable_thinking": true
  }'
```

Reasoning effort for harmony models (gpt-oss). These models cannot disable reasoning; `reasoning_effort` scales it (`low`, `medium`, `high`; default `medium`). The reasoning stream is returned separately in `reasoning_content`, the final answer in `content`:

```bash
curl http://localhost:11313/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-oss-20b",
    "messages": [{"role": "user", "content": "Explain quantum entanglement"}],
    "reasoning_effort": "low"
  }'
```

### Observability

> [!NOTE]
> Metrics and distributed tracing are server capabilities, exposed only by the `start` command. The interactive `oxydllm run` command has no HTTP endpoint and runs its own uninstrumented decode loop, so it emits neither Prometheus metrics nor OpenTelemetry traces. Structured logs (below) apply to both.

#### Prometheus metrics (`GET /metrics`)

Metrics are exposed in Prometheus text format at `GET /metrics`. Scrape this endpoint with Prometheus or any compatible agent (Vector, OpenTelemetry Collector, etc.).

```bash
curl http://localhost:11313/metrics
```

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `oxydllm_ttft_milliseconds` | Histogram | `model` | Time-to-first-token in ms, from request enqueue to first generated token. Includes prefill and queue wait. Buckets: 10, 50, 100, 200, 500, 1000, 2000, 5000 ms. |
| `oxydllm_tokens_per_second` | Histogram | `model` | Decode throughput in tokens/s from first token to completion. Buckets: 1, 5, 10, 20, 50, 100, 200 tok/s. |
| `oxydllm_requests_total` | Counter | `model`, `status` | Total completed requests. `status` is `ok` or `error`. |
| `oxydllm_queue_depth` | Gauge | - | Current number of sequences in the engine (waiting + running). Updated each engine step. |
| `oxydllm_prefix_cache_requests_total` | Counter | `model`, `result` | Prefix KV cache lookups by result (`hit` or `miss`). Compute hit ratio with `rate(hit[5m]) / rate(total[5m])`. |
| `oxydllm_model_weights_bytes` | Gauge | `model` | Weight memory in bytes, set at load and cleared at unload. |
| `oxydllm_kv_cache_allocated_bytes` | Gauge | `model` | KV cache memory reserved at load time per model. Not the dynamically occupied portion. |
| `oxydllm_vram_used_bytes` | Gauge | - | Total inference memory: `model_weights_bytes + kv_cache_allocated_bytes` across all loaded models. |

> Apple Silicon note: there is no discrete VRAM on Apple Silicon; all memory metrics measure unified system memory shared between CPU and GPU.

Example Prometheus queries:
```promql
# 95th-percentile TTFT over the last 5 minutes
histogram_quantile(0.95, rate(oxydllm_ttft_milliseconds_bucket[5m]))

# Prefix cache hit ratio
rate(oxydllm_prefix_cache_requests_total{result="hit"}[5m])
  / rate(oxydllm_prefix_cache_requests_total[5m])

# Request throughput by status
rate(oxydllm_requests_total[1m])
```

#### Structured logs and request tracing

Every request is assigned a `request_id` (UUID v4) at the HTTP handler entry point. This ID appears in all log events for that request, from template rendering to the final token, making it possible to trace a single request end-to-end across concurrent traffic:

```bash
grep 'request_id=abc-123' app.log
```

By default logs use a compact human-readable format. Set `LOG_FORMAT=json` for machine-parseable output compatible with Loki, Datadog, AWS CloudWatch, and `jq`. The variable is read at startup and applies to all commands, not just `start`:

```bash
LOG_FORMAT=json oxydllm start
LOG_FORMAT=json oxydllm run Qwen/Qwen3-4B-Q4_K_M
```

Each log line becomes a self-contained JSON object:
```json
{"timestamp":"2024-01-01T12:00:00.123Z","level":"INFO","fields":{"request_id":"abc-123","ttft_ms":123.4,"model_id":"Qwen/Qwen3-4B-Q4_K_M"},"message":"first token emitted"}
```

Query a single request's lifecycle with Loki: `{app="oxydllm"} | json | request_id="abc-123"`, or with `jq`:
```bash
oxydllm start 2>&1 | jq 'select(.fields.request_id=="abc-123")'
```

#### Distributed tracing (OpenTelemetry)

For per-request visibility that aggregate metrics cannot give (the queue/prefill vs decode breakdown of a single request, the slowest individual requests, correlation by `request_id`), oxydLLM can export OpenTelemetry traces over OTLP/HTTP. This is additive: the Prometheus endpoint above is unchanged, and tracing stays off unless an endpoint is configured.

Point it at any OTLP/HTTP collector (Grafana Alloy, the OpenTelemetry Collector, Jaeger, Grafana Tempo):

```bash
oxydllm start --otel-endpoint http://localhost:4318
# or, equivalently, via environment:
OXYDLLM_OTEL_ENDPOINT=http://localhost:4318 oxydllm start
```

The value is treated as the OTLP base, so traces are sent to `<endpoint>/v1/traces` (matching the `OTEL_EXPORTER_OTLP_ENDPOINT` convention, which is also honored). Spans are batched in the background and flushed on shutdown.

Each request produces a trace tree `http.request -> inference.request -> decode`: the gap before `decode` starts is the time-to-first-token. Span attributes include `request_id`, `model_id`, `prompt_tokens`, `max_tokens`, `ttft_ms`, `completion_tokens`, `tokens_per_second`, `finish_reason`, and `outcome` (`ok` / `error` / `unloaded`), and the `first token emitted` and `request completed` events are attached to the span. A W3C `traceparent` header on the incoming request is honored, so the spans join the caller's distributed trace (e.g. through an upstream gateway); without it, a fresh trace is started. Loading a model emits a separate `model.load` span (weight/KV bytes, layer count, warm-up time). In Grafana Tempo, search `service.name = oxydllm` and filter by any of those attributes.

When running as a service (installed via `install.sh`), set `OXYDLLM_OTEL_ENDPOINT` in `/etc/default/oxydllm` (systemd) or the launchd plist `EnvironmentVariables` (macOS) instead of passing the flag.

## Server Options
Every option can be set via a CLI flag or an environment variable. CLI flags take priority when both are set. When running as a system service (launchd on macOS, systemd on Linux) you typically configure via env vars without touching the service unit file itself.

| Flag | Env var | Default | Description |
|---|---|---|---|
| `--port <PORT>` | `OXYDLLM_PORT` | `11313` | Listen port |
| `--models-dir <DIR>` | `OXYDLLM_MODELS_DIR` | `~/.oxydllm/models` | Model storage directory |
| `--keep-alive <SECS>` | `OXYDLLM_KEEP_ALIVE` | `900` | Idle seconds before model eviction |
| `--memory-budget <MB>` | `OXYDLLM_MEMORY_BUDGET` | - | Max VRAM for loaded models; LRU eviction when exceeded |
| `--max-context-len <N>` | `OXYDLLM_MAX_CONTEXT_LEN` | sized from memory | Tokens per sequence for the KV cache. The default is computed from what the model declares and what the machine can hold, and reported in the load log; set this to pin it. |
| `--max-num-seqs <N>` | `OXYDLLM_MAX_NUM_SEQS` | auto | Max concurrent sequences per model (auto-computed from KV block budget at load time) |
| `--max-queued-requests <N>` | `OXYDLLM_MAX_QUEUED_REQUESTS` | `200` | Request queue depth; returns HTTP 429 when full |
| `--devices <IDS>` | `OXYDLLM_DEVICES` | auto | Comma-separated CUDA device indices |
| `--kv-quant <MODE>` | `OXYDLLM_KV_QUANT` | `auto` | KV cache storage: `auto` (exact while it fits, lossless when it does not), `off`, `lossless`, `balanced`, `aggressive` |
| `--stream-experts` | - | automatic | Force SSD expert streaming on a MoE model. By default streaming engages only when the model does not fit in available memory. |
| `--expert-cache-mb <MB>` | `OXYDLLM_EXPERT_CACHE_MB` | automatic | Override the LRU byte budget for streamed experts; implies `--stream-experts`. |
| `--shutdown-timeout <SECS>` | `OXYDLLM_SHUTDOWN_TIMEOUT` | `30` | Grace period for in-flight requests on shutdown |
| `--allow-cpu` | `OXYDLLM_ALLOW_CPU` | disabled | Permit CPU fallback when no GPU is available. By default startup fails fast on a GPU-less host. |
| `--api-key <KEY>` | `OXYDLLM_API_KEY` | disabled | Require an API key on `/v1/*` and `/metrics` (see [Security](#security)). |

### Diagnostics

Off unless set, and none of them change what the server computes.

| Variable | What it does |
|---|---|
| `OXYDLLM_PROFILE=1` | Per-phase timing of every forward, prefill and decode reported apart. Each phase is synced before it is charged, so the numbers are GPU time, not queueing time; the totals are therefore slower than the same run unprofiled. |
| `OXYDLLM_GDN_DEBUG=1` | Logs NaN, infinity and peak magnitude per stage of the gated delta rule, for the hybrid models that use it. Reads every stage back to the CPU, so it is slow. |
| `OXYDLLM_DISABLE_MPP=1` | Keeps the Metal 4 tensor path out of matmuls. An escape hatch for a machine where that path misbehaves; the engine already disables it by itself when the runtime reports it broken. |
| `--request-timeout <SECS>` | `OXYDLLM_REQUEST_TIMEOUT` | `300` | Wall-clock timeout per `/v1/chat/completions` request. Non-streaming responses are returned as `408 Request Timeout`; streaming responses emit a final `request_timeout` error chunk followed by `[DONE]`. Set to `0` to disable. |
| `--otel-endpoint <URL>` | `OXYDLLM_OTEL_ENDPOINT` | disabled | Export per-request traces over OTLP/HTTP to this collector (e.g. `http://localhost:4318`); also honors the standard `OTEL_EXPORTER_OTLP_ENDPOINT`. See [Observability](#observability). |

Set `LOG_FORMAT=json` for machine-parseable logs; see [Observability](#observability) for details.

### Configuration examples

**systemd (Linux)**: edit `/etc/default/oxydllm`, then `sudo systemctl restart oxydllm`:
```
OXYDLLM_MAX_CONTEXT_LEN=8192
OXYDLLM_MAX_NUM_SEQS=16
OXYDLLM_KV_QUANT=balanced
OXYDLLM_OTEL_ENDPOINT=http://localhost:4318
LOG_FORMAT=json
```

**launchd (macOS)**: edit `~/Library/LaunchAgents/com.oxydllm.oxydllmd.plist` under `EnvironmentVariables`, then reload the agent:
```xml
<key>OXYDLLM_MAX_CONTEXT_LEN</key><string>8192</string>
<key>OXYDLLM_MAX_NUM_SEQS</key><string>16</string>
<key>OXYDLLM_OTEL_ENDPOINT</key><string>http://localhost:4318</string>
<key>LOG_FORMAT</key><string>json</string>
```

**Docker**:
```bash
docker run -e OXYDLLM_MAX_CONTEXT_LEN=8192 -e OXYDLLM_MAX_NUM_SEQS=16 -e LOG_FORMAT=json \
  -p 11313:11313 ghcr.io/giovannifil-64/oxydllm:latest start --models-dir /root/.oxydllm/models
```

**docker compose**: set variables in your shell or a `.env` file:
```
OXYDLLM_MAX_CONTEXT_LEN=8192
OXYDLLM_MAX_NUM_SEQS=16
OXYDLLM_KV_QUANT=balanced
LOG_FORMAT=json
```

## Security

The HTTP API has **no authentication by default**. Without `--api-key` set, any client that can reach the port can list and invoke loaded models and read Prometheus metrics. For any deployment that is not a single-user local machine:

1. Set `OXYDLLM_API_KEY=<random-token>` (or pass `--api-key <KEY>`). Once configured, every request to `/v1/*` and `/metrics` must include the header `Authorization: Bearer <KEY>`; `X-API-Key: <KEY>` is also accepted. Missing or wrong keys return `401` with `error.type = "invalid_api_key"`. `/health` remains unauthenticated so liveness probes keep working.
2. Bind the listener to a private address or place it behind a reverse proxy (nginx, Caddy, Traefik). The default bind is `0.0.0.0`, which exposes the server on every interface.

Request-side hardening already enforced by the server (no configuration needed):

- Per-request wall-clock timeout (`--request-timeout`, default 300s) bounds how long one request can hold a slot; on expiry the sequence is aborted (see Server Options for the client-facing behavior).
- Sampling parameter ranges are validated up-front (`temperature ∈ [0, 2]`, `top_p ∈ [0, 1]`, `frequency_penalty`/`presence_penalty ∈ [-2, 2]`, `top_logprobs ∈ [0, 20]`, `repetition_penalty > 0`, `n ∈ [1, 128]`, `max_tokens ≥ 1`, `reasoning_effort ∈ {low, medium, high}`). Out-of-range values return `400 invalid_request_error` rather than silently degrading the sampler.

## Run Options
Options specific to the `oxydllm run` interactive chat command (not available in the server):
```
--temperature <T>      Sampling temperature (default: 0.7)
--top-k <K>            Top-k filtering (default: 0, disabled)
--top-p <P>            Nucleus sampling (default: 1.0)
--min-p <P>            Min-p filtering (default: 0.0)
--repeat-penalty <R>   Repetition penalty (default: 1.0)
--repeat-window <N>    Trailing token window for repetition penalty (default: 0 = full history)
```

The following options are shared between `start` and `run`:
`--models-dir`, `--devices`, `--max-context-len`, `--kv-quant`, `--allow-cpu`.

## Platform and Compatibility

Verified on macOS on Apple Silicon (M-series, Metal), where every checkpoint in the tables above was run through the regression sweep; the reference machine is an M5 with 24 GB. CUDA was first run on real hardware in December 2026, on the Ada Lovelace generation only; the other generations compile in CI and are unverified at runtime (see CUDA Status below). The CPU path serves the unit tests and small models and is not a performance target.

The OpenAI-compatible request and response shapes, the model registry (`~/.oxydllm/models/.oxydllm_registry.json`) and the configuration files are kept backward-compatible across 0.x releases on a best-effort basis: a newer binary reads what an older one wrote, reconciles the registry with what is on disk and prunes stale entries, and any change that breaks a client or a config gets a BREAKING section in the changelog. Those formats and a written deprecation policy freeze at 1.0.

## Known Limitations and Work in Progress
- Batch invariance holds for GGUF, importance-quantized, AWQ, GPTQ and dense BF16 checkpoints (FP8 ones dequantized to BF16 at load included), for the MXFP4 experts of gpt-oss and the streamed FP8 experts of Qwen3.6, and for the sink attention of gpt-oss, for decode batches of up to eight sequences, sixteen on AWQ and thirty-two on GPTQ; beyond that a tiled GEMM serves the decode with its own reduction order (the staged TensorOps GEMM for GGUF, candle's for the packed formats). The native F8 kernels of the streamed experts are verified to give a row the same bits alone and in a batch.
- GGUF compatibility: MoE GGUF checkpoints are not yet wired. The importance-quantized types IQ4_XS, IQ4_NL and IQ3_S load through the engine's own kernels, which covers unsloth's UD-Q*_K_M and UD-Q*_K_XL builds; a GGUF holding any other IQ or ternary type is refused before the download rather than after it.
- Thinking mode is template-dependent: `enable_thinking` is applied only when the tokenizer chat template supports it.
- Byte-level tokenizers: Streaming decode uses incremental buffering; occasional model-specific Unicode artifacts can still appear.
- Only function tools are implemented: OpenAI custom tools are not supported on `/v1/chat/completions` yet.
- Gemma4 edge cases: Some checkpoints may require architecture-specific tuning.
- Metal softcap SDPA policy: The Metal SDPA path with attention softcap is currently hard-disabled in runtime (no experimental toggle) and falls back to the standard attention path.
- Attention-sink models (gpt-oss): decode runs a dedicated fused sink-aware SDPA kernel and prefill the tiled Flash Attention kernel with the sink folded into its softmax; the TensorOps attention kernel does not take sinks, so long-prompt TTFT stays above that of comparable non-sink models on the M5.
- Metal SDPA head-dim coverage: The fused Metal SDPA kernel supports head dimensions `32, 64, 72, 80, 96, 128, 256`. Models with other head dimensions remain functionally correct but fall back to the non-fused attention path with a measurable throughput cost.
- GPTQ act-order (`desc_act=true`) not supported: load fails fast; only sequential `desc_act=false` checkpoints are accepted. `g_idx` is loaded but ignored on the supported path.
- FP8 on Apple Silicon doubles resident memory: Metal has no FP8 compute kernels, so all FP8 checkpoints are dequanted to BF16 at load time. A 4B-FP8 model needs ~8 GB resident instead of the ~4 GB on-disk footprint. CUDA / CPU retain the Level-2 resident FP8 path.
- MoE perf is dispatch-bound: the hybrid sparse/naive path is correct and decode-competitive, but per-expert Metal command-buffer overhead caps prefill throughput. A custom fused MoE kernel would unlock the next ~2-3× speedup on long prompts.

### Models limitations

The E2E sweep labels every failure as runtime, model or budget, and a release ships with runtime defects at zero. The behaviours below are the checkpoints' own: they reproduce at temperature 0 on a server that passes its determinism, batching, streaming and stop checks on the same checkpoint, and where noted llama.cpp gives the same answer to the same prompt and tool definitions. The server does not paper over them.

- Tool and schema adherence is model-dependent: the OpenAI-compatible request fields, response shapes and streaming semantics are implemented server-side, but a model can still ignore tool instructions or emit invalid JSON or tool arguments.
- Llama 3.x (1B, 3B and 8B) write a tool call as JSON in the message text, with `finish_reason` `stop` and no `tool_calls` entry; llama.cpp returns the same text.
- Granite 3.3 (2B and 8B) and Qwen2-1.5B call an offered tool whether or not the question needs it: "What is 2+2?" beside a weather tool returns a `get_weather` call at a probability near one, and llama.cpp emits the same call. `tool_choice: "none"`, or an `allowed_tools` subset, is the remedy when a turn must not call.
- Checkpoints under a billion parameters and 2-bit quantizations (Qwen3-0.6B at every quantization, Qwen2.5-1.5B Q2_K) lose a needle after about 1.5k tokens of repeated text, drop simple arithmetic across turns, and answer a one-word question with markdown: on Qwen3-0.6B Q8_0, "Color of a banana? One word." gets `One word: **orange**.` from this server and from llama.cpp alike, token for token on five such prompts. On Qwen3-1.7B the two engines agree on four prompts of five and split on the multi-turn sum, each giving an answer the other gives in another quantization: a greedy near-tie of the model, not a defect of either. Larger or less quantized checkpoints of the same family pass.
- Reasoning models (Qwen3, Qwen3.5, the DeepSeek-R1 distills, gpt-oss, Gemma 4) spend the completion budget thinking: with a small `max_tokens` the reply can come back empty with `finish_reason` `length` while `reasoning_content` holds the thought. Raise `max_tokens` or disable thinking for the turn.

## CUDA Status
CUDA is currently a functional compatibility path, not a performance-tuned backend.

> [!WARNING]
> The CUDA path has been run on real hardware on one generation only: Ada Lovelace (RTX 4000 Ada 20 GB and RTX 2000 Ada 16 GB, December 2026). Hopper, Blackwell and Thor builds are CI-verified (compile + CPU tests only) and unvalidated on actual GPUs.

What that run established, on a small set of checkpoints and short prompts:

- Dense safetensors, FP8, AWQ, GPTQ and GGUF K-quant checkpoints, the hybrid Qwen3.5 family, OLMoE and both embedding families load and answer; decode ran at 27 to 60 tok/s on the 20 GB card.
- 0.1.2 and earlier size the KV cache from the host's RAM instead of the card's memory, do not run FP8 checkpoints, and can give a dense BF16 checkpoint different greedy answers according to what the prefix cache holds. These are corrected after 0.1.2.
- A float safetensors checkpoint runs in F32 when its widened weights take no more than half the card, which makes its greedy answers independent of batching and of the prefix cache at about two thirds of the BF16 speed. A heavier one runs in BF16, where an answer can still differ between a first and a repeated request or under concurrency: the batch invariance listed under Features is a Metal property.
- A GGUF K-quant checkpoint keeps BF16 activations on a card and has the same dependence: on Qwen2.5-1.5B Q4_K_M seven prompts in ten were answered one way by a first request and another way by every repeat (six in ten on 0.1.2). Each of the two answers is the same across restarts.
- The importance-quantized GGUF types (IQ4_XS, IQ4_NL, IQ3_S) are decoded on Metal only.
- Not measured: long contexts, prefill throughput, structured output, tools.

- Build/runtime support is available via `--features cuda`.
- Core model execution works, but the CUDA path currently relies mostly on Candle generic kernels.
- Metal has additional fused kernels in this project (attention/RMSNorm/RoPE/softmax), so CUDA throughput will be lower than specialized CUDA stacks.
- Contributions and testing reports from NVIDIA hardware owners are welcome.

### Official CUDA Docker tags

> [!IMPORTANT]
> These tags are unvalidated on physical NVIDIA hardware (see the warning above). Treat the table as a build matrix, not a compatibility guarantee.

| Tag | Compute capability | Platform | Architecture |
|---|---:|---|---|
| `cuda-ada` | 89 | amd64 | Ada Lovelace |
| `cuda-hopper` | 90 | amd64 | Hopper |
| `cuda-blackwell` | 100 | amd64 | Blackwell datacenter |
| `cuda-blackwell-ultra` | 103 | amd64 | Blackwell Ultra |
| `cuda-blackwell-desktop` | 120 | amd64 | Blackwell Desktop |
| `cuda-hopper-arm64` | 90 | arm64 | Hopper |
| `cuda-blackwell-arm64` | 100 | arm64 | Blackwell datacenter |
| `cuda-blackwell-ultra-arm64` | 103 | arm64 | Blackwell Ultra |
| `cuda-thor-arm64` | 110 | arm64 | Jetson Thor |
| `cuda-blackwell-desktop-arm64` | 121 | arm64 | Blackwell Desktop |

- `latest` and `cuda` point to `cuda-ada` (stable default, widest x86_64 compatibility).
- `nightly` and `nightly-cuda` point to nightly `cuda-ada`.
- Cross-generation SASS is **not** compatible: a Hopper binary will not run on Blackwell and vice versa. Pick the tag that matches your GPU.


## Benchmarks

All numbers come from the regression sweep of 17 and 18 October 2026 on the Apple Silicon reference machine (M5, 24 GB unified memory), one model resident at a time and nothing else on the GPU. Decode tok/s is the median of three single-stream requests for a 100-word essay with `max_tokens` 150 at temperature 0, completion tokens over the wall-clock time of the whole request, prefill included, with a 4096-token context. Weights GB is what the loader reports resident for the checkpoint; the KV pool comes on top of it (see the memory note under Supported Models). Run-to-run variance is about 10%; read the figures as relative cost, not as guarantees. The table is written by the sweep's reporting script from its results, not by hand, so it moves when the sweep next runs.

| Model | Architecture | Format | Weights GB | Decode tok/s |
|---|---|---|---|---|
| `TheBloke/TinyLlama-1.1B-Chat-v1.0.Q4_0` | llama (GGUF) | Q4_0 | 0.6 | 150.3 |
| `TheBloke/TinyLlama-1.1B-Chat-v1.0.Q4_K_M` | llama (GGUF) | Q4_K_M | 0.6 | 138.7 |
| `bartowski/Llama-3.2-1B-Instruct-Q4_K_M` | llama (GGUF) | Q4_K_M | 0.7 | 119.5 |
| `bartowski/Llama-3.2-3B-Instruct-Q4_K_M` | llama (GGUF) | Q4_K_M | 1.9 | 51.0 |
| `meta-llama/Llama-3.2-1B-Instruct` | LlamaForCausalLM | BF16 safetensors | 2.3 | 45.4 |
| `bartowski/Mistral-7B-Instruct-v0.3-Q4_K_M` | llama (GGUF) | Q4_K_M | 4.1 | 25.1 |
| `bartowski/DeepSeek-R1-Distill-Llama-8B-Q4_K_M` | llama (GGUF) | Q4_K_M | 4.6 | 23.7 |
| `bartowski/Meta-Llama-3.1-8B-Instruct-Q4_K_M` | llama (GGUF) | Q4_K_M | 4.6 | 22.4 |
| `meta-llama/Llama-3.2-3B-Instruct` | LlamaForCausalLM | BF16 safetensors | 6.0 | 18.5 |
| `bartowski/Mistral-Nemo-Instruct-2407-Q4_K_M` | llama (GGUF) | Q4_K_M | 7.0 | 15.1 |
| `bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M` | llama (GGUF) | Q4_K_M | 13.3 | 7.6 |
| `mistralai/Ministral-3-3B-Instruct-2512` | Mistral3ForConditionalGeneration | BF16 safetensors | 7.2 | 17.2 |
| `Qwen/Qwen2.5-1.5B-Instruct-Q2_K` | qwen2 (GGUF) | Q2_K | 0.7 | 113.3 |
| `Qwen/Qwen2.5-1.5B-Instruct-Q3_K_M` | qwen2 (GGUF) | Q3_K_M | 0.9 | 95.0 |
| `Qwen/qwen2-1_5b-instruct-q4_0` | qwen2 (GGUF) | Q4_0 | 0.9 | 98.5 |
| `bartowski/Qwen2.5-1.5B-Instruct-Q4_0` | qwen2 (GGUF) | Q4_0 | 0.9 | 98.9 |
| `Qwen/Qwen2.5-1.5B-Instruct-Q4_0` | qwen2 (GGUF) | Q4_0 | 1.0 | 100.2 |
| `Qwen/Qwen2.5-1.5B-Instruct-Q4_K_M` | qwen2 (GGUF) | Q4_K_M | 1.0 | 89.5 |
| `Qwen/Qwen2.5-1.5B-Instruct` | Qwen2ForCausalLM | BF16 safetensors | 2.9 | 37.4 |
| `Qwen/Qwen2.5-7B-Instruct-Q4_K_M` | qwen2 (GGUF) | Q4_K_M | 4.4 | 24.2 |
| `bartowski/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M` | qwen2 (GGUF) | Q4_K_M | 4.4 | 24.9 |
| `Qwen/Qwen2.5-3B-Instruct` | Qwen2ForCausalLM | BF16 safetensors | 5.8 | 18.6 |
| `bartowski/Qwen2.5-14B-Instruct-Q4_K_M` | qwen2 (GGUF) | Q4_K_M | 8.4 | 12.3 |
| `bartowski/Qwen_Qwen3-0.6B-IQ3_M` | qwen3 (GGUF) | IQ3_M | 0.4 | 215.2 |
| `bartowski/Qwen_Qwen3-0.6B-IQ4_XS` | qwen3 (GGUF) | IQ4_XS | 0.4 | 201.1 |
| `bartowski/Qwen_Qwen3-0.6B-IQ4_NL` | qwen3 (GGUF) | IQ4_NL | 0.4 | 199.5 |
| `Qwen/Qwen3-0.6B-GPTQ-Int8` | Qwen3ForCausalLM | GPTQ Int8 (W8A16 resident) | 0.7 | 108.3 |
| `Qwen/Qwen3-0.6B` | Qwen3ForCausalLM | BF16 safetensors | 1.4 | 83.0 |
| `Qwen/Qwen3-1.7B-Q8_0` | qwen3 (GGUF) | Q8_0 | 1.7 | 54.1 |
| `Qwen/Qwen3-1.7B-GPTQ-Int8` | Qwen3ForCausalLM | GPTQ Int8 (W8A16 resident) | 1.9 | 47.7 |
| `Qwen/Qwen3-4B-Q4_K_M` | qwen3 (GGUF) | Q4_K_M | 2.3 | 38.1 |
| `Qwen/Qwen3-4B-Q5_0` | qwen3 (GGUF) | Q5_0 | 2.6 | 35.7 |
| `Qwen/Qwen3-4B-AWQ` | Qwen3ForCausalLM | AWQ 4-bit (W4A16 resident) | 2.7 | 41.5 |
| `Qwen/Qwen3-4B-Q5_K_M` | qwen3 (GGUF) | Q5_K_M | 2.7 | 37.8 |
| `Qwen/Qwen3-4B-Q6_K` | qwen3 (GGUF) | Q6_K | 3.1 | 32.7 |
| `Qwen/Qwen3-8B-Q4_K_M` | qwen3 (GGUF) | Q4_K_M | 4.7 | 22.7 |
| `Qwen/Qwen3-4B-Instruct-2507-FP8` | Qwen3ForCausalLM | FP8 (E4M3, block-wise) | 8.2 | 14.5 |
| `Qwen/Qwen3-14B-Q4_K_M` | qwen3 (GGUF) | Q4_K_M | 8.4 | 12.5 |
| `Qwen/Qwen3.5-4B` | Qwen3_5ForConditionalGeneration | BF16 safetensors | 7.8 | 12.4 |
| `unsloth/Qwen3.5-0.8B-Q4_K_M` | qwen35 (GGUF) | Q4_K_M | 0.5 | 100.9 |
| `Qwen3.8-27B-Q2_K` | qwen35 (GGUF) | Q2_K | 10.1 | 8.1 |
| `google/gemma-2b-it` | GemmaForCausalLM | BF16 safetensors | 4.7 | 23.8 |
| `bartowski/gemma-2-2b-it-Q4_K_M` | gemma2 (GGUF) | Q4_K_M | 1.6 | 59.6 |
| `google/gemma-2-2b-it` | Gemma2ForCausalLM | BF16 safetensors | 4.9 | 22.7 |
| `bartowski/gemma-2-9b-it-Q4_K_M` | gemma2 (GGUF) | Q4_K_M | 5.4 | 18.6 |
| `google/gemma-3-1b-it` | Gemma3ForCausalLM | BF16 safetensors | 1.9 | 53.5 |
| `bartowski/google_gemma-3-4b-it-Q4_K_M` | gemma3 (GGUF) | Q4_K_M | 2.3 | 41.8 |
| `bartowski/google_gemma-3-12b-it-Q4_K_M` | gemma3 (GGUF) | Q4_K_M | 6.8 | 14.4 |
| `unsloth/gemma-4-12b-it-Q4_K_M` | gemma4 (GGUF) | Q4_K_M | 6.6 | 14.4 |
| `google/gemma-4-E2B-it` | Gemma4ForConditionalGeneration | BF16 safetensors | 9.5 | 24.9 |
| `microsoft/Phi-3-mini-4k-instruct-Q4` | phi3 (GGUF) | Q4 | 2.2 | 44.1 |
| `bartowski/Phi-3.5-mini-instruct-Q4_K_M` | phi3 (GGUF) | Q4_K_M | 2.2 | 45.4 |
| `microsoft/Phi-3.5-mini-instruct` | Phi3ForCausalLM | BF16 safetensors | 7.1 | 16.2 |
| `microsoft/Phi-4-mini-instruct` | Phi3ForCausalLM | BF16 safetensors | 7.2 | 15.6 |
| `bartowski/phi-4-Q4_K_M` | phi3 (GGUF) | Q4_K_M | 8.4 | 12.3 |
| `ibm-granite/granite-3.3-2b-instruct-Q4_K_M` | granite (GGUF) | Q4_K_M | 1.4 | 59.8 |
| `ibm-granite/granite-3.3-8b-instruct-Q4_K_M` | granite (GGUF) | Q4_K_M | 4.6 | 21.5 |
| `ibm-granite/granite-3.3-2b-instruct` | GraniteForCausalLM | BF16 safetensors | 4.7 | 23.3 |
| `ibm-granite/granite-3.3-2b-instruct-F16` | granite (GGUF) | F16 | 4.7 | 11.4 |
| `allenai/OLMoE-1B-7B-0924-Instruct` | OlmoeForCausalLM | BF16 safetensors, 64 experts × top-k 8 | 12.9 | 35.1 |
| `openai/gpt-oss-20b` | GptOssForCausalLM | MXFP4 experts + BF16, 32 experts × top-k 4 | 12.8 | 16.6 |

### Embeddings

Embedding models are verified by parity against the reference stack rather than throughput: identical token ids and cosine similarity between our output and sentence-transformers on fixed sentence fixtures (F32 on CPU for the contract test in the repo, BF16 on Metal end to end).

| Model | Class | Pooling | Parity (cosine) |
|---|---|---|---|
| `ibm-granite/granite-embedding-125m-english` | RobertaModel (bidirectional encoder) | CLS + L2 | 0.99999 CPU / 0.99998+ Metal |
| `Qwen/Qwen3-Embedding-0.6B` | Qwen3 (causal embedder) | last token + L2 | 0.999+ CPU / 0.9996+ Metal |

### SSD expert streaming

Streamed models use a different protocol (the throughput depends on the expert-cache budget, so runs pin it explicitly): median of 3 warm generations at temperature 0.

| Model | Cache | Decode tok/s | Notes |
|---|---|---|---|
| `Qwen/Qwen3.6-35B-A3B-FP8` (36 GB checkpoint) | 3.4 GB pinned | 4.0 | F8-resident cache + native F8 GEMV; deterministic, correctness battery green |
| `openai/gpt-oss-20b` streamed | 4 GB pinned | 6.5 | Byte-identical to the resident run; hot-cache streaming matches resident speed (13.2 vs 12.3) |

### Qwen3.5 (hybrid linear attention)

The Qwen3.5 family additionally went through a 13-test adversarial battery per format: multi-needle recall over 2.6k tokens, adversarial repeated-token prompts, long-generation repetition detection, multi-turn state tracking, byte-identical batched-vs-single greedy decode, mixed prefill/decode concurrency, structured output, sampling health, streaming parity, logprobs, reasoning checks, and throughput.

| Model | Format | Resident | Decode tok/s* | conc=4 aggregate | Battery |
|---|---|---|---|---|---|
| `Qwen/Qwen3.5-4B` | BF16 safetensors | 8.7 GB | 8.8 | 25.1 (2.7×) | 13/13 |
| `cyankiwi/Qwen3.5-4B-AWQ-4bit` | compressed-tensors INT4 (W4A16 resident) | 3.1 GB | 24.6 | 36.1 (1.5×) | 13/13 |
| `cyankiwi/Qwen3.5-4B-AWQ-BF16-INT4` | mixed BF16 DeltaNet + INT4 attn/MLP | 4.4 GB | 15.9 | 30.3 (1.9×) | 13/13 |
| `unsloth/Qwen3.5-4B-GGUF` (Q4_K_M) | GGUF (`qwen35` arch) | 2.5 GB | 24.1 | n/a | 12/13** |

\* Median of three 150-token completions, prefill included, as measured by the battery; the table above carries the sweep's current figures.

\*\* Quality loss of the Q4_K_M quantization on one marginal reasoning prompt, not a runtime defect: the same weights answer correctly when prompted step-by-step, and batched-vs-single decode stays byte-identical.

### Performance notes

- Decode on Apple Silicon is weight-bandwidth-bound: quantized checkpoints scale roughly with bits-per-weight, and single-stream tok/s tracks resident model size.
- Concurrent decode (2-8 sequences) shares one weight read per forward across the batch for GGUF and AWQ-layout checkpoints (batched GEMV kernels). Examples at concurrency 4 (aggregate): Qwen3-4B-AWQ 17.6 to 47.7 tok/s; GGUF Q4_K_M conc=8 reaches ~55 tok/s aggregate. GPTQ-layout checkpoints do not yet have the batched kernel and degrade under concurrency.
- AWQ/GPTQ/INT4 weights stay packed on Metal: Qwen3-4B-AWQ runs in ~2.5 GB resident vs ~7.5 GB if dequantized.
- GGUF loading is zero-copy mmap with parallel materialization (Qwen3-4B-Q4_K_M loads in ~2.7 s).
- `openai/gpt-oss-20b` (20.9B params) runs in ~13 GB resident; `gpt-oss-120b` shares the architecture and should load given enough memory, but is untested.
- Qwen3.5 prefill is GEMM-compute-bound (~230 tok/s on the BF16 4B); quantized checkpoints prefill faster.
- On macOS 26 with an M5, prefill runs on Metal 4 TensorOps (neural accelerator): dense GEMMs, packed-quant GEMMs (tile-staged dequantization, no dense-weight materialization), and FlashAttention. TTFT on a ~1.3k-token prompt improves 25-61% vs the standard kernels (dense 0.6B -50%, AWQ 4B -61%, GPTQ-Int8 1.7B -37%, Qwen3.5 4B -25%); decode is unaffected (bandwidth-bound). Older macOS/hardware falls back to the standard kernels automatically.

## Contributing
Contributions are welcome! If you want to contribute, please follow these steps:

1. Fork the repository and create a new branch for your feature or bug fix.
2. Make your changes and commit/push them with clear and descriptive messages.
3. Open a pull request against the `main` branch with a detailed description of your changes and the problem they solve.

Enable local pre-commit checks (recommended for contributors)

```bash
chmod +x .githooks/pre-commit
git config core.hooksPath .githooks
```

The pre-commit hook runs formatting and strict clippy checks before each commit, helping to maintain code quality and consistency. You can run the checks manually with `cargo fmt` and `cargo clippy -- -D warnings`.

## License
The code in this repository is made available under the Apache 2.0 license. See [LICENSE](LICENSE) for details.
