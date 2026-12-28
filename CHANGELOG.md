# Changelog

All notable changes to this project will be documented in this file.

## 0.1.4 (2026-12-28)

A patch that answers a prompt sooner with the same bits and keeps a long prompt from running the GPU out of memory. A GGUF prompt is prefilled 5 to 30% sooner, Flash Attention over a prompt takes half the time, and an IQ4_XS or IQ4_NL checkpoint decodes 8 to 10% faster: none of the three moves a bit of an output. A model whose weights leave the GPU little room, Phi-3.5-mini at a context of 8192, answered HTTP 500 to a long prompt and then to every request: the KV buffers now take the memory they are counted for, and a server that runs out of memory answers the next request. `oxydllm pull` uses the token saved by `huggingface-cli login` and refuses a checkpoint quantized by MLX before downloading it. The gate was a sweep of the 67 checkpoints with the 0.1.3 binary run beside this one on each: no runtime defect, the same tokens and the same logprobs on the 64 that both serve, and long prompts in a row at a context of 8192 answered on the 62 chat checkpoints that load.

### New Features

- `oxydllm pull` and `oxydllm estimate` use the token saved by `huggingface-cli login` when neither `--token` nor `HF_TOKEN` gives one. A gated repository answered 401 beside a valid saved token. The file is looked for where the Hugging Face tooling keeps it: `HF_TOKEN_PATH`, else `token` under `HF_HOME`, else under `~/.cache/huggingface`. `pull` prints where the token it sends came from, never the token, and a 401 on a token that was sent says the token was refused instead of asking for one.

### Performance and Efficiency

- A GGUF prompt is prefilled 5 to 30% sooner with the same bits: outputs byte-identical to 0.1.3, tokens and logprobs, on ten GGUF checkpoints, on prompts from about 20 to about 750 tokens. Three changes to the quantized GEMM of the prefill, none of which changes the order of a sum. The dequantization of a tile tested a bound for every weight that the host already guarantees, a row being a whole number of blocks: without the test the GEMM runs 9 to 42% faster by format, most on the formats that share one dequantizer (Q2_K, Q3_K, Q5_K, IQ4_XS, the legacy Q4_0 to Q8_0). A tile that is not full costs nearly what a full one costs, so the rows of a prompt are now cut across tiles of different heights: 616 tokens take two tiles of 256 rows and one of 128 where they took three of 256. And the tall tile is 256 rows by 32 columns instead of 128 by 64, stepping through the inputs 128 at a time; 128 by 64 stays for a weight wider than 10240 outputs once the rows pass 512. Timed from the client on an M5, 0.1.3 to now, a prompt of 606 to 704 tokens: Qwen3-0.6B IQ4_XS 148 to 114 ms; Qwen2.5-1.5B Q2_K 279 to 200 ms, Q3_K_M 278 to 202, Q4_K_M 252 to 200, Q4_0 251 to 197; Phi-3-mini Q4 904 to 701; Granite 3.3 8B Q4_K_M 1458 to 1074; Qwen3-4B Q5_K_M 743 to 518; DeepSeek-R1 7B Q4_K_M 1006 to 779; Qwen3.5-0.8B Q4_K_M 452 to 430. A prompt of 13 to 69 tokens is answered 8 to 35% sooner: Qwen3-0.6B IQ4_XS 17.3 to 11.3 ms, Qwen2.5-1.5B Q2_K 31.8 to 21.8, Granite 3.3 8B 100 to 85.
- Flash Attention over a prompt takes half the time, again with the same bits. The kernel copied each block of 32 value rows into threadgroup memory before multiplying it by the attention weights, 128 reads and 128 writes a thread a block, and the copy was half its time. The values are now read where they lie, as the keys always were, and only a block short of the tile, the last of a prompt, is still copied for its zero padding. The kernel alone at 615 tokens: 1.12 to 0.56 ms a layer on the heads of Qwen3-0.6B, 0.80 to 0.41 on those of Qwen2.5-1.5B, 1.85 to 0.93 on those of DeepSeek-R1 7B, with the output bits unchanged on 474 cases: heads 64, 128 and 256 wide, cold, behind a cached prefix, with a sliding window, on a view into the cache. From the client, on top of the entry above, a prompt of 606 to 704 tokens: Qwen3-0.6B IQ4_XS 113 to 93.5 ms; Qwen2.5-1.5B Q2_K 199 to 183, Q3_K_M 203 to 186, Q4_K_M 200 to 183.5, Q4_0 196 to 180; Granite 3.3 8B Q4_K_M 1071 to 1011; Qwen3-4B Q5_K_M 518 to 470; DeepSeek-R1 7B Q4_K_M 779 to 746; Qwen3.5-0.8B Q4_K_M 432 to 427. It serves every BF16 model with heads of those widths, safetensors too: Qwen2.5-0.5B-Instruct (64 wide) 68 to 62 ms, Gemma 3 270M (256 wide, sliding window) 51 to 37. Phi-3-mini, whose heads are 96 wide, goes through the other kernel and does not change, and a short prompt, one block short of the tile, does not either. Outputs byte-identical to 0.1.3 on the ten GGUF checkpoints of the entry above, the two safetensors ones and the embedder.
- An IQ4_XS or IQ4_NL checkpoint decodes 8 to 10% faster, with the same bits. A weight of these two formats is one of sixteen values named by a nibble, and reading that value from the constant table was the largest cost of the single-row kernel after the weights themselves. The kernel now reads the sixteen values from a copy in threadgroup memory, and computes one output row a threadgroup instead of four, since the copy costs a larger threadgroup more than it saves. The kernel alone, a call on the four weight shapes of Qwen3-0.6B (2048x1024, 1024x1024, 3072x1024, 1024x3072): IQ4_XS 10.7, 5.1, 15.9 and 14.5 us to 9.0, 4.5, 13.5 and 13.0; IQ4_NL 10.2, 5.2, 15.3 and 15.7 to 9.2, 4.6, 13.8 and 13.5; a batch of eight rows 1 to 3% sooner; IQ3_S, which has no such table, unchanged. The output bits are unchanged on 210 cases: the three formats, fourteen shapes, batches of 1, 2, 3, 5 and 8 rows. From the client, 128 streamed tokens of `bartowski/Qwen_Qwen3-0.6B-IQ4_XS`: about 217 tok/s on 0.1.3 against 234 to 240, three alternations of four requests. Outputs byte-identical to 0.1.3, tokens and logprobs, on that checkpoint, the seven other GGUF checkpoints on disk and the embedder, and a token decoded beside others gets the bits it gets alone. The K-quant formats do not change: a decode token of Qwen2.5-1.5B Q4_K_M spends 89% of its time in kernels that already read their weights at 110 to 130 GB/s, the rate of the memory.

### Reliability and Correctness

- `oxydllm pull` refuses a checkpoint quantized by MLX before downloading it, and the loader gives the same reason for one already on disk. MLX packs each weight in 32-bit words beside a scale and an offset per group of inputs, a layout that is not read yet: `pull` fetched every file of `mlx-community/Qwen2.5-0.5B-Instruct-4bit` and the load answered 500 with `FFN shape mismatch at model.layers.0.mlp: gate/up dim0 must both be 608`. A float checkpoint converted by MLX is an ordinary safetensors one and loads: `mlx-community/Qwen2.5-0.5B-Instruct-bf16` gives the tokens and the logprobs of `Qwen/Qwen2.5-0.5B-Instruct`.
- A long prompt no longer runs the GPU out of memory on a model whose weights leave it little room, and a server that did run out answers the next request. `microsoft/Phi-3.5-mini-instruct` served with `--max-context-len 8192` on an M5 with 24 GB answered HTTP 500, `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)`, to a prompt of 4770 tokens that came after nine shorter ones, and after a second such failure to every request, short ones too, until it was restarted; 0.1.3 does the same. Three causes. The KV pool and the contiguous key and value buffers of a sequence were drawn from candle's Metal buffer pool, which rounds every size up to a power of two: a segment of 48 MiB held 64 and a buffer of 35 MiB held 64, memory the ceiling granted to the pool never counted. They now take a buffer of exactly their size, and the model at rest holds 10.18 GiB where it held 11.20. A prompt prefilled in chunks outgrew the buffer of every layer chunk after chunk, and the buffer it left and the copy that moved its tokens stayed until the chunk ended: a prefill now sizes the buffer of its first chunk for the whole prompt, and a buffer outgrown while decoding goes back to the device at once. And candle gives back the buffers nothing uses only at a wait that succeeds, while the last step of a request is followed by none and the wait after a failed command buffer reports the failure and frees nothing: the engine now drains the device when a sequence leaves, and again after a step that failed. On that model at that context the ten prompts are all answered and the one of 4770 tokens peaks at 13.84 GiB, against a failure at 18.17; a prompt of 8000 tokens peaks at 15.60 to 16.44 GiB, against a failure at 21.69; three prompts of 3840 tokens at once, four of 2820 and two of 5794 peak at 13.96 to 14.88 GiB. At a context of 16384 prompts of 11060 and 11570 tokens peak at 16.99 and 17.63 GiB, and a prompt larger than the KV pool is refused with HTTP 400. With the old rounding put back to force the failure, the short prompt after the HTTP 500 is answered and the server is back at 12.04 GiB, where it stayed at 21.7 and failed every request. No prompt is slower: 512 words take 93.5 ms against 93.8 on Qwen3-0.6B IQ4_XS and 183.1 against 183.0 on Qwen2.5-1.5B Q4_K_M, and the first prompt of a new length, 1767 tokens, 354.1 against 356.4. Two tests hold it: one reads the length of the Metal buffer behind a segment and behind a contiguous buffer, one counts the buffers a chunked prefill retires. Outputs byte-identical to 0.1.3, tokens and logprobs, on the 64 checkpoints of the gate that both binaries serve, that model at a context of 4096 among them; at 8192 it gives the same bytes on the nine prompts 0.1.3 answers. Long prompts sent in a row to one server at a context of 8192, the longest 95% of it, then two at once and a long answer, are answered, or refused with HTTP 400 past the model's own context, on the 62 chat checkpoints of the gate that load.

### Tests

- `candle_quantized_matmul_stays_fast` passes on the first of sixteen rounds over its floor instead of judging a single round, and a failure lists every round. One round failed CI at 532 GFLOPS against a floor of 750, timed while three other Metal tests of the suite used the runner's GPU, and passed when run again on the same commit. Whatever shares the GPU only slows a round, so one round over the floor shows the kernel is fast and a kernel that regressed never gives one.

## 0.1.3 (2026-12-26)

A patch that decodes concurrent sequences faster with the same bits and corrects what the first run of the CUDA build on real hardware showed. On Metal a decode step reads all its greedy tokens back at once and RoPE rotates queries and keys where they lie: six concurrent sequences gain 7 to 17% in total. On CUDA, run on Ada Lovelace cards only, the KV cache is sized from the card, FP8 checkpoints load, a light float checkpoint runs in F32 so that its answer no longer follows the prefix cache, and the installer says when the CUDA 13 libraries are missing; a GGUF or a heavier checkpoint can still answer a first and a repeated request differently on a card. `oxydllm run` keeps the answers of a model whose template mentions reasoning, and `serde_json` and `url` are updated for four advisories. The gate was a sweep of the 66 checkpoints against 0.1.2 with no runtime defect, and the 0.1.2 binary run beside this one on 23 of them: the same tokens and the same logprobs.

### Performance and Efficiency

- A decode step reads the greedy tokens of all its sequences back from the GPU once. Each plain greedy sequence used to cost two round trips per token, one for the argmax and one for the sum that guards against NaN logits; the row argmaxes and row sums now leave as one tensor. The tokens are the same, byte for byte on the eight GGUF checkpoints on disk, alone and six at once. One sequence gains about 1%; six concurrent sequences go from 355 to 417 tok/s in total on Qwen3-0.6B IQ4_XS and from 184 to 200 on Qwen2.5-1.5B Q4_K_M. Requests with logprobs, penalties, a temperature or a constrained format sample as before.

- RoPE rotates the queries and the keys of a layer where they lie instead of concatenating them first, one copy of both less per layer. Byte-identical; the first token of a prompt of about two thousand tokens arrives 1% sooner on Qwen3-0.6B IQ4_XS (560 to 556 ms) and 2-3% sooner on Qwen2.5-1.5B Q4_K_M (826 to 805 ms).

### Reliability and Correctness

- `oxydllm run` shows and keeps the answer of a model whose template mentions reasoning but that answers without a thinking marker. Granite 3.3 had every reply printed dimmed after `Thinking...`, the dimming leaked into the next prompt, and the reply was left out of the conversation, so the model forgot each turn. The channel now starts inside a thought only when the prompt has opened one, as the HTTP path already does, and the terminal's colour is restored at the end of each reply.

- CUDA, first run on real hardware (RTX 4000 Ada and RTX 2000 Ada on rented pods; the backend had only ever been compiled). Four things it showed are corrected; none of them changes anything on Metal.
  - The KV cache is sized from the card. Off macOS the budget was a share of the host's RAM, so a 20 GB card in a 503 GB host announced a 327 GB budget and granted Granite 3.3 2B a 62 GB pool; only the pool growing lazily and short prompts kept the card from running out. The free and total memory now come from the driver for the card named by `--devices`: 19.4 GB of budget, a 6.2 GB pool, and eight concurrent 2.9k-token prompts peak at 12.0 GB where 0.1.2 reached 17.9.
  - FP8 checkpoints load and answer. candle 0.11.1 looks its CUDA kernels up as `cast_f8e4m3_f32` while they are compiled as `cast_f8_e4m3_f32`, so every operation on an FP8 tensor failed on a card: Qwen3-4B-Instruct-2507-FP8 answered 500 at the first forward and Ministral-3-3B at load. The weights are now widened on the CPU at load, as on Metal, and occupy their BF16 size.
  - A float safetensors checkpoint runs in F32 when its widened weights take no more than half the card. In BF16 the products go through cuBLAS, which rounds differently with the number of rows, so a greedy answer followed how much of the prompt the prefix cache already held: Qwen2.5-1.5B gave one prompt three answers, one of them with doubled words. In F32 it gives one, the answer Metal gives, also under four concurrent requests, at 41 tok/s instead of 61 and twice the memory. A heavier checkpoint keeps BF16 and the dependence; the load log says which dtype was chosen. Packed-integer checkpoints and GGUF are unchanged, and a GGUF has the same dependence: on Qwen2.5-1.5B Q4_K_M seven prompts in ten get one answer from a first request and another from every repeat, six in ten on 0.1.2, each of the two the same across restarts.
  - Off Metal the attention softmax of a half-precision row is computed in F32 and rounded once, as the Metal kernel does. Summed in BF16 the denominator stops growing at 256 times a term.

- `oxydllm pull` on a build without Metal refuses a GGUF holding importance-quantized tensors (IQ4_XS, IQ4_NL, IQ3_S) from its header. Their kernels exist on Metal only, and a CUDA or CPU build downloaded the file whole and then answered 500 at load.

- The installer says when the CUDA 13 runtime libraries a CUDA build links against (`libcublas.so.13`, `libcudart.so.13`, `libcurand.so.10`) are missing, with the packages that provide them. On a machine with an older CUDA toolkit the binary stopped at start with `error while loading shared libraries`; the README states the requirement and what the first run on Ada Lovelace hardware established. When the installed binary cannot start, the summary says so instead of printing an empty version under "installed successfully".

### Dependencies

- `url` 2.5.8 to 2.5.9 and `form_urlencoded` 1.2.2 to 1.2.3, for RUSTSEC-2026-0592 (stack overflow in `Url::origin()` on nested `blob:` URLs), which the engine reaches only through `reqwest`.
- `serde_json` 1.0.149 to 1.0.157, for RUSTSEC-2026-0650 (stack overflow on parsing untrusted input into a `Value`), RUSTSEC-2026-0649 and RUSTSEC-2026-0659.

## 0.1.2 (2026-11-15)

A patch for answers that depended on something other than the prompt. A prompt longer than a model's sliding window, a long prompt on a hybrid GatedDeltaNet model and any prompt on a GGUF with float weights could get different logits alone, from the prefix cache and in a batch; each now gets the same bits in all three, and the float GGUF files decode twice as fast for it. A model that thinks without being asked returns its reasoning instead of an empty answer, a chat template with a `generation` block compiles, and `pull` tells apart two builds of one quantization. The gate was three sweeps of the 66 checkpoints against 0.1.1, with new scenarios that repeat and repack long prompts: no runtime defect and nothing worse than 0.1.1 in the last one.

### Reliability and Correctness

- A model that thinks without being asked returns its reasoning in `reasoning_content` unless the request sets `enable_thinking` to `false`. Before, the reasoning was dropped unless the request asked for it, so the DeepSeek-R1 distills, which open `<think>` as their first token whatever the request says, answered an empty `content` with `finish_reason` `length` and the tokens spent whenever the budget ran out inside the thought; gpt-oss follows the same rule. Streamed replies carry the reasoning deltas the same way.

- A model with sliding-window layers (Gemma 2 and 3, any checkpoint with a window) answers a prompt longer than its window with the same logits alone, from the prefix cache and inside a batch. The prefill attention kernels fold the keys into the running softmax a tile at a time, counting tiles from the first key they are handed, and a windowed layer handed over whatever its buffer held, which starts where the last compaction left it: on gemma-3-1b-it a 1262-token prompt gave a first-token logprob of -0.0029744 in a six-way batch and -0.0028464 asked again by itself, in 0.1.0 and 0.1.1 alike. The keys now start on a multiple of 128 tokens in the sequence, which every kernel's tile divides, and the windowed cache keeps that much more margin so such a start is always in it. A windowed model's logits past its window therefore differ from 0.1.1's, which were not one answer; prompts within the window, and every model without one, are byte-identical to 0.1.1.
- A windowed layer with a single KV head (Gemma 4 E2B; Gemma 3 1B takes the same path and was not seen to misbehave) no longer folds its key and value buffer over itself. When the live tokens reach the end of the buffer they move back to its front, and where the buffer was the one they were read from and source and destination overlapped, the move was one blit within one Metal buffer, since candle's `copy` shares the buffer it is asked to copy; what such a blit leaves depends on the GPU. In 0.1.0 and 0.1.1 the overlap was at most thirty tokens, fourteen of them inside the window of a decode step on a 1024-token buffer, and was not seen to change an answer. The wider margin of the entry above would have brought it to a hundred and forty tokens of the window: on the build with that margin Gemma 4 E2B gave one 1262-token prompt five different first logprobs in ten requests, found by the gate sweep before any release. An overlapping move now goes to another buffer of the pool; a test of twenty-eight layers folding at once holds it, and the same prompt gives one logprob thirty times in thirty.
- A hybrid GatedDeltaNet model (the Qwen3.5 family) answers a long prompt the same in a batch as alone. Its linear-attention layers scan a forward in blocks of 64 tokens counted from the forward's first, and a prompt cut across forwards in a batch was cut where the sequences ahead of it left room: Qwen3.5-0.8B gave a 1265-token prompt a different first-token logprob beside five short prompts than by itself in two or three rounds of four, in 0.1.0 and 0.1.1 alike. A prompt is now cut only at multiples of 64 tokens into itself, whatever shares the batch.
- A GGUF whose weights are stored as floats (the `f16` builds, and `f32` or `bf16` ones) answers a prompt the same cold, from the prefix cache and in a batch, as every other format does since 0.1.0. Such weights were the one kind still multiplied by candle's GEMM, in half precision and with a rounding that follows the row count: Granite 3.3-2b f16 gave a prompt's first token a logprob of -0.7306 cold and -0.7351 asked again, in 0.1.0 and 0.1.1 alike. The same held for the float tensors a quantized file keeps: the Q2_K build of Qwen3.8-27B stores the two gate projections of every GatedDeltaNet layer in F32, and a token decoded beside five others got a logprob of -0.008945 against -0.009016 alone. They are now held in BF16 and multiplied by the kernels a safetensors checkpoint is, the vocabulary projection in F32 through the row-invariant gemv in chunks of eight rows; Qwen3.8 then gives the same logprobs in a batch and alone over forty-three rounds of six prompts, where the build before failed the first. On the Granite file the first token of a 512-word prompt arrives in 436 ms against 1057 and a 128-token answer runs at 23.6 tok/s against 11.1; the logits of both files differ from 0.1.1's, which were not one answer, while files with no float projection are byte-identical to 0.1.1 (six compared).
- A chat template with a `generation` block compiles. transformers marks the assistant's tokens with `{% generation %}` ... `{% endgeneration %}`, which renders as its body and which our Jinja did not know, so every request to Qwen3.6-35B-A3B-FP8, whose template gained the block upstream, failed with a 500. The block is read as its body.
- `pull` tells apart two builds of one quantization in a repository. Files such as `X-Q4_K_M.gguf` and `X-UD-Q4_K_M.gguf` shared the label `Q4_K_M`, so `--variant Q4_K_M` took whichever the listing named first and the menu showed two rows with one name. The label now keeps what differs in the file names: the two are `Q4_K_M` and `UD-Q4_K_M`, each reachable by `--variant`, and when no build carries the bare label asking for it lists the choices instead of taking one. Repositories with one build per quantization keep the labels they had.

### Performance and Efficiency

- The safetensors loader builds one RoPE table per distinct rotary dimension and base instead of one per layer, as the GGUF loader does: 150 MB less on Granite 3.3-2b at a 32k context (forty layers, measured on the process footprint), the outputs byte-identical there and on Gemma 3 1B, whose local and global layers rotate on two bases.

- The head/sequence transposes of a prompt's attention are copied by a kernel of our own that moves whole rows. candle's strided copy resolves every element's index with a division and a remainder per dimension and took about a millisecond per call on a 612-token prompt, against 50 us for an elementwise pass over the same data, five or six times per layer (the q/k norms' input, RoPE's input, the KV cache's write, the attention output). A copy changes no bit: outputs byte-identical to 0.1.1 on the eight checkpoints compared. Time to first token on a 612-token prompt, median of six with the prefix cache missed: Qwen3-0.6B IQ4_XS 215 to 158 ms, Qwen3-4B Q5_K_M 876 to 766, Qwen2.5-1.5B Q4_K_M 284 to 264.

### Dependencies

- candle 0.11.1 (from 0.11.0): zip 9, so the four audit exclusions for candle's npz reader are gone; one `tokenizers` in the tree instead of two and 377 crates locked instead of 415; a Metal pipeline cache safe under concurrent loads and residency sets committed in batches. Outputs byte-identical to 0.1.1 on the eight GGUF checkpoints, the dense Granite and the embedder on disk. The loader's per-tensor enum holds candle's tensor behind its `Arc`, since the tensor grew.
- quinn-udp 0.5.16 (from 0.5.14) for RUSTSEC-2026-0538, a receive loop that can spin after a truncated datagram; it sits under reqwest's QUIC support.

## 0.1.1 (2026-11-11)

A patch for the two performance regressions the 0.1.0 determinism work left on GGUF checkpoints, found to be something else once measured at the kernel. The prefill of a short prompt went through the staged TensorOps GEMM in a tile sized for long prompts; the tile does not touch the bits, so the host now picks it by row count and the first token of an 8-word prompt arrives in half the time. The decode gemv kernels converted the activations once per output row; converting them once per block, with every output's arithmetic untouched, gives the same bits as 0.1.0 on every checkpoint on disk and more tokens per second, most of all when several sequences decode together.

### Performance and Efficiency

- The staged GEMM that prefills GGUF checkpoints takes a tile by row count: 32x32 up to 32 rows, 64x32 to 64, 128x32 to 128, 128x64 above. Every tile reduces `k` in the same order, so a prompt prefilled alone gets the bits it gets beside a long one (checked bit for bit across the tiles, and held by the row-invariance test). At sixteen rows the 32x32 tile serves the Q4_K gate/up projection of Qwen2.5-1.5B in 141 us against 351 before, and beats candle's quantized matmul on every block type and shape from nine rows, so the floor below which candle served prefills outside the engine is gone. Time to first token on an 8-word prompt, median of ten: Qwen2.5-1.5B Q4_K_M 51 to 26 ms, Q3_K_M 56 to 32, Q2_K 59 to 33, Q4_0 53 to 29, Phi-3-mini Q4 121 to 77, Qwen3.5-0.8B 46 to 37, Qwen3-0.6B IQ4_XS 28 to 18.
- The GGUF decode gemv kernels (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) convert and sum the activations once per block instead of once per output row; Q8_0 and Q6_K decode the weights of their span once per block, and the batch instantiations of Q3_K and Q5_K keep their rows' weights in registers across the batch while the single-row ones read as they go, one arithmetic under two loop orders. The arithmetic of every output is the one 0.1.0 ran, so the logits and the greedy tokens are identical byte for byte on the seven GGUF checkpoints on disk, and on sixty recorded kernel cases. Kernel time on the Qwen2.5-1.5B shapes: a single row of Q2_K 10-20% and Q3_K 13-25% faster on the big projections, Q4_K 8% on gate/up; a batch of eight rows 44% faster on Q6_K, 30% on Q8_0, 20% on the legacy quants, 10-15% on Q2_K and Q5_K, 4% on Q4_K; Q3_K batches of eight 6-13% slower, taken for the single-row gain. Keeping the weight words in registers was measured for Q4_K and Q2_K as well and rejected: it cost the single row 17-30% for 4% in the batch. End to end, ABAB with cooling pauses between runs: Qwen2.5-1.5B Q4_K_M 91.4 and 90.5 to 99.4 and 99.8 tok/s, Q3_K_M 95.8 and 96.0 to 106.2 and 106.4, Q2_K 106.8 and 114.4 to 128.0 and 128.3; a back-to-back round on all seven local GGUF checkpoints gave 5-14% more on each (Phi-3-mini Q4 38.3 to 43.1, Qwen3-0.6B IQ4_XS 185.8 to 203.1).
- The 3-6% that the forbidden reassociation was thought to cost the K-quant decode is not there: with reassociation allowed the kernels time the same in isolation and end to end (four quantizations, ABAB).

### Reliability and Correctness

- The startup log line that named the keep-alive read as if models had just been evicted; it reads as the setting it is.

### Build and Tooling

- The macOS release asset builds on the `macos-26` runner, the image the checks already run on, since GitHub retired `macos-14` under the first 0.1.1 release run and cancelled its build.
- The audit passes over the fourth zip extraction advisory (RUSTSEC-2026-0429) for the reason it passes over the first three: the crate is reached only through candle's npz reader, which this server never calls.

### Tests

- `gguf_kernel_time_probe` (ignored): kernel time of the gemv at one, four and eight rows, of the staged GEMM and of candle's matmul at the row counts a short prompt prefills, on the Qwen2.5-1.5B shapes, with `GGUF_PROBE_BITS=write|check` to record and compare the output bits across kernel changes.
- The full sweep of 2026-11-10/11 on the candidate, every checkpoint of the list pulled in pipeline: 66 of 67 served, memory flat on all, no runtime defect of the runtime's own; the eight test flips against the 0.1.0 sweep are sampling tests that flip on the 0.1.0 binary as well (penalties on Qwen3-4B Q5_K_M over forty runs each: 17 fails there, 19 here), one memory refusal with applications open, and the DeepSeek-R1 distills answering nothing on an eight-token budget because their template opens the thinking block the request did not ask for, which the 0.1.0 binary does ten times out of ten on the same file.
- The staged GEMM row-invariance test holds rows 33 and 200 against the row alone, so every tile is checked against the smallest; the floor test now asserts that nine rows take the staged GEMM in BF16 and that F32 logits of that many rows stay with candle's matmul.

## 0.1.0 (2026-10-30)

The release that leaves alpha. A token gets the same logits whatever shares its forward, on every path the server runs: the AWQ, GPTQ and dense BF16 projections join the GGUF ones, the MXFP4 and streamed FP8 experts of the mixture models follow the phase of the forward, and the sink attention of gpt-oss has its own Flash Attention kernel instead of a GEMM fallback whose bits leaked through the prefix cache into later answers. An eight-hour soak found and then confirmed the fix of a memory growth as old as the Metal backend, the autoreleased command encoders of candle's Metal backend that a Rust thread never freed. A truncated download resumes instead of being refused, the warm-up runs what a request runs, the packed-quant decode saves two dispatches per projection, and the Metal kernels are template kernels instead of backslash macros. The limits that belong to the models rather than to the runtime are written down, with llama.cpp giving the same answers where it was checked.

### Reliability and Correctness
- The AWQ and GPTQ paths give a token the same logits alone and in a batch, cold and behind a cached prefix, as the GGUF path does since alpha.16. The packed-quant linear now follows the phase of the forward, a decode step taking the fused gemv in chunks of eight rows and a prefill the TensorOps GEMM whatever its row count; the single-row GPTQ kernel is the batch implementation at one row, since the two reduced in different orders and differed in a hundred outputs of a projection; and the tied 4-bit vocabulary projection keeps its logits in the F32 the kernel accumulates in, where rounding to BF16 landed tokens on exact ties and a greedy pick between equals flipped between a cold prefill and a prefix-cache hit on Qwen3-4B-AWQ.

- Dense BF16 checkpoints, the FP8 ones dequantized to BF16 at load included, decode on a gemv of this crate's own: candle serves one row with its gemv and two or more with its tiled GEMM, which reduce in different orders, so a token of a dense checkpoint decoded beside others got other logits than decoded alone (the per-layer bisection on Qwen3-0.6B placed it in the first feed-forward). The kernel is one source instantiated for one row and for a batch of up to eight, with F32 accumulation and the same reduction whatever the row count, and the reference check covers the vocabulary projection's shape; a prefill keeps the TensorOps GEMM.

- An AWQ token decoded beside others got, in the projections wider than 8192 columns, other bits than decoded alone: the single-row kernel of a wide output splits K in sixteen where the batch kernel split it in thirty-two, and the split is the order of the sums. On Qwen3-4B-AWQ the gate and up projection is the one such layer; the per-layer bisection placed the first difference there, in the second block, and the greedy token flipped ten tokens later. The batch kernel of a wide output now splits K as the single-row one does; the kernel twin test runs on hidden-state-like activations and scales with full mantissas, since on round numbers the two kernels agreed by exactness and the test could not see the difference.

- The F32 vocabulary projection of AWQ and GPTQ checkpoints keeps the gemv in a prefill of any width: when more than eight sequences finished their prefill in one forward, their first logits came from the TensorOps GEMM in BF16 and could meet an exact tie that the gemv's F32 logits never meet; the gemv now serves them in chunks of eight rows, so a first token gets the logits its successors get.

- gpt-oss answered the same greedy request differently depending on what the server had served before, and a streamed request could differ from the non-streamed one just before it by one token. The sink models' prefill was the one attention path not built from row-invariant kernels: without sink support in Flash Attention it fell back to candle's GEMM, whose reduction depends on the row count, and when long prompts evicted the harmony preamble shared by every prompt from the prefix cache, whichever request recomputed it stamped its own bits on the cached keys and values that all later requests read. The tiled Flash Attention kernel now takes the per-head sink, as a key with no value that starts the running softmax, and serves every prefill of a sink model, cached tails included; the decode step keeps the sink SDPA kernel. Parity with the reference is tested with a sink alone, behind a cached prefix and within a sliding window.

- The AWQ and GPTQ decode kernels store their result themselves, in F32 for the logits and in the layer's dtype for the hidden states, where every projection used to zero an F32 accumulator before the kernel and cast it after: two dispatches per linear per decode step gone, and no bit changed, since the value stored is the accumulator rounded once.

- The warm-up runs the forwards a request runs, under the phases the engine states for them (a prefill of two prompts, a decode step of one sequence and of two, then a prefill of sixty-four tokens on a fresh cache), so the pipelines a prefill and a batched decode select are built before the model is marked Ready rather than inside the first request that reaches them; it took the row count's old paths before, which the engine no longer takes.

- The server's resident memory grew without bound on Metal, about 0.4 MB per chat request, which the eight-hour soak that gates this release saw as 1.5 GB to 6.4 GB over 12,400 requests with latencies flat. The growth was reachable memory, not a leak the tools flag: candle's Metal backend creates each command encoder and blit label as an autoreleased Objective-C object, and a thread without an autorelease pool, which a Rust thread is, keeps every one of them for its whole life, some three hundred encoders a decode step. The engine step and the embedding batch now run inside an autorelease pool that drains when they return. The growth predates this release: alpha.16 grew by 38 MB per hundred requests and alpha.12.2, on candle 0.10, by 208.

- A model refused at load for memory, by the KV budget, by the streamed-expert envelope or by the memory budget after loading, answers the waiting requests with 503 and the reason, where it answered 500 as if the server were broken: the condition is the machine's and clears once memory is freed, and a client can tell it from a defect. A model that is not there answers 404 with `model_not_found`.

- A single-file safetensors download that stopped short could not be resumed: `pull` saw the directory and refused with "already exists", though its own message had promised a resume, and the server tried to load the truncated file and answered 500. A weights file shorter than its header promises now counts as incomplete, so `pull` resumes it and nothing serves it.

### Build and Tooling
- The Metal kernels that a backslash macro used to stamp out under two or more names are template kernels with explicit `[[host_name]]` instantiations: the same bodies, readable as code, 821 continuation lines gone from the two sources; the kernel tests pass bit for bit, the inventory test reads the host names, and the eight local checkpoints (K-quants, Q4_0, IQ4_XS, Phi-3, the hybrid Qwen3.5 and the embedder) answer token for token and bit for bit as before.

- No lint suppression is left in the tree: the five `#[allow]` attributes gave way to parameter structs (`PoolSpec` for the KV pool, `Fetch` for a download, `FlashAttnCall` for the attention entry points, one for the engine test driver), a type alias for the GGUF loader's result, and the current Metal math-mode API in place of the deprecated fast-math switch, with the same mode.

- `objc2` is a direct optional dependency of the Metal feature, for the autorelease pool around the engine step; it was already in the tree through the Metal bindings.

### Tests
- The full sweep of 67 checkpoints on the release binary: 65 served through the whole battery, every memory slope flat, no runtime defect; the two refused at load are the documented machine limits and the one not served the mixture GGUF `pull` refuses by design.

- An eight-hour soak on the release binary, mixed chat, streamed chat and embeddings every two seconds, 12,262 requests, none failed, resident memory flat over the last four hours; the run before the fix grew by 4.9 GB on the same load.

- 511 unit tests green: the single-row and batch instantiations of the dense BF16, AWQ, GPTQ (4 and 8 bit) and native F8 kernels are checked bit for bit on a model's projection shapes; the AWQ and GPTQ kernels' BF16 and F16 stores are checked bit for bit against their F32 result rounded, for one row and for a batch; the packed-quant layer is checked for its F32 vocabulary output, for a decode batch past the gemv's eight rows against the rows alone, and for a prefill of four rows against one of seventy; the staged packed-quant GEMM and the MXFP4 mul_mm are checked row by row against the row alone across the tile boundary; and the tiled Flash Attention is checked against the reference with a sink, alone, behind a cached prefix and within a sliding window.

## 0.0.0-alpha.16

A request gets the same logits whatever else the server is doing: a prompt prefilled alone, beside other prompts or behind a cached prefix, and a token decoded alone or in a batch of up to eight sequences, now give the same bits, on GGUF checkpoints of every quant type candle decodes and on the importance-quantized ones. The kernels were chosen by the row count of the forward, and the row count depends on scheduling: a prompt of twenty tokens went to candle's tiled GEMM alone and to the TensorOps GEMM packed with three others, a cached prompt's uncached tail to a matvec, a token decoded alone to candle's matvec and beside others to candle's tiled GEMM, and every one of those reduces in its own order, which moved logprobs by up to a tenth and flipped greedy picks at near-ties. The engine now states the phase of each forward, prefill or decode, a prefill never shares a forward with a decode step, and the kernels follow the phase: a prefill takes the TensorOps GEMM whatever its row count (and the flash attention kernel for its last token on its own, and the chunked scan for a Gated DeltaNet layer's single-token piece), a decode step takes the crate's own GGUF gemv kernels, which were compiled but never dispatched since the move to candle's quantized matmul, each quant type one source instantiated for one row and for a batch, with floating-point reassociation forbidden in the kernel sources: with it allowed, as fast math does, two instantiations of the same source differed in a few outputs of every ten thousand, enough to move one layer of a real model by a unit in the last place, and without it the single-row and batch kernels of the GGUF, importance-quantized and AWQ families give a row the same bits. The vocabulary projection takes its logits from the gemv in F32. The dense BF16 checkpoints are not there yet: candle serves one decode row with its gemv and two or more with its tiled GEMM, so a dense token decoded beside others can still differ from the same token decoded alone in the last bits; padding the single row onto the GEMM made the two agree at a third of the decode speed, so a gemv of this crate's own is the next step. Decode speed moves both ways with the kernels: with reassociation allowed the crate's gemv ran 2 to 9 percent faster than candle's path on every GGUF checkpoint measured, and forbidding it gives back most of that on the K-quants (Qwen2.5-1.5B Q4_K_M 93.6 to 90.2 tok/s, Q2_K 123 to 112, Q3_K_M 95.5 to 92.9, Phi-3-mini Q4 43.8 to 43.0) while the legacy, importance-quantized and Qwen3.5 checkpoints stay ahead (Q4_0 98.7 to 100.6, IQ4_XS 182 to 202, Qwen3.5-0.8B 93.6 to 99.1); the reassociation the compiler did is interleaving the kernels can do themselves, which is the next pass on them. A prompt of eight words costs 7 to 19 ms more on a GGUF checkpoint, since its prefill now takes the TensorOps GEMM, and 9 ms less on a dense one; longer prompts are unchanged. The ten tiled GEMM kernels the GGUF path once had are gone, and a test now fails on any kernel the Rust code stops dispatching.

GGUF files that mix importance-quantized tensors into a K-quant build now load. unsloth's UD-Q4_K_M and UD-Q4_K_XL variants keep most of the feed-forward weights in IQ4_XS, with IQ4_NL and IQ3_S beside them, and were refused at the download step because candle has no name for those types. The engine now reads the header itself, holds those weights in buffers of its own, and multiplies by them with its own kernels: a matvec for decode and the staged TensorOps GEMM for prefill. The remaining IQ types and the ternary ones are still refused before the download.

The server sizes itself. KV blocks stay exact while the capacity a model asks for fits the memory it may safely use and quantize losslessly when it does not, so Phi-3-mini serves eight concurrent sequences in 3.25 GB where it served four in 6.0. Loading a model that does not fit now evicts idle ones to make room instead of failing, which previously required knowing that `--memory-budget` existed.

### New Features
- IQ4_XS, IQ4_NL and IQ3_S GGUF weights (`src/common/gguf_header.rs`, `src/common/iq_quant.rs`, the `mpp_mv_iq*` and `mpp_gemm_iq*_staged` kernels). A header reader of the crate's own replaces candle's for every GGUF read, so a tensor type candle cannot name no longer stops the file; the loader builds such weights as Metal buffers and the quantized linear layer routes them to the engine's kernels, and a token embedding kept in one of these types is gathered row by row by a kernel of its own rather than materialised. All three kernels are checked against a CPU decoder translated from ggml, on random blocks and on blocks taken from a published file. Off Metal, and on a GPU that compiles the kernel library but cannot build its pipelines, these files are refused with the reason named.
- `oxydllm estimate` on a local GGUF prints the file's composition, type by type with the embedding and output types, under the label taken from its name: a UD-Q4_K_M that keeps 117 tensors in IQ4_XS now says so where it used to say only Q4_K_M.
- KV block storage is chosen per model (`--kv-quant auto`, the new default). Exact blocks are kept while the capacity a model asks for fits its share of memory; beyond that, quantizing losslessly buys roughly four times the capacity, which beats serving fewer sequences or truncating context. Packing runs on the CPU, so the automatic choice is made only on unified memory, where it costs about 1 percent of decode throughput (32.6 vs 32.9 tok/s on Phi-3-mini); across a discrete GPU's bus the cost is unmeasured and blocks stay exact until someone measures it. `balanced` and `aggressive` trade quality for space and stay opt-in.
- LRU eviction runs without being configured. The ceiling is `--memory-budget` when set, otherwise the share of physical memory models may collectively hold, so a new model evicts idle ones rather than failing: loading gpt-oss-20b next to a resident Phi-3-mini was refused outright before and now evicts it. Only an explicit budget also unloads a model that exceeds it after loading, since doing that against an implicit ceiling would discard the very model the request asked for.

### Reliability and Correctness
- An evicted idle model now leaves the GPU. The engine thread's slot guard held a sender of the model's request channel, and an idle engine loop waits on that channel without ever reading the shutdown flag, so keep-alive expiry, LRU eviction and the post-load unload removed the slot and handed the KV budget back while the weights and KV pool stayed resident, one model per eviction. The guard now identifies its slot by the shutdown flag and holds no sender, so removing the slot closes the channel and the loop exits; a test runs a real engine loop and checks that eviction ends it.
- The scheduler reserves a KV block as it promises it. Each decode at a block boundary was scheduled against the same unreserved free count, and prompt admission started from that count again, so with one block left two sequences (or one plus a prompt) were both scheduled, the second allocation failed inside the forward and every running request was aborted with it. One counter now carries the reservations through both loops, so at most one sequence is preempted.
- The prefix cache yields its blocks under pressure. Its only eviction was overflowing its own capacity, so on a small pool it could pin every block a finished prompt had filled; the next prompt with a different prefix was never admitted and the engine loop spun on a queue it could not advance. Before preempting a sequence or turning a prompt away, the scheduler now evicts the least recently used entries, refreshing the entries the prompt itself reuses first so they go last.
- A prompt that leaves no room in the context is refused with 400 `context_length_exceeded` rather than enqueued with no completion budget, and the capacity checked is the smaller of the model's context and what its KV pool holds, since a pinned context is served with whatever pool fits. The engine loop refuses on arrival, with an error event, any request whose prompt and completion could not fit the pool: scheduled, it was never admitted and blocked every request behind it until the timeout.
- A client that disconnects from a non-streaming request, or from a streaming request with tools, now stops its generation within a step. The completions were collected by detached tasks, so the response channels stayed open and the engine generated to `max_tokens` holding the slot and KV blocks; the collectors are now owned by the handler and aborted with it, and the tools path also returns when its event stream is closed.
- Streamed text no longer breaks characters split across tokens. The stable window froze decoded text one token at a time, so a multi-byte character whose bytes span two tokens (emoji and CJK on byte-level vocabularies) was frozen as U+FFFD and the text already sent was duplicated around it, in streaming and non-streaming replies alike. The frozen boundary now backs off to the nearest complete character, by at most the three tokens a character can span, and bytes that never form one are frozen as U+FFFD once that back-off is exhausted.
- Constrained decoding no longer dead-ends after a numeric property. The comma ending a number was not reported as an object comma, so with `additionalProperties: false` and a number as the last property the mask allowed only whitespace after it, the sequence spent its token budget and finished `length` with invalid JSON. The event is now derived from the state the comma leads to, and the guided fuzz fails on any whitespace-only mask.
- IQ4_XS, IQ4_NL and IQ3_S weights can no longer be overwritten by candle's buffer pool. The loader kept a bare Metal buffer and dropped the `Arc` the pool hands out, and the pool reuses any buffer whose count has fallen to one, so between the upload and the next drain any allocation of a compatible size could land on those weights. This was not latent: the Qwen3-0.6B IQ3_M and IQ4_NL files answered differently from one launch to the next at temperature 0, from a subtly degraded sentence to pure garbage, with the damage decided by the KV pool size the launch happened to be granted; five launches of the previous binary gave three different answers to one prompt, seventeen launches of this one gave one. The handle now holds the pool's `Arc`; a test takes every pool buffer of the weight's size and checks the weight's is never among them.
- GGUF user-defined tokens stay in the generated text. Every non-normal token type was marked special and dropped on decode, so `<tool_call>`, `</tool_call>`, `<think>` and `</think>`, which the Qwen converters type as user-defined, vanished from GGUF models' output and a tool call preceded by text, or two calls in one reply, could not be parsed. They are now added as non-special tokens, atomic in the input and kept on output, as the checkpoints' own `tokenizer.json` lists them; control tokens stay hidden. On the GGUF Qwen3.5 and Qwen3.8 checkpoints the XML-style tool call now parses where it came back as content before. A final `<tool_call>` block the model leaves unclosed, stopping right after its payload as Qwen2.5 does, is read to the end of the text, as the reference parsers do.
- A prompt whose KV blocks run across a segment of the block pool no longer aborts the batch. Consecutive blocks of a prefill are written to the pool as one run, and the pool is held in segments of 256 blocks; a run that crossed from the last block of one segment into the first of the next was written into the first segment alone and failed there with "shape mismatch on target dim", which aborted every request in flight. The free list hands out consecutive ascending ids once a sequence has retired, so the full sweep hit this on every model as soon as a few prompts had come and gone, under concurrency and on long prompts alike; the previous binary did the same. Writes now split at the segment boundary, pinned by a test that places a prompt across two segments and reads it back.
- Q2_K models decode again. candle launches its Q2_K matvec, `kernel_mul_mv_q2_K_f32`, with one threadgroup per four rows while the kernel takes eight rows per threadgroup and guards neither its loads nor its stores, so the second half of every launch read past the weight and wrote past the output: Qwen2.5-1.5B-Instruct Q2_K answered "NaN logits" to every prompt, and Metal shader validation named that kernel on every invalid access and nothing else. A single row through a Q2_K weight now goes to the crate's own `gguf_q2k_gemv_bf16`, which guards both; two rows and more stay on candle's tiled GEMM, which was clean. Pinned by a test against the dequantized weight, on row counts that are and are not multiples of eight, and run clean under shader validation.
- Tool definitions reach a model once, in the format its template was trained on. Every request with tools passed them to the chat template and also injected a system block with the definitions and a JSON calling convention of the server's own, so the Qwen, Llama 3, Mistral, Granite, gemma-4 and gpt-oss templates, which render `tools` themselves, carried two copies and two conflicting output formats: one tool on Qwen2.5-3B made a prompt of 377 tokens against llama.cpp's 194, and models answered in the server's format, `{"tool_calls": []}` where no call was needed or Llama's `parameters` key inside the server's wrapper. The server now renders the template with and without the tools and injects its convention only when the two prompts are the same; a template that renders them hears only the obligation to call under `tool_choice: required` or a named function. `tojson` renders with Python's spacing and in the request's key order, as transformers and llama.cpp do, so the same prompt counts 194 tokens here too. A tool definition renders with only the fields the request gave: an absent `description` or `strict` was rendered as `null`, four tokens the model never saw in training, enough to turn Qwen3-1.7B's answer to "2+2" from 4 into 6 where llama.cpp, with the same file, answered 4. The parser reads what the templates teach: Llama 3's `parameters` key and a bare function name, Granite's bare JSON list, Mistral's `name{...}` once `[TOOL_CALLS]` and `[ARGS]` are dropped, and the doubled braces Qwen2.5's GGUF template shows by example, which the models copy with two closing braces or three.
- JSON output is constrained on SentencePiece tokenizers too. The token byte table only read the GPT-2 byte alphabet, so on a vocabulary of `▁` pieces and `<0xNN>` byte tokens (TinyLlama, Llama 2, Gemma 1 to 3, Phi-3 and Mistral 7B v0.3) the constraint was silently skipped and `response_format` fell back to validating after the fact: TinyLlama answered `json_object` with a fenced block and an explanation, and `json_schema` with `content_filter`. The table now reads those pieces as their own UTF-8, `▁` as a space and `<0xNN>` as the byte, and the same guarantee holds: a completion that stops on its own is parsable and matches the schema.
- Constrained JSON bounds the whitespace between tokens, two line breaks and twenty spaces as in the reference grammar. Unbounded, a model that rated a newline above the opening brace spent its whole budget on newlines: TinyLlama under a schema produced 400 newlines and nothing else, finishing `length` with empty content. Past the bound only the document may continue.
- A thinking block the model opens on its own goes to `reasoning_content` whether or not thinking was requested, and a block the prompt itself opened is read as reasoning from the first token. The engine used to assume the reply started inside a block whenever thinking was on, so gemma-4, which opens its `<|channel>thought` itself, had a direct answer swallowed as the channel header until a line break arrived (the streamed "What is 7*8?" came back with no text at all), and with thinking off its thought after a tool result leaked into the content, markers included. The route now tells the engine whether the rendered prompt ends inside an open block, as gemma-4's does after a tool result; the channel header is recognised from the marker text, so the GGUF files, which keep it as plain text, are read the same way as the safetensors ones.
- gemma-4's tool calls parse. The call is `<|tool_call>call:NAME{key:value,...}<tool_call|>` with string values between `<|"|>` quote tokens; the GGUF files keep the three markers in the text and the safetensors tokenizer drops them as special, leaving `call:NAME{city:Rome}`, so the parser reads both, taking a value that is no JSON literal as a string and splitting arguments at a comma only where a declared parameter name follows.
- With `--memory-budget`, the KV pool is sized to what the budget leaves after the weights. It was sized against the global KV budget alone, so OLMoE's 13.8 GB of weights under a 16 GB budget were granted a 3 GB pool, loaded in full, and unloaded by the post-load check as over budget, on every request.
- gpt-oss function calls reach the client. A harmony call is a commentary message addressed to the function, `<|channel|>commentary to=functions.NAME<|message|>{...}<|call|>`, and the engine routed every non-final channel to reasoning, so the call sat in `reasoning_content` and the reply had neither content nor tool calls; and `<|call|>`, which ends the turn, was not a stop, so the model went on to invent the tool's answer. The engine now writes such a message into the content as the `<tool_call>` block the route already parses, with the function's name and the body as its arguments, and the turn stops at the call. The analysis channel, which a harmony model produces whether or not reasoning was requested, is dropped from the reply when it was not.
- GGUF logits stay in F32. The projection to the vocabulary accumulates in F32 and rounded to the model's BF16 before sampling, so many tokens landed on exactly equal logits and a greedy pick between equals turned on the rounding differences between a cold prefill and a prefix-cache hit: Qwen3-0.6B IQ3_M answered the same prompt two ways, the second run flipping at the eighth token on a top-2 margin of exactly zero. The logits now reach the sampler as the kernel computed them; the flip is gone and throughput is unchanged (198 against 194 tok/s on that file, 50.5 against 49.3 on Qwen2.5-3B Q4_K_M).
- A model that finds the KV budget held by idle residents is loaded after one of them is evicted. The pre-load eviction only looked at the memory budget, so two idle models holding the whole KV budget made the next load fail with "KV cache budget exhausted" while gigabytes of memory budget were free; the loader now reports that case as a typed error and the manager evicts the least recently used model and loads again.
- The contiguous KV buffers a layer keeps after a sequence retires are bounded. Each layer's pool held its four largest buffers for the life of the model with no limit in bytes, so Phi-3-mini serving 4096-token sequences came to hold about 8 GB at rest, more than its KV pool, and nothing counted it. The pools of a model now share one budget of an eighth of what was reserved for the KV pool; past it a pool drops its largest buffers first, and a buffer that would not fit even an emptied pool is not kept. Phi-3-mini Q4 after six sequences of 2.1k tokens sits at 6.1 GB of physical footprint instead of 7.5, with the same answers.
- A GPTQ 4-bit checkpoint with a tied lm_head gets the 4-bit tied projection the AWQ and compressed-tensors 4-bit checkpoints already got. The gate named only those two schemes, so a tied GPTQ-Int4 model read its BF16 lm_head on every token: Qwen2.5-1.5B-Instruct-GPTQ-Int4 goes from 76.7 to 99.1 tok/s with the same greedy output; `oxydllm estimate` counts the quantized projection for the 4-bit packed schemes only, where it used to count it for the 8-bit ones too.
- A thinking block the prompt itself opens is read as reasoning whatever the request asked. DeepSeek-R1 distills end their generation prompt with `<think>` whether or not thinking was requested, and the engine only honoured that opening when it was, so with thinking off the model's reasoning streamed as content and the JSON constraint was applied to it; now the block is reasoning, dropped from the reply when reasoning was not asked for as the harmony analysis already is, and the constraint waits as it does for any thinking model. A template that opens the block itself, or a vocabulary that holds the `<think>` token to open one with, counts as thinking support, so `enable_thinking` on such a model returns what it reasoned; the R1 distill GGUF has the token and a template that says nothing of it.
- Mistral's templates refuse a tool-call id that is not nine alphanumeric characters, which the ids this server made and the ids clients send after an OpenAI-style round trip never were, so sending a tool result back to Mistral 7B v0.3 or Nemo failed with a 500. Synthesized ids now have that shape, and for a template with that check the ids in the conversation are rendered as a stable nine-character hash, the call and its result still matching.
- Gemma 3 serves from GGUF, and its larger checkpoints serve correctly from safetensors. The GGUF converter stores every Gemma norm weight with the family's offset already added, `1 + w` where the safetensors hold `w`, and the GGUF path added the one again, so every norm scaled wrong and gemma-3 answered garbage from its GGUF files; a Gemma GGUF now takes its norms as stored. The same files state the 1024-token window and the full layers' 1M base and neither which layers use the window nor the local layers' base, which llama.cpp keeps in code; every layer attended through the window on the full base, unscaled. The architecture now supplies what the file leaves out, every sixth layer full and 10,000 for the rest, and the file's linear scaling is read. In both paths a checkpoint's RoPE scaling now follows the base it was stated for: the 4B, 12B and 27B scale their full layers' 1M base by eight, and the local layers were scaled with them, rotating a 1024-token window far too slowly to tell its positions apart.
- A tool round trip renders on a template that knows only user and assistant turns. The Mistral 7B v0.3 GGUF ships the plain `[INST]` template, which refused the `tool` role with "Conversation roles must alternate" and failed the request with a 500; when a template rejects the turns, the assistant's calls become its text, a tool result becomes a user turn naming the call, and consecutive turns of one role merge.
- The KV pool takes at most half of the memory left beside the weights, after a headroom for the forward pass of twelve percent of the device's working set, a gigabyte at least. A running sequence holds its KV twice, in the pool's blocks and in the contiguous copy the kernels read, and the pool was sized to the whole remainder, so Qwen3.8-27B Q4_K_M at 15.3 GB and Mistral-Small-24B Q4_K_M at 13.3 GB loaded, answered short prompts, and died in Metal's "Insufficient Memory" on a 2.3k-token prefill with every request in flight aborted. A model whose share cannot hold the 256-block floor is now refused at load with the sizes named, and one that loads serves its prompts: Mistral-Small-24B passes the whole battery with a 1.7 GB pool where it had 4.4 and died, and the 27B, which still died with a gigabyte of headroom, is refused.
- `oxydllm pull` refuses from the header, before the download, a GGUF file of an architecture this build does not serve or a mixture of experts, which the GGUF runtime does not serve; Qwen3-30B-A3B was downloaded whole, 13.8 GB, to be refused at load.
- Stop sequences are matched on the decoded text. They were matched on token ids and only when the whole stop string was one token, so `four` written after a space, after a line break or inside another word, each a different token, was missed and the reply ran on to `max_tokens`; the content stream is now scanned as it decodes, a tail that could begin a stop string is held back until it is known either way, the reply ends before the match with `finish_reason` `stop`, and the sequence is aborted in the same step so no token is generated past it.
- Non-streaming replies carry the same text as the streamed deltas. The non-streaming path trimmed `content` and `reasoning_content`, so a reply cut by `max_tokens` on a space lost that space against its streamed twin; the streaming path with tools trimmed its final content chunk the same way. Nothing is trimmed any more.
- SentencePiece GGUF files load and tokenize as llama.cpp does. A file with scores and no merge list, which is how the official Phi-3 GGUF is written, failed to load on a missing `tokenizer.ggml.merges` before the scores branch could run; that branch then picked pieces by maximum score sum, as a unigram model does, where SentencePiece merges pairs in score order, so `Hello` became six pieces; and no dummy prefix was put in front of the text, so the first word of every prompt was tokenized as if it stood mid-word. The merges are now rebuilt from the scores the way the reference conversion rebuilds them, the prefix follows `tokenizer.ggml.add_space_prefix` (on for the `llama` kind when the file does not say), and an ignored test checks the ids against `llama-server /tokenize` on the Phi-3 and TinyLlama files. Phi-3's end of turn, `<|end|>`, which the file types as user-defined and names in no key, now ends generation as it does in llama.cpp; it was in neither stop list, so a reply ran on into the next turn. In a harmony vocabulary (gpt-oss) `<|end|>` closes one message of the turn and `<|return|>` the turn, so there it stays out of the stop list; with it in, gpt-oss stopped after its analysis message and every reply came back with empty content.
- `oxydllm pull` keeps the JSON files a repository holds in subfolders, such as the `1_Pooling/config.json` that tells a sentence-transformers checkpoint apart from a chat model; Qwen3-Embedding-0.6B pulled without it and was refused by `/v1/embeddings`.
- A precision a publisher appends after the quantization is part of the variant label. bartowski ships `gemma-2-9b-it-Q4_K_M.gguf` beside `gemma-2-9b-it-Q4_K_M-fp16.gguf`, whose embedding and output stay in half precision, and both read as `Q4_K_M`, so `pull --variant Q4_K_M` fetched the larger one and listed it under a name the request never asked for; the second is now `Q4_K_M-FP16`.
- `oxydllm pull --variant` recognises a label separated by a dot, as TheBloke's files are named (`tinyllama-1.1b-chat-v1.0.Q4_0.gguf`); it listed those files as available and then refused the label.
- `oxydllm run` warms the model up before the prompt, as the server does, so the first message no longer pays the Metal pipeline builds; and it decodes the reply through the same incremental decoder as the server (`src/common/incremental_decode.rs`), instead of re-decoding the whole reply on every token, which grew quadratically with the length of the answer. The two paths now show the same text for the same tokens.
- A prefill chunk of one token is written to the KV block pool. Whether an append reached the pool was decided from its shape, so the one-token tail the chunk planner can leave a prompt was taken for a decode step and skipped, while the block it completed was registered in the prefix cache with one position never written; the next prompt sharing that prefix read stale keys there without any error. The engine now tells each cache its phase before the forward.
- `oxydllm list` lets the weights decide what a folder is, as the loader already did. A GGUF folder whose publisher also ships a config.json was listed by that file as one safetensors model with no size, hiding the variants the loader would run; it now lists one entry per variant with its own size and architecture. Safetensors weights beside a config.json still list as one model.
- `oxydllm pull` resumes. A download used to start every file from zero after a sleep, a dropped network or a shutdown, and for a GGUF variant it deleted the files already on disk before starting again; a 16 GB file that stopped at 15 was 15 GB wasted. Each file is now requested from the bytes already on disk with a range request, a connection that goes quiet for a minute or drops mid-body is reopened up to five times from where it stopped, a server that ignores the range starts the file over, a file longer than upstream's is refetched rather than trusted, and a file already of upstream's length is not requested at all. `--force` still starts from zero. Verified against a local server for each case and against Hugging Face on a truncated file.

### Build and Tooling
- quinn-proto 0.11.19 and rustls 0.23.46 for RUSTSEC-2026-0338 to 0342 and 0346 to 0349, which the audit in the pre-commit hook and in CI flags; both serve the downloads and the hub listing only, checked with a pull of a file already on disk, which asks upstream for its length over HTTPS. The three zip advisories, RUSTSEC-2026-0367 to 0369, are allowed in `.cargo/audit.toml`: zip reaches the build only through candle-core 0.11.0, which pins zip 8 and uses it for npz archives the server never reads or writes.
- CI and the pre-commit hook lint every target (`cargo clippy --all-targets`), as CONTRIBUTING asks; the one lint that blocked it, an irrefutable `let ... else` in a GGUF test on the CPU build, is gone.

### Removed
- `--qjl-quantization` is gone from the command line. It was read only when `--kv-quant` was also given, so on its own it did nothing and nothing said so. The capability remains internally, where whether it belongs in the automatic lossless mode is a question to measure rather than delete.

### Tests
- 351 unit tests green. Full regression sweep over all 32 verified checkpoints re-run after the automatic sizing landed: 30/30 coherence held, 2/2 embedding models bitwise-deterministic, no model regressed beyond the run-to-run noise band.
- 495 unit tests green, the batch-invariance work adding the kernel instantiation, row-invariance, kernel inventory and forward-phase tests; 464 after the correctness fixes above, each pinned by a test shown to fail on the previous code: eviction ending a real engine loop, block reservation and prefix-cache pressure in the scheduler, the context-length refusal at the route and in the loop, collectors closing their channels when dropped, split characters streamed through a byte-level tokenizer, the comma after a numeric property, the pool never handing out an owned weight's buffer, user-defined GGUF tokens surviving decode, and a one-token prefill tail reaching the pool. A/B sweep of the nine local GGUF checkpoints against the previous binary at temperature 0, streaming and not: every difference is one the fixes account for (U+FFFD and duplicated text around split emoji and CJK on seven models, tool calls that now parse on the Qwen3.5 and Qwen3.8 files) or run-to-run noise the previous binary shows against itself (Qwen3-0.6B IQ3_M and IQ4_NL); keep-alive eviction measured on a real server releases the model's memory where the previous binary kept it resident.
- Full sweep of 2026-10-17 over 52 checkpoints that fit 24 GB, downloaded one at a time (scripts/sweep_full.py, local): every model goes through the 28-test battery (sanity, greedy determinism, batched against single, needles at 2.3k tokens, 1.45k-token adversarial recall, 400-token generation, multi-turn state, six-way concurrency with a long prefill, stop sequences, n=2, logprobs, penalties, sampling, streaming against non-streaming, json_object, json_schema with $defs, three tool tests, three thinking tests, error paths, throughput, multibyte text, deep multi-turn, over-long prompt refusal), and the tool and thinking tests were re-run on every capable model with the final binary. Forced tool calls parse on all 39 tool-capable checkpoints, including gpt-oss, gemma-4, Mistral and Llama 3; the tool round trip fails only on Llama 3.2 1B/3B and 3.1 8B, which answer the same words in llama.cpp; thinking on and off hold on every thinking model. Qwen3.6-35B-A3B-FP8 passes the whole battery with streamed experts, Qwen3.8-27B Q2_K passes it at 7.6 tok/s, and the 27B dynamic Q4_K_M loads (15.3 GB weights, 2 GB pool) and answers short prompts but runs out of device memory on a 2.3k-token prefill. Mistral-7B-Instruct-v0.3 in BF16 does not load on 24 GB. The failures that remain are the models' own (0.6B to 1B models calling a weather tool for arithmetic or answering 2 to 2+2 with a tool in context, Q2_K quality, repetition collapse in 400-token generations, exact BF16 logit ties flipping a greedy answer between a cold prefill and a prefix-cache hit) or the battery's own budgets on models that reason before answering.
- Full regression sweep of 21 and 22 October on this build over all 67 entries of the model list: the 64 that fit a 24 GB machine serve, Qwen3.6-35B through expert streaming included once the memory reading counted its freshly downloaded cache; 179 failing tests against the 196 of the previous sweep, none a runtime defect, the remainder being the capability of the smallest and lowest-bit checkpoints on adversarial prompts and the budgets of the models that reason before they answer.

## 0.0.0-alpha.15

- Three memory-sizing defects that silently corrupted output are fixed. Any checkpoint whose weights and KV cache together crowded the GPU could produce a stream of unrelated tokens with nothing logged: on this machine Phi-3-mini-4k-instruct-Q4 emitted a ramp of consecutive byte tokens at 3.5 tok/s and now answers correctly at 29.8, Phi-3.5-mini-instruct went from timing out at 2.6 tok/s to 14.3, and Qwen3-4B-Instruct-2507-FP8 stopped emitting a degenerate token stream. Nothing needs to be configured; the sizing changed underneath.
- Text embeddings arrive at `POST /v1/embeddings`, covering both encoder-only models (BERT and RoBERTa families) and causal last-token-pooling embedders (Qwen3-Embedding), verified against sentence-transformers rather than by eye.
- Structured output is now guaranteed rather than validated after the fact: with `response_format` set, the sampler masks any token that would break the JSON, so a completion that stops on its own is always parsable and always matches the schema.

### New Features
- `POST /v1/embeddings` (`src/models/encoder.rs`, `src/server/routes/embeddings.rs`): a self-contained encoder runtime with bidirectional attention, LayerNorm with bias computed in F32, the exact erf GELU rather than the tanh approximation, RoBERTa's pad-offset position ids, CLS or mean pooling read from `1_Pooling/config.json`, and L2 normalisation. Causal embedders share the decoder's RMSNorm, RoPE and per-head qk-norm, append the EOS the pooling expects, and auto-detect the prefix-less tensor naming that sentence-transformers exports. Encoders stay resident in the manager cache.
- Grammar-constrained decoding (`src/constrain.rs`): a byte-level JSON automaton drives a per-token mask, so `json_object` and `json_schema` requests cannot emit invalid JSON. Schema guidance covers object keys, types, enums, integers, and `required`, resolves `$ref` through `$defs`, and falls back to syntax-only masking (which stays sound) for constructs it cannot compile. EOS is only allowed at an accepting state. Constrained sequences opt out of speculative decoding, and the constraint is skipped, leaving post-hoc validation, when thinking or harmony channels are active.

### Reliability and Correctness
- KV pools are sized from physical memory and capped per model (`src/common/paged.rs`). The budget used to be 55 percent of a free-memory snapshot taken before any model was known, with concurrency then derived from the result: supply-driven and circular, so the same model got 4.6 GB on one run and 10 GB on the next depending on what else the machine was doing. Weights and pool are now bounded together, with a floor that keeps models too large for the rule servable.
- The device is drained once the model has loaded (`src/models/loader.rs`). A Metal command buffer that fails while uploading weights reports the failure only at a synchronization point; without the drain the load reported success and the first forward read buffers the writes had never reached. It now surfaces as a load error instead of a corrupt model. Reproduced deterministically: the final norm checksummed 5,592,404,480 on the first forward against 9,073,553 on every later one.
- The streamed-expert cache no longer commits the whole memory envelope (`src/models/loader.rs`). It took `available - non_expert - 2 GB` from a kernel pressure metric, which on a 24 GB machine meant a 14 GB cache and 19 GB committed, surfacing as Metal out-of-memory or as recycled buffers reappearing as out-of-range router indices. Models that fit resident are still never demoted to streaming.
- Router indices read back from the device are validated before they index the per-expert tables: out of range, or repeated within one top-k row, now fails the request instead of panicking the engine loop or silently routing to the wrong experts. Measured at 0.6 us per token across 40 layers.
- A panicking engine loop no longer leaves a model permanently unusable: a drop guard on the engine thread removes the stale slot and releases its KV budget, so the next request reloads the model instead of receiving 503 forever.

### Build and Tooling
- Rust 1.94 is declared as the minimum supported version, so older toolchains fail immediately with a clear message instead of a misleading error from a transitive dependency. The full test suite was executed green on every stable release from 1.94.1 through 1.97.1.
- CI gained a blocking MSRV job and a non-blocking latest-stable job, plus a weekly workflow that runs the suite across every supported toolchain.
- The regression sweep runs every verified checkpoint by default, with no opt-in flags, and persists results after each model so an interrupted run keeps its measurements.

### Tests
- 344 unit tests green, including contract tests for the KV ceiling, the router-index validation, and the engine-loop self-heal.
- Full regression sweep over all 32 verified checkpoints: 30/30 coherence (up from 27/30) and 2/2 embedding models with bitwise-deterministic vectors. No model regressed. Four small models measured 7 to 8 percent slower than the previous sweep, but three of them receive an identical KV pool before and after the change, so the difference is run-to-run variance across two weeks rather than an effect of it; measured again within a single session the same model varies by about 1 percent.

## 0.0.0-alpha.14

- SSD expert streaming: Mixture-of-Experts checkpoints larger than memory now run by keeping only the router-selected experts resident. The decision is automatic: at load the checkpoint's expert and non-expert tensor sizes are compared against the memory envelope (the operator's `--memory-budget`, or the kernel's own availability metric), and streaming engages only when the model does not fit; models that fit keep loading fully resident, which is always fastest. Dense checkpoints are rejected for streaming with an explicit message: dense decode is capped at SSD bandwidth divided by model size, well below one token per second for any model that would need it.
- Qwen3.6-35B-A3B runs on a 24 GB machine with no configuration: `Qwen3_5MoeForConditionalGeneration` support (the MoE sibling of the Qwen3.5 hybrid) plus automatic streaming of its FP8 experts, verified deterministic and correct end to end.
- A native FP8 expert pipeline drove the streamed 35B from 0.38 to 4.01 tok/s across six A/B-measured steps, ending with experts cached in their file encoding and matrix products that read the F8 bytes directly.

### New Features
- Expert streaming (`src/common/expert_stream.rs`): the safetensors headers are parsed once and misses are fetched with parallel uncached positioned reads (`pread`, one rayon task per tensor, `F_NOCACHE` on macOS so the page cache never holds a second copy of the expert pool). Misses build in disk order and in parallel; an LRU cache with a byte budget serves hits; evicted experts park in a graveyard whose reference counts keep their buffers unreusable and are released together behind a single drain every 512 MB (candle's Metal buffer pool reuses any free buffer without checking command completion, verified in source). The pool logs its hit rate on retirement.
- Automatic streaming decision (`src/models/loader.rs`): tensor sizes are summed from the headers scaled to the runtime dtype (an FP8 file counts double into BF16); the cache budget is whatever remains after the resident weights and a fixed headroom. `--stream-experts` and `--expert-cache-mb` remain as overrides only. A streamed model reports resident bytes plus cache budget as its footprint, so the manager's memory accounting holds.
- `Qwen3_5MoeForConditionalGeneration` (Qwen3.6 MoE hybrid): Gated DeltaNet + gated attention layers as in Qwen3.5, MoE FFN on every layer (256 experts, top-8 softmax routing with renormalisation always on, matching the reference modeling code), and a Qwen2-MoE-style shared expert (`out = routed + sigmoid(shared_expert_gate(x)) * shared_expert(x)`) auto-detected from tensor presence and always resident. Multimodal-nested tensor names (`model.language_model.*`) are canonicalised in the streamer index.
- FP8 experts stream and cache in their file encoding (`MoeExpert::Fp8Resident`): raw F8 bytes plus the F32 block-scale grid, half the bytes of the dequantized form, so double the experts per cache budget. Decode-sized batches (m <= 8) run native F8 GEMV kernels that read the bytes and block scales directly with the fixed-order deterministic reduction of the AWQ/GPTQ family; larger batches dequantize on the device through `f8_block_dequant_bf16`, a kernel proven bitwise identical to the resident loader's CPU cast chain over every byte encoding.

### Performance and Efficiency
- Streamed gpt-oss-20b with a deliberately strangled 4 GB cache went from 2.34 to 6.51 tok/s (coalesced fetches with kernel-page prefetch, then parallel uncached reads); with a hot cache the streamed model matches resident speed (13.2 vs 12.3 tok/s), placing all streaming overhead in the miss path.
- Streamed Qwen3.6-35B-A3B-FP8 decode across the chain: 0.38 (first run) to 1.13 (parallel expert builds) to 1.34 (device-side block dequantization) to 2.00 (deferred eviction reclamation) to +37 percent (F8-resident cache, same-day A/B at a pinned 3400 MB cache: 1.53 to 2.09) to +12 percent more (native F8 GEMV, 3.57 to 4.01 on the same pinned probe).
- Two candidate optimizations were measured and rejected, recorded in the roadmap so they are not relitigated: frequency-weighted eviction (LRU beats LFU-with-aging 7.23 to 4.36 tok/s; decode locality is temporal) and recency-based speculative prefetch (misses are by definition the experts recency cannot predict).

### Reliability and Correctness
- Byte-identity contract: a streamed expert is bitwise identical to the same expert loaded resident; the fetch path replicates the resident loader's exact cast chain including the FP8 F32 round-trip and block-scale fold. Verified end to end on gpt-oss-20b (streamed output byte-identical to the resident reference, including the full reasoning chain, with evictions active) and preserved through every optimization step.
- The native F8 GEMV changes generation on borderline tokens relative to alpha.13 for FP8-streamed models only (its summation order differs from the matmul it replaces); verified correct and deterministic (identical double-runs, exact repetition, arithmetic, coherent long generations). No other model class is affected.
- `estimate` no longer labels fine-grained FP8 checkpoints as "AWQ 4-bit": both the local and remote paths branch on `quant_method`, and FP8 gets its own label with the 2x BF16 dequantization sizing.
- Retired after measurement: the historical "Phi-3 GGUF Q4 decodes at ~0.5 tok/s" note (now 20.9 tok/s, correct output, on the official microsoft Q4 GGUF).

### Tests
- 324 unit tests green. New coverage: streamed-vs-direct byte equality, positioned row reads against `narrow`, LRU budget/eviction/refetch, coalesced-batch ordering and dedup, the shared-expert contract (output equals routed plus sigmoid-gated shared contribution computed independently), the Qwen3.6 parser contract on the real config shape, bitwise equality of the block-dequant kernel against the CPU chain over all encodings, `Fp8Resident` versus `Standard` bitwise equality, and F8 GEMV parity plus 48-run bitwise determinism across the real expert shapes and an odd-sized case.
- E2E batteries on the streamed 35B: temperature-0 determinism across double runs, arithmetic, exact repetition, coherent long generations, all through the automatic streaming path.

## 0.0.0-alpha.13

- IBM Granite 3.x dense support (`GraniteForCausalLM`), safetensors and GGUF, verified E2E on granite-3.3-2b-instruct across chat, streaming, concurrency, multi-turn prefix reuse, tool calling, and structured output.
- A correctness fix that affected every Llama-family GGUF file (arch `llama` and `granite`): the converter's per-head q/k row interleave was never undone for our NeoX-style RoPE, so these models produced fluent but positionally corrupted output. Llama 3.x GGUFs were broken this way since GGUF support landed.
- candle 0.11.0 and tokenizers 0.23.1 upgrade. Four Metal-backend issues in candle 0.11 were identified with dedicated repros and worked around; model loading is now two-phase (parallel CPU decode, sequential drained device transfers), which also cut FP8 warmup from 326 s to 0.5 s.
- Quantized GEMV kernels are now bitwise deterministic: the AWQ/GPTQ split-K epilogue accumulated partial sums with float `atomic_fetch_add`, whose scheduling-dependent order flipped borderline tokens at temperature 0 roughly one run in five on GPTQ-Int8 checkpoints.
- OpenTelemetry integration: OTLP trace export (request-lifecycle span with a decode child span whose offset visualises TTFT) and expanded Prometheus metrics with per-model labels and memory gauges.

### New Features
- Granite architecture (`src/models/parsers/hf_parser.rs`, `src/models/arch_defaults.rs`, `src/common/block.rs`, `src/common/config.rs`): the four Granite scalar multipliers map onto the blueprint: `attention_multiplier` is the softmax scale itself (not an inverted divisor), `embedding_multiplier` scales embeddings, the new `residual_multiplier` scales every sub-layer output before its residual add, and the new `logits_scaling` divides the final logits. GGUF metadata keys (`granite.attention.scale`, `granite.embedding_scale`, `granite.residual_scale`, `granite.logit_scale`) map to the same fields, treating absent and non-positive values as unpublished. `GraniteMoeForCausalLM` and `GraniteMoeHybridForCausalLM` are rejected with explicit reasons (fused 3D expert tensors / Mamba2 layers).
- OpenTelemetry (`src/telemetry.rs`, `src/main.rs`, `src/server/routes/engine_loop.rs`): `--otel-endpoint` (server only) installs an OTLP layer at subscriber init; each request carries a lifecycle span with model, token counts, and finish reason, plus a `decode` child span from first token to completion. Prometheus metrics gained per-model labels, TTFT histograms, and memory gauges driven by the engine loop.

### Reliability and Correctness
- Llama-family GGUF q/k de-interleave (`src/common/gguf_weights.rs::depermute_qk_rows`, `ArchDefaults.gguf_qk_permuted`): `convert_hf_to_gguf.py` reorders each head's q/k projection rows from the HF `[first_half | second_half]` layout to the interleaved layout llama.cpp's paired-rotation RoPE expects; our RoPE is NeoX/HF split-half. The de-interleave is a pure row-wise byte shuffle, valid for every GGML dtype because quantization blocks run along the input dimension. Verified: bartowski/Llama-3.2-1B-Instruct-Q4_K_M now answers byte-identically to its meta-llama safetensors twin; before the fix it misread digits and garbled dates while remaining fluent.
- GGUF pre-tokenizer repair (`src/tokenizer.rs`): candle maps unknown `tokenizer.ggml.pre` kinds onto `ByteLevel::default()`, whose `add_prefix_space = true` injects a spurious space at the start of every segment after a special token (`<|start_of_role|>user` encoded the role as ` user`). `refact`, `starcoder`, and `gpt-2` now get ByteLevel without the prefix space; `llama-bpe` (what llama.cpp actually writes for Llama 3, which candle does not match) gets the Llama 3 split regex with digit runs capped at three. Encoding verified identical to the reference `tokenizer.json` and to `llama-tokenize`.
- Multi-variant GGUF directories (`src/models/loader.rs::find_gguf_files`): previously only the first `.gguf` in a directory was returned, so a Q4_K_M + F16 pair silently resolved every request to the first file (or fell through to a sibling safetensors model). All variants are now listed and resolved by stem; ambiguous requests fail with the available variants named.
- Deterministic split-K GEMV (`src/common/quant_kernels.metal`, `src/common/metal_ops.rs`): every k-split of an output column now lands in one threadgroup and reduces in threadgroup memory in a fixed order with a single writer per output. Geometry is selected per shape class (AWQ M=1 adapts to `packed_out`; batch kernels reduce one round per activation row). The retired `*_atomic` kernels remain solely for the paired micro-benchmark (`quant_gemv_bench`), which interleaves det/atomic samples so GPU timing drift cancels per pair. Measured cost: GPTQ at parity (74.6 to 74.8 tok/s), AWQ minus 3.7% (36.8 to 35.5). A 48-run bitwise determinism test fails on the atomic epilogue and passes on the deterministic one; E2E reruns are hash-identical (10/10 GPTQ, 8/8 AWQ).
- Tool calls (`src/server/routes/chat.rs::parse_tool_call_tag_blocks`): `<tool_call>` blocks carrying JSON payloads now parse into proper `tool_calls`, covering both the canonical single `{"name", "arguments"}` object the Qwen2.5/Qwen3 templates instruct and the `{"tool_calls": [...]}` shape models emit when echoing the injected system-prompt instruction. Parallel blocks, unknown-function filtering, and reasoning text before the block are handled; verified E2E on Qwen2.5-1.5B emission and streaming.
- KV budget diagnostics (`src/models/manager.rs`): without `--memory-budget` the budget derives from the memory free at startup, which under system pressure can start near zero and fail every load with an unexplained "KV cache budget exhausted"; the failure now names the derived budget and the remedy.

### Dependencies
- candle-core 0.10.2 to 0.11.0, tokenizers 0.22.2 to 0.23.1. The four candle 0.11 Metal issues and their mitigations (`src/common/weights.rs`): (1) `MTLResidencySet` is mutated without a lock, so concurrent tensor creation from rayon loader threads leaves buffers non-resident and the GPU reads zeros: all device-touching loader calls now serialize through `metal_alloc_lock`. (2) F8E4M3 ships with no Metal cast kernels ("not implemented" on contiguous, garbage on strided): FP8 checkpoints dequantize entirely on CPU at load, and a dedicated `cast_f8e4m3_f32` kernel (bitwise-verified against the CPU cast over all 256 encodings) covers runtime widening. (3) Host-to-device copies queue as GPU commands and staging buffers are reclaimed only at sync points, so loading a multi-GB checkpoint without syncing exceeds the Metal working-set limit and failed command buffers silently zero the weights: `ModelWeights::load` is now two-phase, with parallel CPU-only reads/casts/scale-folds followed by sequential device transfers drained every 16 tensors. (4) Synchronizing from one thread while another encodes corrupts state: the loader never does. The `CANDLE_METAL_COMMAND_POOL_SIZE=1` workaround from alpha.12 is removed; candle 0.11's per-encoder hazard tracking replaces it (FP8 output re-verified byte-identical). The GGUF tokenizer builder is vendored into `src/tokenizer.rs` (candle 0.11 pins tokenizers 0.22, this project ships 0.23), folding the pre-tokenizer repairs into its table.
- Security and unsoundness bumps: crossbeam-epoch 0.9.20 (RUSTSEC-2026-0204, also failing CI's cargo audit), quinn-proto (RUSTSEC-2026-0185), and anyhow/memmap2/rand advisories.

### Documentation
- Rustdoc pass across modules; comment cleanup pass (stale historical notes removed, the repeated Metal staging-buffer rationale consolidated into the two-phase note in `ModelWeights::load`).

### Tests
- 312 unit tests green (294 in alpha.12.2). New coverage: Granite arch regression (including `logits_scaling` division semantics), de-interleave inversion against the converter's permute, GGUF pre-tokenizer no-prefix-space matrix, K-quant GGUF `mul_mm` prefill parity and odd-N M=1 GEMV parity (previously untested kernels), F8E4M3 spec-decode and Metal/CPU cast equivalence, 48-run GEMV bitwise determinism, and JSON-in-tags tool-call parsing.
- A/B regression campaigns against baseline binaries at each step: 33 local models, two prompts each, after the Granite work (57/66 byte-identical, 8 expected differences: Granite newly supported, Llama GGUF previously corrupted); light sweep after the candle upgrade (46/48 byte-identical, 2 = a stable borderline-token flip on Llama-3.2-1B GGUF, output correct); heavy sweep one model at a time under memory barriers (OLMoE, Phi-3.5, Ministral, Qwen2.5-3B, Qwen3.5-4B, gpt-oss-20b: all byte-identical except one benign paraphrase flip on OLMoE, verified with an extended battery). FP8 probes byte-identical with 10/10 run stability.

## 0.0.0-alpha.12.2

- Qwen3.5 hybrid linear-attention support (`Qwen3_5ForConditionalGeneration`, text-only) across three checkpoint formats: BF16 safetensors, compressed-tensors pack-quantized INT4 (full and mixed BF16/INT4), and GGUF (llama.cpp `qwen35` arch). All four tested 4B variants pass a 13-test adversarial battery covering long-context recall, identical-token adversarial prompts, byte-identical batched-vs-single decode, mixed prefill/decode concurrency, structured output, and streaming parity.
- Prefill now runs on Metal 4 TensorOps (`mpp::tensor_ops`), which engages the M5 neural accelerator: dense GEMMs, packed-quant GEMMs, and FlashAttention. On macOS releases or hardware without Metal 4 the runtime compile fails cleanly and everything stays on the existing kernels, so the minimum OS requirement is unchanged.
- Concurrent decode on packed-quant checkpoints (AWQ, GPTQ, compressed-tensors) no longer degrades below single-stream throughput: batched GEMV kernels share one weight read across the batch rows, closing the same pathology fixed for GGUF in alpha.12.1.

### New Features
- Gated DeltaNet runtime (`src/common/gdn.rs`, `src/common/block.rs`, `src/common/paged.rs`): linear-attention layers run a chunked parallel scan for prefill and an O(1) recurrent step for decode. Per-sequence recurrent state (causal-conv window plus a 32x128x128 F32 memory) lives in the same per-(sequence, layer) slot as paged KV, inheriting the retire/preempt/abort lifecycle. The per-chunk unit-lower-triangular system is inverted blockwise (doubling product on 16x16 diagonal blocks, then pairwise block combination): the reference implementation's sequential row loop needs one kernel launch per row and is unusable on Metal, while plain doubling at chunk 64 overflowed F32 on real prompts with repeated tokens because the explicit matrix powers grow even when the true inverse is small. The math is fixture-tested against the verbatim transformers reference, plus an adversarial fully-correlated-keys regression test.
- Gated attention and partial RoPE (`src/common/attention.rs`): `q_proj` emits per-head query and gate halves, with the sigmoid gate applied before `o_proj`; only the first `rotary_dim` head dimensions rotate (64 of 256 on Qwen3.5). Available on dense, packed-quant, and GGUF attention paths. All Qwen3.5 RMSNorms are Gemma-style zero-centered.
- Hybrid-aware engine (`src/engine.rs`, `src/models/traits.rs`): models with recurrent state automatically disable prefix caching (a recurrent state cannot skip tokens) and refuse speculative decoding (rollback cannot rewind the state). KV budget and block allocators cover only the full-attention layers; linear layers alias the first full layer's allocator so scheduler accounting stays correct.
- compressed-tensors INT4 loader (`src/common/awq.rs::compressed_to_awq`, `src/common/weights.rs`): detects `quant_method = "compressed-tensors"` with `format = "pack-quantized"` (int4 symmetric, group strategy) and converts `weight_packed`/`weight_scale` into AWQ `qweight`/`qzeros`/`scales` at load; the stored nibbles are already offset-binary and transfer verbatim, and the symmetric zero-points become constant words. Mixed-precision checkpoints work through the existing dense fallback for ignore-listed modules. Packing verified against `compressed-tensors` 0.17.0. The tied-embedding lm_head RTN quantization (previously AWQ-4bit only) now also covers this scheme.
- GGUF `qwen35` architecture (`src/models/gguf_model.rs`, `src/common/gdn.rs::load_gguf`): hybrid layout from `full_attention_interval` and the `ssm.*` metadata keys. Accounts for the three transforms llama.cpp's converter bakes into the file: `ssm_a` already stores the negated exponential of `A_log`, every norm except the DeltaNet gated norm has the plus-one pre-added (so the GGUF arch loads Standard norms while the HF arch loads Gemma norms), and V heads are reordered to tiled order (q/k expand by whole-block tiling instead of repeat-interleave).
- Qwen3.5 function calling (`src/server/routes/chat.rs`, `src/chat_template.rs`): the XML-style tool-call format these templates instruct (`<tool_call><function=NAME><parameter=K>V</parameter>`) is parsed into proper `tool_calls`, with multiline values preserved, JSON-typed scalars coerced, reasoning text before the block tolerated, and parallel calls supported. Tool-call `arguments` are parsed from the OpenAI wire string into a mapping for the Jinja context, matching the transformers convention: Qwen3.5's template iterates them with `items` (previously a 500 on tool-result round trips) and Qwen3-style `tojson` no longer double-encodes.
- Vision tower (`model.visual.*`) and MTP (`mtp.*`) tensors are skipped at safetensors load (about 2 GB saved on Qwen3.5-9B); DeltaNet scalar parameters keep their checkpoint F32 dtype end to end.
- GDN debug aids: `OXYDLLM_GDN_DEBUG=1` (per-stage NaN/Inf probe), `OXYDLLM_GDN_CHUNK=N` (chunk-size override).

### Performance
- TensorOps prefill GEMM (`src/common/mpp_gemm.metal`, `metal_ops.rs::maybe_mpp_matmul`, `linear.rs`): BF16 matmuls with 64 or more rows route onto Metal 4 `matmul2d`, which uses the M5 neural accelerator. Wired into the dense `Linear` path (transposed-weight kernel) and the packed-quant prefill path; decode and small batches are untouched. The library compiles at runtime once per device; `OXYDLLM_DISABLE_MPP=1` force-disables the path.
- Staged packed-quant prefill GEMM (`mpp_gemm_{w4,w8,gptq4,gptq8}_staged`, `metal_ops.rs::maybe_mpp_quant_matmul`): packed-quant prefill no longer materializes the dense weight. Each K-iteration dequantizes a 64x64 tile of B into threadgroup memory and feeds `matmul2d` in multiply-accumulate mode with a float cooperative-tensor accumulator. Covers the AWQ layout (arbitrary zero-points, so AWQ, compressed-tensors INT4, and W8A16) and the GPTQ layout, with dequantize-plus-GEMM as fallback. Besides the kernel time, this removes a transient dense-weight allocation per quantized linear per forward (up to about 100 MB on fused gate-up layers).
- FlashAttention prefill on TensorOps (`mpp_fa_bf16_d{64,128,256}`, routed inside `flash_attention_metal_prefill`): the BF16 no-softcap prefill attention path runs on `matmul2d` with cooperative-tensor destinations. The score matrix accumulates in registers, the online softmax keeps the running row max and denominator in threadgroup scratch indexed by cooperative-tensor element coordinates, and the P-times-V product accumulates into the output cooperative tensor. Causal mask with prefix offset, GQA-native, one simdgroup per 32-row Q block. F32, F16, and softcap inputs keep the existing kernel.
- Batched W4A16/W8A16 GEMV for concurrent decode (`src/common/quant_kernels.metal`, `src/common/metal_ops.rs`, `src/common/linear.rs`): packed-quant decode at 2 to 8 concurrent sequences previously fell onto the dequantize-whole-weight-plus-GEMM prefill path, making concurrency slower than serial execution. The new batch kernels unpack each weight word once and reuse it across the batch rows, the same design as the GGUF batch kernels.
- Batched GPTQ GEMV for concurrent decode (`gptq{4,8}_gemv_batch_{f16,bf16}`): GPTQ checkpoints had the same concurrency pathology. The batch kernel keeps the GPTQ geometry (one thread per output column, weights packed along the input dimension) and holds the dequantized word in registers with the row loop outermost. Concurrency coherence verified: twelve distinct concurrent prompts each answer correctly and byte-identical to their single-stream runs.
- Chunked dispatch for decode batches above 8 sequences (`PackedQuantLinear::forward`): instead of dequantizing the whole weight per layer per step, batches up to a measured per-layout threshold (AWQ 16, GPTQ 32) run as chunks of at most 8 rows on the batch GEMV kernels; larger batches and prefill keep the GEMM path.
- Gated DeltaNet fast paths: input projections, gated norm, and out_proj run once over the whole token batch; the gated RMSNorm uses the fused Metal kernels; the small beta/decay projections fuse into one matmul when dense; the cross-chunk prefill loop precomputes everything state-independent in batch.
- MoE prefill was measured and intentionally not moved to TensorOps: OLMoE expert FFNs already route through the dense Linear path and measure neutral, and gpt-oss is dominated by per-expert dispatch overhead, so faster expert GEMMs cannot change end-to-end numbers until the fused-MoE-dispatch work lands.

### Tests
- 294 unit tests green. New coverage: GDN fixtures against the transformers reference, prefill-to-decode handoff, adversarial chunked-scan stability, compressed-tensors converter ground truth, Qwen3.5 XML tool-call parsing, template-context arguments mapping, batched GEMV parity (AWQ, W8A16, GPTQ at multiple batch sizes), chunked-dispatch parity across tile boundaries, TensorOps GEMM parity (aligned, unaligned, transposed layouts), staged packed-quant parity for all four kernels on partial tiles and group sizes 32 and 64, and a FlashAttention d256 GQA-plus-prefix case matching the Qwen3.5 geometry.
- Full `scripts/stress_baseline.py` regression: 25 of 25 core models load and pass coherence with throughput at or above the documented baseline.
- New `scripts/e2e_torture.py` (local tooling): about 25 adversarial black-box tests per model covering long-context multi-needle recall, identical-token prompts, batched-vs-single byte determinism, mixed concurrency, stop/max_tokens/n/logprobs/penalties, json_object and strict json_schema with defs and anyOf, function calling, thinking on/off/streaming, and error paths. Qwen3-4B-Q4_K_M and Qwen3.5-4B pass everything except one documented expected failure (token-level stop-sequence matching).

### Benchmarks
All numbers measured on the Apple Silicon reference machine (M5, 24 GB unified memory), median of three runs.

Time to first token, prompt of about 1300 tokens, before and after the TensorOps prefill work (GEMM, staged packed-quant, FlashAttention combined):
- Qwen3-0.6B (BF16): 1.27 s to 0.63 s
- Qwen3-4B-AWQ: 6.98 s to 2.72 s
- Qwen3-1.7B-GPTQ-Int8: 2.18 s to 1.37 s
- Qwen3.5-4B (BF16): 6.79 s to 5.06 s (24 of its 32 layers are linear attention, which the FlashAttention path does not touch)
Decode throughput is unchanged by the prefill work.

Concurrent decode, aggregate tok/s, before and after the batched GEMV kernels:
- Qwen3-4B-AWQ, concurrency 4: 17.6 to 47.7
- Qwen3.5-4B-INT4, concurrency 4: 12.3 to 36.1
- Qwen3-1.7B-GPTQ-Int8: concurrency 2 from 17.8 to 58.4, concurrency 4 from 30.3 to 72.9, concurrency 8 from 52.7 to 92.0, concurrency 16 from 55.9 to 92.9; single-stream unchanged
Before the fix, concurrency 2 to 4 on these checkpoints ran below single-stream throughput.

Qwen3.5-4B decode, single stream: BF16 9.2 tok/s, compressed-tensors INT4 27.1 tok/s (20.4 before the tied lm_head quantization), mixed BF16/INT4 14.7 tok/s, GGUF Q4_K_M 24.1 tok/s. BF16 concurrency 4 aggregate scales 2.7x.

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.12.1...0.0.0-alpha.12.2

## 0.0.0-alpha.12.1

- GPT-OSS support (`GptOssForCausalLM`) shipped end-to-end: MXFP4 expert weights stay packed on Metal with fused dequant kernels, attention sinks run through a dedicated decode SDPA kernel, harmony channels are parsed server-side into `reasoning_content` / `content`, and reasoning depth is controlled with the new `reasoning_effort` request field. Verified on `gpt-oss-20b` at 14.3 tok/s decode on the Apple Silicon reference machine (M5, 24 GB); `gpt-oss-120b` uses the same architecture but exceeds the reference machine's memory and is untested.
- Concurrent serving throughput fixed: batched decode (2 to 8 sequences per forward) previously fell onto the prefill GEMM kernel and was slower than serial execution (0.53x at concurrency 2). All ten GGUF quant types now have a batched GEMV where the M activation vectors share one weight read; aggregate throughput on Qwen3-4B-Q4_K_M goes from 14.9 to 52.1 tok/s at concurrency 2 and reaches 60.7 tok/s at concurrency 8.
- GGUF models with tied embeddings (no separate `output.weight`) no longer dequantize the embedding table to a dense BF16 LM head: the quantized weights are reused directly through the fast GEMV. Qwen3-4B-Q4_K_M decode improves from 29 to 36.5 tok/s (+25%) with about 0.5 GB less resident memory.
- Non-greedy sampling overhead cut from ~2.2 ms to ~0.4 ms per token: `top_p` no longer full-sorts the vocabulary and the log-probability pass is computed only when logprobs are requested.
- Greedy speculative decoding (phase 1) behind `--draft-model` on `run` and `start`: a draft model proposes 4 tokens per step, the target verifies them in one forward, and the KV cache rolls back to the accepted prefix. Output is exact with respect to the target's greedy decode; non-greedy requests are routed to the normal sampler automatically.
- `oxydllm pull` now survives interrupted downloads: truncated shards are detected against the safetensors index, failed downloads keep completed files and drop only the partial one, and retries resume at file granularity instead of restarting from zero.
- An environment-gated decode profiler (`OXYDLLM_PROFILE_DECODE=1`) breaks per-token decode time into embed / attention / FFN / LM-head phases with Metal synchronization, at zero cost when disabled.

### New Features
- **GPT-OSS / `GptOssForCausalLM`** (`src/common/mxfp4.rs`, `src/common/moe.rs`, `src/common/attention.rs`, `src/models/parsers/hf_parser.rs`): architecture-level support covering both `gpt-oss-20b` (verified) and `gpt-oss-120b` (untested, does not fit the reference machine). MXFP4 (OCP microscaling FP4) expert weights are kept packed (blocks of 32 E2M1 values with one E8M0 exponent byte) and run through fused Metal kernels: a batched GEMV for decode (M = 1..8) and a tiled GEMM for prefill. Dequantizing gpt-oss-20b's ~19 B expert parameters to BF16 would need ~38 GB; packed residency is ~13 GB on a 24 GB machine. Experts use the gpt-oss convention: interleaved gate/up projections, clamped swiglu activation (`limit = 7.0`, `alpha = 1.702`, `(up + 1) * glu`), per-expert biases, and a router with bias. Routing reuses the existing top-k path (softmax over the selected experts is mathematically identical to `norm_topk_prob = true`). Alternating sliding/full attention layers and YaRN RoPE are parsed from `config.json` through the existing per-layer infrastructure.
- **Attention sinks with a dedicated decode kernel** (`src/common/quant_kernels.metal::sdpa_vector_sink_bf16`, `src/common/attention.rs`): gpt-oss attention adds a learned per-head sink logit to the softmax denominator, which the stock SDPA/FA kernels cannot express. Decode (q_len = 1) now runs a purpose-built kernel: one simdgroup per head, streaming online softmax over the KV positions, the sink folded into the denominator after the reduction, and native GQA indexing that reads the unrepeated K/V heads directly (no 8x `repeat_kv` materialization). Prefill falls back to the standard attention path. The kernel is parity-tested against a scalar reference and lifted gpt-oss decode from 12.3 to 14.3 tok/s (+17%). `o_proj.bias` is now loaded when present (gpt-oss is the first supported checkpoint that has one).
- **Harmony channel parsing** (`src/server/routes/engine_loop.rs`): a token-level state machine (markers, role, header, body) activates when the tokenizer carries the harmony marker tokens. Analysis and commentary channels stream as `reasoning_content`, the final channel as `content`; role names and protocol framing tokens are stripped. Unknown structure fails open to content. Both streaming and non-streaming responses are covered by the existing reasoning plumbing.
- **`reasoning_effort` request field** (`src/server/routes/types.rs`, `src/chat_template.rs`): OpenAI-style `low` / `medium` / `high` for harmony models, which cannot disable reasoning. Validated before model resolution (invalid values return `400 invalid_request_error` without loading anything); omitted from the Jinja context when unset so the template's own default (`medium`) applies. The long `apply_chat_template` signature was folded into a `TemplateOptions` struct. `pull` now also downloads `.jinja` chat template files.
- **Greedy speculative decoding, phase 1** (`src/engine.rs`, `src/common/paged.rs`, `src/scheduler/`): `--draft-model <id>` on `run` and `start` (env `OXYDLLM_DRAFT_MODEL`). Per step the draft generates 4 tokens autoregressively, the target verifies all of them in a single forward, the longest greedy-matching prefix is accepted plus a correction or bonus token, and both KV caches roll back via the new `PagedKvCache::truncate_to` (frees orphaned blocks, respects prefix-cache refcounts). Only plain-greedy sequences enter the speculative cycle (`SamplingParams::is_plain_greedy`); anything with temperature, penalties, logprobs, or logit bias decodes through the normal sampler. On the server the draft reserves half the KV budget up front, otherwise the target's allocation would starve the draft load and silently disable speculation. With the small drafts available locally there is no measured speedup yet; the machinery is correctness-verified and waits for a distilled draft.
- **Decode profiler** (`src/common/decode_profile.rs`): `OXYDLLM_PROFILE_DECODE=1` times decode phases (embed, per-layer attention and FFN, final norm, LM head) with a Metal sync per phase and reports cumulative ms/token every 64 forwards. Zero overhead when the variable is unset. This is the tool that located the tied-LM-head regression and the MoE dispatch costs.

### Performance and Efficiency
- **Batched decode GEMV for all ten GGUF quant types** (`src/common/quant_kernels.metal`, `src/common/metal_ops.rs`, `src/common/linear.rs`): the scheduler already batches concurrent decodes into one forward, but the M >= 2 path used the prefill GEMM kernel, whose fixed tile overhead made two batched tokens 3.7x more expensive than two serial ones. Each quant type now has a `gguf_*_gemv_batch_bf16` kernel where the inner loop runs the M activation vectors against a single weight read; dispatch is M = 1 to the plain GEMV, 2..8 to the batched kernel, above that to the GEMM. The four legacy kernels share one macro template. Measured per-token matmul cost at M = 2 drops 3.8x (Q4_K), and end-to-end aggregate throughput on Qwen3-4B-Q4_K_M scales 1.46x / 1.62x / 1.69x at concurrency 2 / 4 / 8 instead of regressing.
- **Register-resident dequant for heavy quants** (Q5_K, Q6_K, Q3_K): the batched kernels initially re-dequantized the weights for every token in the batch, which kept their per-token cost flat. The dequant now runs once per (row, super-block) with the scales folded into register-resident weights, making the inner loop pure FMA. Per-token cost at M = 8: Q5_K 32 to 13.1 us, Q6_K 25 to 15.2 us, Q3_K 26 to 13.6 us. With the Q6_K tied LM head batched, Qwen3-4B-Q5_K_M reaches 79 aggregate tok/s at concurrency 8 (2.47x).
- **Tied-embedding LM head stays quantized** (`src/models/gguf_model.rs`): GGUF checkpoints without a separate `output.weight` previously dequantized the embedding table into a dense BF16 `[vocab, hidden]` LM head (778 MB on Qwen3-4B) that consumed ~19% of every decode step. The tied branch now reuses the quantized embedding tensor directly through the fast GEMV: 28.95 to 36.5 tok/s (+25%) and ~0.5 GB less resident memory on Qwen3-4B-Q4_K_M. Models with a separate `output.weight` are unaffected.
- **Non-greedy sampling fast paths** (`src/sampling.rs`): `apply_top_p` no longer sorts the full vocabulary per token. A single scan collects candidates above `max_prob * 1e-4`; when their mass covers `top_p` (measured 100% of the time on real model logits, 6-7 candidates on average) the global prefix is provably contained in them and only the candidates are sorted, with a full-sort fallback for flat distributions. The log-probability pass (a full-vocabulary `ln`) is computed only when `top_logprobs` is requested, and `top_k_by_logprob` selects before sorting. Sampled decode now costs ~0.4 ms/token over greedy instead of ~2.2 ms.
- **MoE decode dispatch de-glued** (`src/common/moe.rs`): the decode path read a dense per-expert mass vector back from the GPU each layer to find the active experts. It now reads the (tiny) top-k routing result once and builds the per-expert weights on the CPU, removing the dense gate tensor, the scatter_add, and the full-width readback. Throughput-neutral on its own but simpler and covered by a new naive-equals-sparse equivalence test.

### Reliability and Correctness
- **Download resume** (`src/models/hub.rs`): three related defects found by two consecutive real network failures. (1) `is_incomplete_download` treated any directory containing at least one `.safetensors` file as complete, so a truncated shard passed the check; sharded checkpoints are now validated against `model.safetensors.index.json` (every shard present and on-disk bytes covering `total_size`). (2) The failure cleanup deleted the completed files and kept the truncated in-flight one; it now does the opposite. (3) A retry wiped the whole directory and restarted from zero; it now prunes only files whose size mismatches the upstream listing and re-downloads just those.
- **Speculative decoding KV budget reservation** (`src/models/manager.rs`): on the server, the target model's KV allocation consumed the entire `GlobalKvBudget` before the draft loaded, so `--draft-model` silently fell back to normal decoding (a WARN was the only trace). When a draft is configured, half the budget is reserved up front and released to the draft load; the draft's per-block cost never exceeds the target's, so its half always covers the target's sequence capacity.
- **Metal command-buffer pool pinned unconditionally** (`src/main.rs`): the alpha.12.0.1 fix honored a user-set `CANDLE_METAL_COMMAND_POOL_SIZE`, which made the data race re-enableable by accident. Pool size 1 is a correctness requirement on this candle version, not a tunable, and is now forced.
- **`install.sh` works before any stable release exists**: the default one-liner queried `/releases/latest`, which excludes pre-releases and returned 404 on a repository that only has alphas. The script now falls back to the newest release of any kind (with a notice), accepts `OXYDLLM_PRE=1` to target pre-releases explicitly, and `oxydllm update` pins the resolved tag when re-running the installer so `--pre` and `--nightly` actually apply the update they detected.

### CI / Infra
- **CI OK aggregation job**: a final job that depends on every other CI job, giving branch protection a single required status.
- **Codebase simplification pass**: the M = 1 and batched GGUF matmul ops were unified into one op (115 lines removed), the four legacy batch kernels were deduplicated into a macro template (136 lines), redundant manual `is_contiguous` branches were collapsed onto `Tensor::contiguous()`'s built-in short-circuit across attention/rope/norm/linear, and CLI argument parsing gained a shared `next_arg` helper (33 call sites). Dead code count after the pass: zero (verified, no `#[allow]` added anywhere).

### Tests
- Suite grows from 259 to 274. New coverage includes: MXFP4 kernel parity against a CPU reference (batched GEMV and GEMM, unaligned shapes), the gpt-oss expert math against an independent scalar reference (interleaving, clamping, the `(up + 1)` branch), `sdpa_vector_sink` against a scalar softmax-with-sink reference (GQA mapping, kv lengths unaligned to the simdgroup stride), batched GGUF GEMV parity for all ten quant types, a naive-equals-sparse MoE dispatch equivalence test, a bitwise property test for the `top_p` fast path against the full-sort reference, `PagedKvCache::truncate_to` block-freeing semantics, truncated-shard detection for sharded safetensors downloads, harmony template rendering with and without `reasoning_effort` (including the real downloaded gpt-oss template, skipped when absent), and a `400` validation test for invalid `reasoning_effort` values.
- End-to-end verification batteries (not in CI, run on the reference machine): cross-sequence correctness under batched concurrency for eight quantized models (four distinct prompts answered correctly in one batch, byte-identical determinism on repeats), the full 25-model stress baseline (25/25 coherence), and gpt-oss arithmetic/knowledge/determinism checks with harmony channel separation in both streaming and non-streaming modes.

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.12.0.1...0.0.0-alpha.12.1

## 0.0.0-alpha.12.0.1

- Fixed nondeterministic garbage output on Metal under concurrent serving — including the intermittent `Qwen3-4B-Instruct-2507-FP8` gibberish — by pinning candle's Metal command-buffer pool to a single buffer; throughput is unchanged.
- Fixed every Docker image build (CPU and all CUDA architectures) failing on a missing compile-time `OXYDLLM_BUILD_TS`.
- Silenced a `dead_code` warning emitted on the non-Metal CI test builds.
- Removed a full-vocabulary F32 materialization from the greedy per-token NaN guard.

### Reliability and Correctness
- **Metal command-buffer pool corruption under concurrency** (`src/main.rs`): `candle-metal-kernels` 0.10.2 spreads GPU work across a pool of command buffers (`CANDLE_METAL_COMMAND_POOL_SIZE`, default 5) that is not safe for concurrent encoding. When more than one thread touches the device at once — the server's tokio workers, the model-load/warmup thread, and off-thread `Tensor` drops freeing `MTLBuffer`s — operations collide and the output is silently corrupted (gibberish or `NaN`). This is why `Qwen3-4B-Instruct-2507-FP8` decoded coherently on some loads and produced garbage on others, but it affected any model served under concurrency. `main()` now sets `CANDLE_METAL_COMMAND_POOL_SIZE=1` at startup, before any device or thread is created, serializing onto one command buffer. GPU work is already serialized per device by the internal GPU lock, so there is no throughput cost — measured 53.32 vs 53.30 tok/s on Qwen3-0.6B (pool size 1 vs 5). Set the environment variable explicitly to override. With the fix the full `stress_baseline.py` run passes 25/25 models on the coherence check (the FP8 model previously failed).

### Performance and Efficiency
- **Greedy decode NaN guard** (`src/sampling.rs`): the `temperature == 0` fast path no longer promotes the entire logit row (~152 K values on the Qwen vocab) to F32 just to check for NaN. It reduces in the native dtype and casts only the one-element sum, so the argmax token id is the only value copied off the GPU per step.

### CI / Infra
- **Docker / CUDA image builds fixed** (`src/main.rs`, `build.rs`): every Docker target (CPU and all CUDA architectures) failed with `error: environment variable OXYDLLM_BUILD_TS not defined at compile time`. The Dockerfile's dummy-build layer — build dependencies with a stub `main`, then rebuild against the real sources — does not reliably reapply the build script's compile env to the final compile. `env!("OXYDLLM_BUILD_TS")` is now `option_env!(…)`: it is optional build metadata and the code already defaulted to `0`. The `dist_build` cfg gating `oxydllm update` / `uninstall` was likewise replaced by an `OXYDLLM_DIST_BUILD` compile env (emitted by `build.rs`, read via `option_env!`), removing the custom cfg, its `cargo::rustc-check-cfg` declaration, and any need for an `#[allow(unexpected_cfgs)]`.
- **`dead_code` warning on non-Metal builds** (`src/common/awq.rs`): `QuantWeight::runtime_size_bytes` and `to_device` are Metal-only but were gated `#[cfg(any(feature = "metal", test))]`, so they compiled — unused — into the CUDA/CPU test binaries and emitted a `dead_code` warning on those CI jobs. Narrowed to `#[cfg(feature = "metal")]`.

### Tests
- **Metal command-buffer race reproducer** (`src/common/linear.rs::metal_pool_ordering_race_repro`, env-gated): several threads run the same deterministic candle-matmul + custom Metal `rms_norm` chain on one shared device; identical results across threads prove correctness, while divergence or `NaN` exposes the pool race. Documents the bug and confirms `CANDLE_METAL_COMMAND_POOL_SIZE=1` fixes it.

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.12...0.0.0-alpha.12.0.1

## 0.0.0-alpha.12

- Mixture-of-Experts support shipped end-to-end: `Qwen3MoeForCausalLM` and `OlmoeForCausalLM` are routed through a new `MoeFeedForward` module with top-k router, hybrid sparse/naive dispatch chosen per call from `n_tokens` vs `top_k`, and runtime-verified output coherence on `allenai/OLMoE-1B-7B-0924-Instruct`.
- AWQ checkpoints now stay packed in memory on Metal: a fused W4A16 GEMV kernel (`PackedQuantLinear`) cuts resident weight memory ~3× (Qwen3-4B-AWQ: 7.5 → 2.5 GB) while keeping decode throughput on par with the previous fp16 dequant-at-load path.
- W8A16 GEMV + dequant wrappers built off the same bit-parametric AWQ template; `hf_parser` now accepts AWQ with `bits ∈ {4, 8}` and dispatches the right kernel at runtime.
- GPTQ checkpoints (4-bit and 8-bit, `desc_act=false`) load and run end-to-end with a dedicated Metal resident kernel family (`gptq{4,8}_gemv_*` + `dequantize_gptq{4,8}_*`); `Qwen/Qwen3-{0.6B,1.7B}-GPTQ-Int8` reach 85+ tok/s decode on Apple Silicon.
- Bf16-aware GGUF Metal fast path now covers ten quant types — `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` — with a fused `mul_mm` for prefill that dequantizes inline and removes the previous 2× residency cost on the M=1 fast path.
- GGUF loader rewritten on top of `memmap2`: `Qwen3-4B-Q4_K_M` cold load drops from 9.4 s to 2.7 s (3.47×) with bit-identical outputs on the verified checkpoint set.
- FP8 dequant on Metal is now numerically correct on block-wise-scaled checkpoints (`Qwen3-4B-Instruct-2507-FP8`): the weight × scale_inv multiply is promoted to F32 to avoid the BF16 mantissa loss that produced coherent-but-wrong outputs through 36 layers of rescaling.
- HTTP API hardened with optional Bearer authentication, per-request wall-clock timeout, sampling parameter range validation, and queue-full backpressure.
- Batched scheduler now derives `max_num_seqs` automatically from the available KV cache and exposes a bounded request queue via `--max-queued-requests`.
- Prometheus metrics endpoint (`/metrics`) exposes TTFT, decode throughput, queue depth, prefix-cache hit ratio, model weight memory, and KV cache allocation.
- New CLI commands: `oxydllm update [--pre|--nightly]` for self-update via GitHub releases and `oxydllm uninstall [--purge]` for clean removal of binary + OS service.
- `CUDA_COMPUTE_CAP` is validated at compile time against a curated list of supported architectures; the loader also warns when the binary's compiled cap is below the hardware cap.
- GPU is now required by default; pass `--allow-cpu` (or `OXYDLLM_ALLOW_CPU=1`) to opt into the CPU fallback path.
- New Metal fused kernels (`GatedGeLU-Tanh`, `GeLU-Tanh-Mul`) for Gemma-family activations, plus a NaN-propagation fix in SDPA full mode for sequences past 16 tokens.
- Per-layer KV contig buffer pool (`ContigBufferPool`) recycles tensors across sequences, removing the per-fresh-prefill zero-fill allocation.
- A focused code review pass identified 34 findings and closed 31 of them across server, performance, robustness, model loading, and engine.

### New Features
- **Mixture-of-Experts (MoE)** (`src/common/moe.rs`): `MoeFeedForward { router, experts, top_k, activation, norm_topk }` with top-k softmax routing (`arg_sort_last_dim` + `gather` + `scatter_add`). The transformer block dispatches to a dense `FeedForward` or `MoeFeedForward` based on `BlockConfig.moe`. Two equivalent forward paths are picked per call:
    - *Naive* (`n_tokens ≤ top_k`): dense gate via `scatter_add`, run each non-empty expert on the full `x_flat`. Decode-friendly (no per-expert `index_select` / `index_add` overhead).
    - *Sparse* (`n_tokens > top_k`): group token indices per expert on the CPU (small: `n_tokens × top_k` ints), then `index_select` + FFN + `index_add` per non-empty expert. Per-expert compute drops from `n_tokens` to `~n_tokens × top_k / num_experts` — up to ~8× on OLMoE-1B-7B for long prefill.
- **OLMoE / Qwen3-MoE support** (`src/models/arch_defaults.rs`, `src/models/parsers/hf_parser.rs`): `OlmoeForCausalLM` and `Qwen3MoeForCausalLM` are now in `arch_defaults`. `hf_parser` reads `num_experts` / `num_local_experts`, `num_experts_per_tok`, and `norm_topk_prob` from `config.json`. Mixtral / DeepSeek-V2/V3 remain unsupported (different tensor naming or MLA attention).
- **`QkNormLayout` auto-detection** (`src/common/attention.rs`): `q_norm` / `k_norm` weight shape is inspected at load; `[head_dim]` selects per-head normalisation (Qwen3, Gemma3), `[n_heads × head_dim]` selects flat normalisation applied to `[B, T, q_dim]` before reshape (OLMoE). Forward branches on the detected layout; no config flag added because the two cases are mutually exclusive at the shape level.
- **AWQ W4A16 resident path on Metal** (`src/common/quant_kernels.metal`, `src/common/metal_ops.rs`, `src/common/linear.rs`): packed 4-bit weights stay resident; decode runs a fused split-K GEMV kernel (`w4a16_gemv_*`), prefill/M>1 uses an inline `dequantize_w4_*` plus matmul. Qwen3-4B-AWQ resident weight memory drops from ~7.5 GB (fp16 dequant-at-load) to ~2.5 GB.
- **W8A16 (8-bit AWQ) kernel wrappers**: `w8a16_gemv_{f16,bf16}` and `dequantize_w8_{f16,bf16}` are bit-parametric instantiations of the same template as the 4-bit path. `PackedQuantLinear` carries a `bits` field and dispatches to the right kernel; `validate_quantization_config` accepts `awq` with `bits ∈ {4, 8}`.
- **GPTQ end-to-end support**: `validate_quantization_config` now accepts `gptq` with `bits ∈ {4, 8}` and `desc_act=false`; `weights.rs::try_get_gptq` loads `qweight` (packed along `in_features`), `qzeros`, `scales`, and optional `g_idx`; `dequantize_gptq` implements the PlusOne zero-point convention. A `QuantWeight` struct unifies AWQ and GPTQ behind a single `AnyLinear::from_quant` factory with a `pack_dim` field that disambiguates the layouts.
- **GPTQ resident Metal kernel** (`src/common/quant_kernels.metal`): a dedicated `gptq_gemv_impl<T, BITS>` template handles the GPTQ `[in/pack_factor, out]` layout (1 thread per output column instead of AWQ's 1 thread per `pack_factor` columns) plus `gptq_dequantize_impl<T, BITS>`. Wrappers `gptq{4,8}_gemv_{f16,bf16}` + `dequantize_gptq{4,8}_{f16,bf16}` are dispatched by `PackedQuantLinear` based on `pack_dim`. Decode on `Qwen3-0.6B-GPTQ-Int8` improves from ~50 tok/s (dequant-at-load) to ~89 tok/s with the resident path.
- **GGUF kernel suite bf16-aware** (`src/common/quant_kernels.metal`): ten quant types — `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` — each with a `gguf_*_gemv_bf16` (M=1 decode) and a fused `gguf_*_mul_mm_bf16` (M>1 prefill, dequant inline). `GgufFastPath` in `linear.rs::QLinear` activates the fast path on Metal + BF16; `QMatMul` fallback is dropped when active so weights are not held twice (no 2× memory cost). Coverage spans ~98% of the GGUF mainstream parc.
- **GGUF mmap loader** (`src/common/gguf_weights.rs`): `GgufWeights::load` and `load_shards` open the file with `memmap2::Mmap`, parse the header from a `Cursor`, and build `QTensor` from slices of the mmap (zero copy in user space; one memcpy into `MTLBuffer`). `parallelise_tensor_load` materialises tensors in parallel via `rayon::par_iter`. End-to-end load + first inference on Qwen3-4B-Q4_K_M drops from 9.4 s to 2.7 s (3.47×).
- **Stress baseline script** (`scripts/stress_baseline.py`): per-model cold/warm load time, TTFT, median decode TPS, RSS, and deterministic coherence check (`"Tokyo is the capital of"` → must contain `"japan"`). Writes CSV + JSON per run under `test-results/stress-baseline/` for regression tracking.
- **HTTP API authentication** (`src/server/routes/mod.rs`): optional `OXYDLLM_API_KEY` / `--api-key` enables a Bearer-token middleware on `/v1/*` and `/metrics`; `X-API-Key` is accepted as an alternative header; `/health` stays unauthenticated for liveness probes; mismatches return `401 invalid_api_key` via a constant-time comparison.
- **Per-request wall-clock timeout** (`--request-timeout` / `OXYDLLM_REQUEST_TIMEOUT`, default 300 s, `0` disables): non-streaming responses return `408 Request Timeout`; streaming responses emit a final `request_timeout` error chunk followed by `[DONE]` via a watchdog that races the SSE task. Dropping the inner future closes the engine channel so the underlying sequence is aborted at the next step boundary.
- **Sampling parameter range validation** (`validate_sampling_params` in `chat.rs`): out-of-range values for `temperature`, `top_p`, `min_p`, `frequency_penalty`, `presence_penalty`, `top_logprobs`, `repetition_penalty`, `n`, `max_tokens`, and `max_completion_tokens` return `400 invalid_request_error` instead of silently degrading the sampler. Also closes the user-triggerable NaN-logits path through `repetition_penalty: 0`.
- **Batched scheduler with dynamic concurrency**: at model load, `max_num_seqs` is computed as `total_kv_blocks / ceil(max_context_len / block_size)`, capped at 256, and logged. Overridable via `--max-num-seqs` / `OXYDLLM_MAX_NUM_SEQS`. Requests are held in a bounded `tokio::sync::mpsc` channel of capacity `--max-queued-requests` (default 200); once full, new arrivals receive HTTP 429 immediately.
- **Prometheus metrics endpoint** (`/metrics`, `src/server/routes/metrics.rs`): `oxydllm_ttft_milliseconds` (histogram), `oxydllm_tokens_per_second` (histogram), `oxydllm_requests_total` (counter by status), `oxydllm_queue_depth` (gauge), `oxydllm_prefix_cache_requests_total` (counter by `hit`/`miss`), `oxydllm_model_weights_bytes` (gauge), `oxydllm_kv_cache_allocated_bytes` (gauge), `oxydllm_vram_used_bytes` (gauge). Every request is also assigned a UUID-v4 `request_id` that propagates through structured logs; setting `LOG_FORMAT=json` switches the logger to JSON-per-line for Loki / Datadog / `jq`.
- **`oxydllm update [--pre|--nightly]`**: queries the GitHub releases API for the latest stable / pre-release / nightly build, compares against the version compiled into the binary (or `OXYDLLM_BUILD_TS` for nightly), and re-runs `install.sh` with the appropriate channel set. Source builds print an error and exit cleanly.
- **`oxydllm uninstall [--purge]`**: stops and removes the OS service (launchd on macOS, systemd on Linux), then self-removes the binary. `--purge` also removes `~/.oxydllm/`, including all downloaded models and configuration data. Always shows a confirmation prompt before mutating anything.
- **CUDA compute capability validation** (`build.rs`): `CUDA_COMPUTE_CAP` is matched against a curated `SUPPORTED_COMPUTE_CAPS` list (Ada Lovelace 8.9, Hopper 9.0, Blackwell 10.0/10.3, Jetson GB 11.0, Blackwell Desktop 12.0, Blackwell Edge 12.1). Out-of-list or below-minimum values fail the build with an actionable message. At runtime, `loader::select_device_at` warns when the binary's compiled cap is below the actual GPU's hardware cap.
- **GPU required by default**: `select_device_at` returns an error if no GPU device is available unless `--allow-cpu` is passed (or `OXYDLLM_ALLOW_CPU=1` is set). Avoids silently serving requests at CPU-speed throughput.
- **`ContigBufferPool`** (`src/common/paged.rs`): each `BlockAllocator` owns a small pool of retired KV contig buffers (default 4 per layer). `PagedKvCache::clear` retires the buffer instead of dropping it, and `PagedKvCache::append` takes the smallest-fit buffer from the pool on grow or fresh-start. The "stale" tail of a reused buffer is never observed: all reads narrow to `contig_len`.
- **Metal `GatedGeLU-Tanh` and `GeLU-Tanh-Mul` kernels** (`src/common/metal_ops.rs`): single-dispatch fused activations for Gemma-family models (GeLU tanh-approximation with multiplicative gate). Mirror the existing `gated_silu` / `silu_mul` shapes for Llama / Qwen.
- **FP8 quantization in validation logic**: `validate_quantization_config` accepts `float8_e4m3fn` and routes the load through the FP8 path established in alpha.11.
- **Discovery cache with atomic snapshot**: `ModelManager::discovered_with_registry()` returns `(Vec<DiscoveredModel>, BTreeMap)` from a single mutex acquisition with a 5 s TTL on the filesystem scan. Removes both the TOCTOU between manager-lock release and `discover_models`, and the per-request disk scan on `GET /v1/models{,/:id}`.
- **GGUF CPU expansion factor**: `manager.rs` reads GGUF metadata via `estimate::gguf_cpu_expansion` to compute the dequantized memory footprint (`Q4_K_M` ~7×, `Q8_0` ~4×, etc.) instead of using a flat 2× for all formats. Eliminates first-load CPU OOM on very quantized GGUF models.
- **Discovered models metadata**: `DiscoveredModel` carries `created_at` and `owned_by` (HF namespace) fields exposed by `/v1/models` and `/v1/models/{id}`.
- **Tools-streaming `[DONE]` sentinel**: the tools n ≥ 1 streaming branch now emits `[DONE]` after error / `JoinError` events, matching the non-tools paths.
- **Strict-mode JSON schema catches non-parseable JSON**: a `response_format: json_schema` request with `strict: true` whose model output is not parseable JSON now ends with `finish_reason: "content_filter"` and `content: null` instead of slipping through as `stop`.

### Performance and Efficiency
- **AWQ W4A16 fused matmul on Metal**: Qwen3-4B-AWQ resident weight memory drops from ~7.5 GB to ~2.5 GB; QKV and gate+up are fused at load (matmul count per layer = 2, same as fp16); single-shot decode throughput catches up to Ollama's Q4_K_M reference within noise.
- **GPTQ Metal resident path**: Qwen3-0.6B-GPTQ-Int8 decode improves from ~50 tok/s (dequant-at-load) to ~89 tok/s; Qwen3-1.7B-GPTQ-Int8 reaches ~42 tok/s.
- **GGUF Metal fast path**: bf16-aware GEMV port of llama.cpp / candle templates removes the bf16↔f32 host-side casts. Measured deltas (steady-state, M=1 decode):
    - Qwen2.5-1.5B-Q4_K_M: 81.5 → 92.5 tok/s (+13.5%)
    - Qwen2.5-1.5B-Q3_K_M: ~89 tok/s (≈8% faster than Q4_K_M same model)
    - Qwen3-4B-Q4_K_M: 28.8 → 31.5 tok/s (+9.4%)
    - Qwen3-4B-Q5_0: 25.6 → 27.5 tok/s (+7.4%)
    - Qwen3-1.7B-Q8_0: ~43 tok/s
  All quant types converge at ~50% memory-bandwidth utilisation, on par with the host-side cast cost they eliminated.
- **GGUF mmap loader**: Qwen3-4B-Q4_K_M cold load 9.4 s → 2.7 s (3.47×); steady-state warm load matches mmap-only baselines. Zero copy in user space, one memcpy into `MTLBuffer`.
- **GGUF fused `mul_mm` (M>1 prefill)**: dequantizes inline in the matmul kernel; previously the prefill path materialised a transient bf16 weight matrix per call (up to ~192 MB for `gate_up_proj` on Qwen3-4B). The previous M=1-only fast path doubled resident memory; the fused kernel removes that — Qwen3-4B-Q4_K_M RSS measured at 2.48 GB (was ~4.6 GB).
- **MoE hybrid dispatch**: on OLMoE-1B-7B-0924-Instruct the hybrid is ~25% faster on TTFT (256-word prompt: 9.8 s → 7.3 s) and ~60% faster on decode (6.5 → 10.6 tok/s) compared to the naive ALL-experts variant.
- **AWQ load-time parallelism**: safetensors materialisation runs through `rayon::par_iter`, paired with a dtype short-circuit when the target matches the on-disk type. gemma-4 (2011 tensors): cold load 14 s → 9.2 s; Qwen3-0.6B: 1.5 s → 0.26 s.
- **In-place sampling filters**: `apply_min_p` / `apply_top_k` / `apply_top_p` mutate `&mut [f32]` instead of returning a fresh `Vec<f32>` per token. Auxiliary buffers for `select_nth_unstable` and the indices sort are thread-local and amortize to zero allocation after the first sample — saves roughly 1.8 MB of allocation/free traffic per decoded token on Qwen-3's 152 K vocab.
- **`ContigBufferPool` reuse**: sequences on the same allocator skip the `Tensor::zeros` for the contig KV buffer after the first one. On Apple Silicon with 32 layers × 4-buffer pool, this avoids hundreds of MB of zero-fill at the start of each fresh prefill under steady-state churn.
- **`apply_top_k` single-pass filtering**: the old three-pass (filter, count, renormalize) is now one in-place pass that tracks `sum` inline.
- **KV-quant dtype reorder**: `to_device(Cpu)` is applied before `to_dtype(F32)` when reading quantized K/V back to host, so the dtype cast runs on CPU and is skipped entirely when the tensor is already F32.
- **`discover_models` cache**: the per-request filesystem scan is replaced by a 5 s TTL cache shared between `/v1/models` and `/v1/models/{id}`.

### Reliability and Correctness
- **FP8 dequant precision fix** (`src/common/weights.rs::apply_weight_scale_inv`): on Metal, FP8 weights are dequanted at load (F8E4M3 → F32 → BF16) because Metal has no FP8 compute. The previous code did the `weight × scale_inv` multiply in BF16, which compounded mantissa rounding error across 36 layers of block-wise rescaling on `Qwen3-4B-Instruct-2507-FP8`, producing coherent-but-wrong outputs ("Tokyo is not the capital of Japan") or, at low `max_tokens`, token degeneracy. The multiply is now done in F32 with a single cast back to the target dtype.
- **MoE qk_norm layout auto-detection**: OLMoE applies `q_norm` / `k_norm` to the flat `[B, T, hidden]` tensor before reshape into heads (weight shape `[hidden]`), whereas Qwen3 / Gemma3 apply per-head on `[B, H, T, head_dim]` (weight shape `[head_dim]`). The variance differs, so the layouts are not interchangeable. `Attention::load` now inspects the loaded weight's `elem_count` and branches at forward time; no config flag because the two shapes are disjoint.
- **MoE routing correctness**: top-k routing uses `arg_sort_last_dim(false)` + `narrow` + `gather` to extract the top-k probabilities, optionally renormalises (controlled by `norm_topk_prob` from `config.json`), and dispatches via a hybrid sparse/naive path. Three unit tests cover the degenerate case (num_experts=1, top_k=1 must equal a single dense FFN), the routing-mass shape, and the top_k > num_experts rejection at load.
- **Greedy NaN guard**: the greedy fast-path in `sample()` now sums logits and bails on NaN before `argmax`. Closes the "silent BOS storm" failure mode where NaN logits made `argmax` deterministically return token 0.
- **Sampler-side NaN guard on the non-greedy path**: scans `logits_vec` for NaN after dtype conversion and bails before any filter touches the tensor. Combined with the greedy guard, eliminates the NaN → sampler → serde-panic chain that could abort a streaming connection mid-response.
- **Template-render failure surfaces**: a failed `apply_chat_template` no longer falls back to a plain-text render with a 200 OK; the error now propagates as a structured `500` so thinking-model requests can't be silently downgraded to non-thinking.
- **Metal SDPA NaN propagation in full mode** (`src/common/metal_ops.rs`): the full path (sequences > 16 tokens) had a mask-handling path that let NaN values leak into the attention output. The fix masks before softmax in a way that keeps the output NaN-free even when the input mask is `-inf`.
- **Model warmup hardening**: the per-model warmup step runs through more code paths to prevent first-request NaN logits on Metal, with JIT-compilation optimizations.
- **Tied-embeddings load-time check**: `load_standard_safetensors` warns when `tie_word_embeddings = true` is selected but the safetensors file also contains an explicit `lm_head.weight` — the file's `lm_head` would otherwise be silently ignored, producing wrong logits. The default for Gemma family stays `true` because the official Gemma checkpoints omit the field.
- **Randomized top-k tie-break**: when multiple tokens tie at the top-k threshold, the kept set is now picked uniformly at random via `splitmix64` priorities (seedable for reproducibility) instead of iterating in ascending token-ID order. Removes a small but real sampling bias toward low-ID tokens during ties.
- **Atomic registry write**: `save_registry` writes to `.oxydllm_registry.json.tmp` and renames atomically. Multi-process scenarios (e.g. the server plus an interactive `oxydllm run` sharing `--models-dir`) can no longer produce a torn or empty registry.
- **Malformed-JSON recovery in `load_registry`**: a corrupt registry now emits `tracing::warn!` (with path and parse error) before falling back to an empty map, instead of silently dropping the file.
- **`Linear::new` returns `Result`**: a malformed checkpoint with a non-2D weight tensor in a `Linear` layer now produces an anyhow error at load instead of a runtime panic.
- **`parse_compute_cap` rejects two-digit minor versions**: the `major*10+minor` flat encoding becomes ambiguous past `.9`, so values like `"12.10"` now fail explicitly instead of silently collapsing to `130`.
- **`u32::try_from` on slot indices**: replaces silent `as u32` narrowing on `block_id * block_size` in `PagedKvCache` with explicit overflow checking.
- **AWQ `pack_factor` helper**: the hard-coded `8` for 4-bit packing in `weights.rs` runtime-size accounting is now a `pack_factor(bits)` helper that future bit-widths (AWQ-3 / AWQ-8) can extend without silently mis-reporting memory.
- **Metal `sdpa()` device check at call site**: `metal_ops::sdpa()` rejects non-Metal inputs at the entry point with an actionable error instead of letting candle dispatch fall through to `cpu_fwd`'s opaque "Metal-only" bail.
- **Route parameter syntax fix**: the `/v1/models/{*model_id}` capture now correctly handles `user/model` ids with embedded slashes.
- **Assorted sampling / KV cache / loader hardening**: defensive cleanups across the inference path, including explicit error propagation from `AnyLinear::from_weight_with_scale_inv` callers in `load_standard_safetensors`.

### Refactors and Maintainability
- **`QuantWeight` generalisation** (`src/common/awq.rs`): the original `AwqRawTensors` struct grew into a unified `QuantWeight { bits, group_size, pack_dim, pack_order, zero_point, qweight, qzeros: Option, scales, g_idx: Option }` that carries enough metadata to disambiguate AWQ and GPTQ at runtime. `AwqRawTensors` stays as a type alias so existing call sites keep working; the new constructors are `QuantWeight::new_awq(bits, …)` and `QuantWeight::new_gptq(bits, sym, …)`. `AnyLinear::from_quant` dispatches based on the metadata.
- **`QuantScheme` plumbed model-wide**: `ModelWeights` carries `Option<QuantScheme>` (set by the loader from `hf_parser`); `try_get_quant(prefix)` returns the right `QuantWeight` shape without each caller needing to know the format. `concat_awq_along_out` checks `bits` consistency across fused parts.
- **`FeedForwardLayer` enum** in `block.rs` selects between dense `FeedForward` and `MoeFeedForward` polymorphically; the transformer block does not branch outside this enum's `forward()`.
- **`GgufFastQuant` enum** in `metal_ops.rs` carries each supported quant type's block size, GEMV kernel name, fused `mul_mm` kernel name, op-name, and dispatch geometry. Adding a new quant type is now a single match arm per method plus the Metal kernels.
- **`engine::step()` decomposition**: the ~280-line monolithic function is now a ~95-line orchestrator. Five private helpers own the phases (`plan_prefill_inputs`, `build_batch_input`, `run_forward_pass`, `sample_prefill_outputs`, `sample_decode_outputs`). `StopRules` and `PrefixRegistry` bundles drop the per-function argument count enough to remove every `#[allow(clippy::too_many_arguments)]` from the codebase.
- **Debug-only device asserts at hot-path entries**: `block::run_transformer_layers_batch` cross-checks `token_ids` ↔ `position_ids`; `attention::forward_batch_optional_rope` cross-checks `x` ↔ `position_ids` ↔ `mask`. Pre-empts the cross-device misroute that will become possible once tensor-parallel inference lands; no release-build cost.
- **Build script comment for `OXYDLLM_COMPILED_CAP`**: documents why the value is emitted as `cargo:rustc-env` rather than `cargo:rustc-cfg`, and what to add if per-arch CUDA kernels are ever introduced.
- **Simplified model directory resolution**: legacy fallback branches in `resolve_model_path` removed; discovery logic consolidated.
- **Outdated review documents removed**: the old `CODE_REVIEW/` snapshot was misleading after the alpha.12 fixes landed; replaced by a single living `CODE_REVIEW_2026-05-15.md` at the repo root.

### Tests
- **MoE unit tests** (`src/common/moe::tests`): `moe_single_expert_topk1_matches_single_ffn` (degeneracy check), `moe_topk_routing_uses_only_topk_experts` (output finiteness + convex-combination scale), and `moe_rejects_invalid_topk` (load-time guard).
- **GPTQ parity tests** (`src/common/awq::tests` + `src/common/metal_ops::fused_kernel_parity_tests`): `dequantize_gptq_int4_matches_reference` and `dequantize_gptq_int8_matches_reference` (CPU path against a hand-built reference), `gptq{4,8}_gemv_{bf16,f16}_matches_reference` and `gptq8_dequantize_bf16_matches_reference` (Metal kernels against the CPU reference).
- **W8A16 parity tests**: `w8a16_gemv_{bf16,f16}_g{64,128}_matches_reference` and `dequantize_w8_bf16_matches_reference` exercise the bit-parametric template instantiated with `BITS=8` against synthetic data (no real AWQ-8bit checkpoint locally).
- **GGUF Q3_K coverage**: Q3_K kernel + dispatch added with the same naive-tiled `mul_mm` pattern as Q4_K / Q5_K, plus a Qwen2.5-1.5B-Q3_K_M smoke run.
- **`scripts/stress_baseline.py` baseline run** committed: 18 local models pass the deterministic coherence prompt, including the FP8 fix and OLMoE-1B-7B.
- **26 new `http_compat_tests`** for the auth / timeout / validation / schema work: scripted-engine fixture covering auth on/off (Bearer + `X-API-Key`), `/health` exemption, `/metrics` + `/v1/models` gating, every sampling field at its range edge accepted plus every OOB value rejected, stuck-engine `408`, streaming error + `[DONE]`, fast-engine not falsely timed out, and strict / non-strict schema paths under both parseable-but-invalid and non-JSON output.
- **Three coverage gaps from the May review's §E**: streaming error mid-stream emits the error chunk + `[DONE]`; `n > 1` non-streaming returns exactly N choices with distinct indices; `stream_options.include_usage: true` emits a trailing usage chunk with empty `choices` before `[DONE]`.
- **`ContigBufferPool` unit tests**: recycle across sequences, evict smallest on overflow, smallest-fit selection, growth retires old buffer.
- **Engine cache & prefix-cache tests**: `KvFakeModel` test fixture plus a unit test asserting prefix cache hits on a repeated prompt.
- **Sampling tie-break tests**: unbiased over many seeds (within ±15 % over 4 000 trials with all-equal probs) and reproducibility — `apply_top_k` with the same seed/step yields the same kept set.
- **`hf_parser` `tie_word_embeddings` tests**: Gemma config without the field defaults to `true`; non-Gemma defaults to `false`; explicit value is respected on both.
- **Discovery cache tests**: repeated reads within TTL don't rescan; explicit invalidation forces refresh; snapshot stays consistent with the registry across mutations.

### Documentation
- **README — Security section**: documents `OXYDLLM_API_KEY` setup, the Bearer / `X-API-Key` flow, the `/health` exemption, and reverse-proxy recommendations.
- **README — CUDA Status**: added a `[!IMPORTANT]` callout above the Docker tag table to make the "no tag is validated on physical NVIDIA hardware" disclaimer impossible to miss.
- **README — Compute capability table**: updated to match `build.rs::SUPPORTED_COMPUTE_CAPS` and to document the compile-time validation.
- **Public documentation site** (`docs.html`): added a Security section mirroring the README; added a cache-TTL note under `GET /v1/models`; added `OXYDLLM_ALLOW_CPU` to the environment-variables table; fixed two anchor labels pointing at the "Advanced Topics → KV cache quantization" section.
- **Code review**: `CODE_REVIEW_2026-05-15.md` is a single living document tracking the 34 findings from the May 15 review pass; 31 are closed with commit hashes, the remaining four are all `INFO` / `LOW`.

### CI / Infra
- **`oxydllm update` / `oxydllm uninstall` inherit `install.sh`'s service-management story end to end**: the `update` command re-runs `install.sh` for the appropriate channel (stable / pre / nightly); the `uninstall` command stops the launchd agent or systemd unit before removing the binary.

### Dependencies
- `memmap2 = "0.9.10"` added for the GGUF zero-copy loader.

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.11...0.0.0-alpha.12

## 0.0.0-alpha.11

- Added AWQ quantization support across attention, FFN, and `lm_head`, with QKV and gate+up fused at load time.
- New Metal-accelerated fused kernels for `gated_silu`, `silu_mul`, and logit/attention `softcap`.
- Added bias loading for QKV and output projections in both safetensors and GGUF paths.
- Reworked streaming decode to always emit from a full-sequence canonical decode, eliminating BPE drift and double-spacing artifacts.
- Introduced chunked prefill for large batched prompts to reduce peak memory during the prefill phase.

### New Features
- AWQ weight loading (`src/common/awq.rs`): `AwqRawTensors`, `dequantize_awq`, `concat_awq_along_out`, and `AWQ_PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]`. Auto-detected via `ModelWeights::try_get_awq(prefix)` for q/k/v/o, gate/up/down, and `lm_head`. Dequantization happens at load time, so no Metal kernel changes are required at inference time.
- AWQ attention loader: when `qkv_proj` is detected as AWQ, q/k/v are concatenated along the output dimension and loaded as a single fused projection (matmul count per layer = 2, identical to the fp16 path). Mixed-format layers are rejected with a descriptive error.
- AWQ FFN loader: `gate_proj` + `up_proj` AWQ tensors are fused into a single packed projection; `down_proj` is loaded as a separate AWQ linear.
- `AnyLinear::from_awq` constructor for building linear layers directly from AWQ raw tensors with optional bias.
- Quantization-config validation in the HF parser (`hf_parser.rs`) ensures only AWQ configurations supported by the runtime are accepted.
- Bias support for attention projections: `q_proj.bias`, `k_proj.bias`, `v_proj.bias`, and `o_proj.bias` are now loaded in both the safetensors and GGUF (`attn_q.bias`, `attn_k.bias`, `attn_v.bias`, `attn_qkv.bias`, `attn_output.bias`) paths. Fused QKV biases are concatenated to match the fused weight layout.
- Chunked prefill (`pick_prefill_chunk_split` in `engine.rs`): batches with two or more prefill sequences and a combined uncached length ≥ 1024 tokens are split into two halves and forwarded sequentially, sharing the same KV cache slices. Single-sequence prefills and small batches keep the original single-pass path.
- `flush_caches` extracted as a reusable helper in `block.rs` so the engine can flush pending KV writes after each prefill chunk.

### Performance and Efficiency
- **Metal `gated_silu_fused`**: single-kernel `silu(x[..H]) * x[H..]` for packed gate+up activations (Phi-3 / Phi-3.5 and AWQ-fused FFN paths), avoiding two separate kernel launches and intermediate buffers.
- **Metal `silu_mul_fused`**: single-kernel `silu(gate) * up` for the standard split gate/up FFN layout.
- **Metal `softcap_fused`**: single-kernel `tanh(x / cap) * cap` used by Gemma2/3 attention softcap and final logit softcap; replaces the three-op `(x / cap).tanh() * cap` chain.
- **Attention scratch buffer**: added `out_buf: RefCell<Option<Tensor>>` to `Attention` for reusing the output projection tensor across decode steps.
- **KV-quant flush dtype reorder**: `to_device(Cpu)` is now applied before `to_dtype(F32)` when reading quantized K/V back to host memory, so the (potentially expensive) dtype conversion runs on CPU instead of issuing an extra GPU cast.
- AWQ runtime size estimation in `estimate.rs` excludes pre-dequantization scratch tensors so the reported in-memory footprint matches the actual fp16/bf16 weight size after dequantization.

### Reliability and Correctness
- **Streaming decode rewrite** (`src/server/routes/engine_loop.rs`, `src/main.rs`): removed the per-token fast path that re-inserted a leading space when the vocab piece started with `▁` or `Ġ`. The heuristic could double-space (`"assistente"` + `" "` + `"virtuale"` → `"assistente  virtuale"`) and produce character drift that later swallowed user-visible characters. Streaming now always decodes the full accumulated id list and emits only the suffix beyond `decoded_len`, with trailing `U+FFFD` held back until the continuation token arrives. The `piece` field on the decode cache is no longer needed and was removed.
- Output of fused QKV biases requires either all of q/k/v biases or none; mismatched bias presence falls back to a separate (non-fused) projection layout to avoid silent shape errors.
- AWQ projections validate that out-features (`scales.dim(1)`) match `n_heads * head_dim` (q) and `n_kv_heads * head_dim` (k/v) before fusing.

### Refactors and Maintainability
- Engine prefill body extracted into a small closure so the chunked and single-pass paths share cache-slice handling and `flush_caches` is called uniformly at the end.
- `engine_loop.rs` split the streaming decode into a pure `emit_suffix(full, decoded_len)` helper that is independently unit-tested.

### Tests
- Streaming decode unit tests (`streaming_decode_tests` in `engine_loop.rs`): cumulative-emission matches canonical decode, no double-spacing across `Ġ`-prefixed tokens, no character loss across partial-UTF-8 token boundaries, idempotency when `decoded_len == full.len()`, defensive clamping past end of `full`, and char-boundary clamping inside multibyte sequences.
- AWQ unit tests covering load round-trips and runtime-size accounting.
- Engine chunk-split tests (`pick_prefill_chunk_split`): small-batch skip, balanced two-sequence split, dominant-first-sequence skip, and three-sequence balancing.
- Architecture regression coverage extended with additional `run_prefill` slice setups; existing slice initialization simplified.

### Documentation
- README updated to clarify model-compatibility notes.

### CI / Infra
- **Release notes now include the `CHANGELOG.md` section for the tag**: previously the release workflow set `body:` to the Installation block alone, fully overwriting the release body and leaving the changelog content visible only in the repository file. A new `Extract changelog section for this tag` step in `release.yml` slices the relevant block out of `CHANGELOG.md` (from `## <version>` to the next `## ` heading) and prepends it to the body, with the Installation/checksums block following and the auto-generated `**Full Changelog**` link appended by `softprops/action-gh-release` at the end.
- **Heading match is literal, not regex**: the awk extractor matches the version heading via `index()` rather than interpolating the tag into a regex. This makes characters like `.`, `+` (semver build metadata), and `-` behave as plain text and removes the need to escape future tag formats.
- **Prefix-collision guard**: the heading match also requires either an exact length match or a trailing whitespace character, so a tag `1.2` cannot accidentally match a heading `## 1.2.3`.
- **Inline `**Full Changelog**` and `---` separators stripped from extracted sections**: the manual `**Full Changelog**` line at the bottom of each changelog section is dropped during extraction so it doesn't duplicate the auto-generated comparison link, and standalone `---` separators between historical sections are removed for the same reason.
- **Missing-entry fallback**: if a tag is pushed without a matching `## <version>` in `CHANGELOG.md`, the release proceeds with a placeholder body and a GitHub Actions `::warning::` instead of failing, so a forgotten changelog entry never blocks a hotfix.

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.10.0.1...0.0.0-alpha.11

## 0.0.0-alpha.10.0.1

- Fixed release workflow stalling indefinitely on tag push due to missing repository context and insufficient permissions.
- Replaced deprecated `rustsec/audit-check` with `taiki-e/install-action` + `cargo audit`.
- Migrated all CI and build workflow cache jobs from `actions/cache` to `Swatinem/rust-cache`.
- Restricted CI cache writes to `main` branch only, reducing total cache storage from ~9.2 GB to ~2.6 GB.
- Added path filters to CI so it only triggers on code changes, not on docs or workflow-only commits.

### CI / Infra
- **Release workflow — repository context**: `verify-ci` was calling `gh run list` without `--repo`, causing it to fail silently in the ephemeral runner environment (no git checkout in that job). Added `--repo ${{ github.repository }}`.
- **Release workflow — permissions**: The workflow-level `permissions` block (`contents: write`, `packages: write`) implicitly set `actions: read` to `none`. `gh run list` was failing with HTTP 403, silently caught by `2>/dev/null || echo "[]"`, making every poll return `status=<none>`. Fixed by adding `permissions: actions: read` at the `verify-ci` job level.
- **Release workflow — polling timeout**: Reduced polling attempts from 40 to 20 (10 minutes). CI completes well within this window under normal conditions.
- **Security audit**: Replaced deprecated `rustsec/audit-check@v2` (required `checks: write` and is no longer maintained) with `taiki-e/install-action@v2` + `cargo audit`. Installs a prebuilt binary in ~5 s with no extra permissions needed.
- **CI cache**: Replaced all `actions/cache@v5` blocks in `ci.yml` with `Swatinem/rust-cache@v2`, which automatically prunes `incremental/` and `.fingerprint/` directories before saving. CUDA cache size reduced from ~490 MB to ~265 MB per architecture. Added `save-if: ${{ github.ref == 'refs/heads/main' }}` — PR runs restore from existing caches but do not write new entries. Total cache storage reduced from ~9.2 GB to ~2.6 GB.
- **Build cache**: Replaced all `actions/cache@v5` blocks in `build.yml` with `Swatinem/rust-cache@v2`. Each native binary build job uses a distinct `prefix-key` to prevent cache collisions with CI jobs. No `save-if` restriction since build jobs are only triggered by nightly cron and release tags, never by PRs.
- **CI path filters**: Added `paths` filters to both `push` and `pull_request` triggers. CI now only runs when `src/**`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `install.sh`, or `.github/workflows/ci.yml` change. Commits that only touch docs, images, or other workflow files no longer trigger a full CI run.

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.10...0.0.0-alpha.10.0.1

## 0.0.0-alpha.10

- **Project renamed from `rllm` to `oxydllm`** — binary, data directory, registry file, and env vars all updated.
- Added Phi-3 / Phi-3.5 support (safetensors + GGUF), including fused weight projection and LongRoPE scaling.
- Added `Mistral3ForConditionalGeneration` architecture support.
- Introduced OpenAI-compatible function calling and structured output (JSON Schema validation).
- Added FP8 weight loading with runtime dequantization and per-tensor scale handling.
- Built out a full CI/CD pipeline: CUDA multi-arch builds, ARM64, multi-platform Docker images, and architecture regression tests.
- New CLI commands: `oxydllm list` and `oxydllm version`.
- Integrated `tracing` for structured logging across the codebase.

### New Features
- Project-wide rename: binary `oxydllm`, data dir `~/.oxydllm/`, registry `.oxydllm_registry.json`, env var `OXYDLLM_DEVICES`.
- Phi-3 / Phi-3.5 model support: fused `qkv_proj` / `gate_up_proj` weight handling in both safetensors and GGUF; `build_llama_tokenizer` for GGUF tokenizer type; LongRoPE (`RopeScaling::LongRoPE`) for Phi-3.5.
- `Mistral3ForConditionalGeneration` added to the supported architecture list; `text_config` nesting in HF parser handled for multimodal configs.
- OpenAI-compatible function calling: tool definitions, tool-call detection, `ToolCallDelta` streaming, `finish_reason: "tool_calls"`.
- Structured output with JSON Schema validation (`type`, `required`, `additionalProperties`, `properties`, `items`, `enum`); invalid output yields `finish_reason: "content_filter"`.
- FP8 weight loading with per-tensor `_scale_inv` / `scale` dequantization at load time.
- Hadamard transform in KV quantization with fallback for non-power-of-two `head_dim`.
- Alternating sliding-window attention support at the layer level.
- Per-device GPU locking mechanism replacing the global lock for finer-grained concurrency control.
- `oxydllm list` command: shows locally available models with size, architecture, and last-used date.
- `oxydllm version` command.
- Graceful server shutdown with configurable timeout and OS signal handling.
- Abort-sequence API: `abort_sequence` in engine, scheduler, and routes for cancelling in-flight requests.

### Performance and Efficiency
- FP8 runtime dequantization avoids storing full-precision weight copies, reducing peak memory at load time.
- `apply_qk_with_positions` in RoPE for optimised per-position tensor handling.
- KV quantization Hadamard transform improves quantization quality for large head dims.
- `GateUpProjection::Packed` variant for pre-fused gate+up tensors (Phi-3 / Phi-3.5) avoids splitting overhead.

### Reliability and Correctness
- Fixed Gemma2 arch defaults: FFN pre/post norms were inadvertently disabled.
- Fixed RoPE `dims4` handling on the Metal feature flag path.
- Added `require-gpu` guard and hardened attention/causal-mask paths against out-of-bounds indexing.
- Fixed case-insensitive model path resolution and improved FP8 tensor key matching.
- Fixed leading-whitespace stripping in token decoding for both server streaming and interactive mode.
- Fixed Cargo release profile settings that were causing oversized debug builds.
- Causal mask functions now accept an explicit `DType` to avoid implicit promotions.

### Refactors and Maintainability
- `routes.rs` split into focused sub-modules for improved readability.
- Device key representation migrated to `DeviceLocation` enum.
- `QkvProjection` now uses `AnyLinear` internally; `GateUpProjection` extended with `Packed` and `Simple` variants.
- Registry management switched from `HashMap` to `BTreeMap` for deterministic ordering.
- Removed unused `user` field from `ChatCompletionRequest`.
- `tracing` integrated for structured, levelled logging across engine, scheduler, and server.

### Tests
- Unit tests for `Attention` and `RotaryEmbedding`.
- Unit tests for `ModelManager` and tokenizer (error handling, encoding round-trips).
- Architecture regression tests for `StandardTransformer` (CPU, run in pre-push hook and CI).

### CI / Infra
- Full GitHub Actions pipeline: CPU, CUDA (multi-arch: Ampere, Ada, Hopper, Blackwell Ultra), ARM64, macOS.
- Multi-platform Docker images for CPU with manifest-list support.
- Nightly build workflow with GHCR image cleanup for untagged images.
- Architecture regression test step gated before release publishing.
- Docker fallback: rebuild without cache on image pull failure.
- Binary stripping for macOS and Linux release artifacts.
- Rust toolchain version pinned in `rust-toolchain.toml` and read by all workflows.

### Dependencies
- `candle-core` / `candle-metal-kernels` updated to 0.10.2.
- `candle` / `cudarc` updated to 0.10.1 / 0.19.4.
- Added `fastrand` and `tempfile`.
- `action-gh-release` upgraded to v3 in nightly and release workflows.
- General dependency updates (`Cargo.lock` bump).

**Full Changelog**: https://github.com/giovannifil-64/oxydllm/compare/0.0.0-alpha.9...0.0.0-alpha.10

---

## 0.0.0-alpha.9

- Added Gemma4 support with stronger per-layer transformer configuration.
- Introduced KV cache quantization, plus QJL quantization for key residuals.
- Expanded OpenAI API compatibility with missing endpoints, fields, response objects, and error formats.
- Added system fingerprint generation for chat completion model identification.
- Improved sampling controls with `logprobs`, `top_logprobs`, `logit_bias`, and repetition window support.

### New Features
- Gemma4 architecture support and related model-loading/config upgrades.
- KV cache quantization path for reduced memory usage.
- QJL key-residual quantization support in the KV pool (`--qjl-quantization`).
- Repetition-window control for improved anti-repetition behavior.
- Extended sampling outputs to return token logprobs and top-logprobs.
- System fingerprint in chat completion responses.
- Broader OpenAI-compatible API surface and schema-aligned responses.

### Performance and Efficiency
- Quantized KV pool handling for lower memory footprint.
- Deferred-write and allocator updates for quantized cache paths.
- Separate key/value quantization size handling for tighter memory control.
- End-to-end propagation of quantization settings through loader/manager/scheduler flow.

### Reliability and Correctness
- Improved OpenAI-style error response formatting and route behavior.
- Better tokenizer handling for special tokens and chat templates.
- Stronger parser/config handling for advanced per-layer model settings.

### Refactors and Maintainability
- Removed unused `bytes_per_head` from `KvQuantizer`.
- Internal cleanup around sampling output structures and KV quantization flow.

### Dependencies
- Updated `windows-sys` dependency.

**Full Changelog**: https://github.com/giovannifil-64/rllm/compare/0.0.0-alpha.8...0.0.0-alpha.9

---

## 0.0.0-alpha.8

- Added sliding-window support and improved normalization handling for model execution.
- Introduced Metal-accelerated ops for RMSNorm, Softmax, and RoPE, with SDPA logic refactoring.
- Expanded RopeScaling support (including additional YaRN parameters) and updated parsing.
- Added abort capabilities in engine/scheduler flows for running sequence control.
- Improved model lifecycle management with model removal and registry handling improvements.

### New Features
- Sliding-window attention and related cache/model-path improvements.
- Abort functionality in engine and scheduler paths.
- Completion token tracking in engine events.
- Optional bias support in attention-related linear projection.
- Support for known unsupported architectures in defaults/parsing, with better surfacing.
- Better message truncation behavior in interactive mode.
- Additional file-type support in model size estimation.

### Performance and Efficiency
- Metal kernel usage for key transformer primitives (RMSNorm, Softmax, RoPE).
- Attention and paged KV cache optimizations for tensor handling and memory efficiency.
- Ensured tensor contiguity before critical ops in attention/cache paths.
- Simplified attention path by removing unnecessary padding logic.
- Feed-forward path optimized via GateUpProjection enum restructuring.

### Reliability and Correctness
- Improved error handling across model loading, chat template application, engine loop, and registry save flow.
- Added abort mechanism for consecutive engine errors.
- Enforced max_tokens limit in chat completions.
- Corrected architecture display for Qwen2 and Qwen3 in GGUF discovery.
- Improved transformer layer validation logic.

### Refactors and Maintainability
- Core module maintainability refactors across attention/block/mask/prefix-cache/sampling/routes.
- Simplified token decoding logic in interactive and request enqueue flows.

### Dependencies
- Removed unused rayon dependency.
- Updated Candle package source/version in Cargo.toml and Cargo.lock.

---

## 0.0.0-alpha.7

### New Features
- **Batch Processing:** Implemented native support for batch processing in Attention and Transformer blocks, optimizing concurrent inference.
- **Reasoning Capabilities:** Added `enable_thinking` support in the chat template and tokenizer for enhanced reasoning (disabled by default).
- **Architecture Enhancements:** Expanded the architecture configuration to include options for sliding window and RoPE (Rotary Position Embedding) scaling.
- **Template Engine:** Added support for Jinja2 template rendering.

### Model and Hardware Support
- **New Models:** Added support for `LlamaForCausalLM` models and updated the HuggingFace parser to support `Llama-3` and `Mistral3` architectures.
- **CUDA Support:** Added support for CUDA device selection in server and model management.
- **Metal Acceleration:** Implemented Metal-accelerated SDPA (Scaled Dot-Product Attention) with integrated kernel support for improved performance on macOS.
- **Global GPU Lock:** Implemented a global GPU lock for cross-model serialization to prevent contention during inference.

### Memory Management and Thread Safety
- **Thread Safety:** Replaced `Rc` and `RefCell` with `Arc` and `Mutex` for thread-safe memory management across allocators.
- **Caching Mechanisms:** Implemented Prefix Cache and enhanced the block allocator with reference counting.
- **Memory Budgeting:** Introduced `GlobalKvBudget` for memory management and added strict memory budget enforcement during the model loading process.
- **LRU Cache:** Added LRU cache support and integrated it into the transformer model forward implementations.
- **Size Estimation:** Enhanced model loading with accurate in-memory size estimation and reporting.

### Performance and Optimizations
- **Parallel Processing:** Added `rayon` and `rustc-hash` dependencies to optimize tensor loading with parallel processing.
- **SDPA Caching:** Added thread-local caching for causal masks and log SDPA fallback.
- **GGUF Enhancements:** Optimized GGUF file handling and improved readability.
- **Telemetry and Tracking:** Added timing logs for model warmup and enhanced request tracking. Changed the metric `first_token_sent` to `first_token_at` for better timing tracking.

### Refactoring and Bug Fixes
- **Unified Architecture:** Refactored transformer models to unify architecture handling, streamline the forward pass, and enhance configuration management.
- **Token Handling Fixes:** Ensured default EOS token IDs are properly included when parsing HuggingFace configurations, and adjusted the default `max_tokens` to consume the remaining tokens without a minimum cap.
- **Layer Refactoring:** Updated Attention and FeedForward structures to support optional rotary embeddings and removed the activation dependency. Refactored input handling for feedforward layers in TransformerBlock.
- **Codebase Cleanup:** Conducted an extensive cleanup of the engine and scheduler components by removing dead code, unused fields, and duplicate implementations.
- **Project Structure:** Reorganized the project structure to make navigation easier. 

---

## 0.0.0-alpha.6

### Server
- Added HTTP inference server (`rllm start`) with OpenAI-compatible `/v1/chat/completions` endpoint
- Streaming responses via Server-Sent Events (SSE)
- Model auto-loading on first request; idle models evicted after configurable keep-alive timeout
- New endpoints: `GET /v1/models`, `GET /v1/models/running`, `GET /health`
- Per-request `keep_alive` override in the chat completions payload
- Optional `--memory-budget <MB>` flag: LRU eviction when total loaded model size exceeds the budget
- Model registry persisted to `.rllm_registry.json` (tracks size, architecture, last used)

### Model pulling
- New `rllm pull <user/model>` command to download models from HuggingFace
- Supports `--token` / `HF_TOKEN` env var for gated models
- Progress bar with per-file download speed and size
- `--name` flag to save under a custom folder name; `--force` to overwrite

### CLI
- Replaced single-shot inference mode with `rllm run <model-name>` for interactive multi-turn chat
- Unified `--models-dir` option across all subcommands
- Improved error messages and `--help` output

### Engine
- `finish_reason` field added to completed sequences (`stop` or `length`)
- EOS token no longer emitted as a generated token

### Internals
- Async model manager with concurrent loading and waiter queuing
- `kv_block_multiplier` exposed on `load_batch_model` for tuning KV cache size
- Upgraded `tokenizers` to 0.22.2; added `axum 0.8`, `tokio 1.49`, `reqwest 0.13`

**Full Changelog**: https://github.com/giovannifil-64/rllm/compare/0.0.0-alpha.5...0.0.0-alpha.6

---

## 0.0.0-alpha.5

### Engine Module
A new `Engine` struct has been introduced as the main entry point for running inference. It wraps the scheduler and model, exposing a clean API:

- **`add_request()`** — submit a prompt with sampling parameters and a token budget.
- **`step()`** — run one scheduling + inference step, returning newly generated tokens and any completed sequences.
- **`run_to_completion()`** — convenience method that drives the engine until all queued requests finish.
- **`has_pending_work()`** — query whether there is still work in flight.

### Scheduler
A new `Scheduler` module manages request lifecycle and memory:

- **Waiting → Running → Finished** state machine per sequence.
- **Prefill / Decode phase tracking** — sequences begin in prefill mode (full prompt processed at once) then transition to decode (one token per step).
- **Capacity limits** — `max_num_sequences` and `max_tokens_per_step` caps are enforced each step.
- **Preemption under memory pressure** — when KV-cache blocks are exhausted, running sequences are evicted back to the waiting queue and recomputed later.
- **Block conservation** — KV-cache blocks are released when a sequence is retired, returning them to the shared pool.

### Batch Model Trait
A new `BatchModel` trait separates single-sequence inference from batched, cache-managed inference:

- `forward_with_cache()` accepts an externally-owned `&mut [PagedKvCache]`, enabling per-sequence cache management.
- Exposes model metadata: `num_layers`, `n_kv_heads`, `head_dim`, `dtype`, `allocators`.

### `--engine` CLI Flag
Pass `--engine` to run inference through the new engine pipeline instead of the legacy `generate()` path. Output is streamed token-by-token.

#### Paged KV Cache Improvements
- `BlockAllocator::num_total_blocks()` — inspect total block capacity.
- `PagedKvCache::num_blocks_used()` / `num_tokens_cached()` — observability helpers.
- Several previously private types (`BlockTable`, `SharedBlockAllocator`) are now `pub`.

### Bug Fixes / Internal Changes

- `Qwen3::load` now accepts a `kv_block_multiplier` parameter; the engine uses `2×` the default block count to support multiple concurrent sequences.
- `Model::forward` on `Qwen3` uses `mem::take` to avoid a double-borrow on `self.caches`.

**Full Changelog**: https://github.com/giovannifil-64/rllm/compare/0.0.0-alpha.4...0.0.0-alpha.5

---

## 0.0.0-alpha.4

### Paged KV Cache

The KV cache has been rewritten to use a paged memory management system, inspired by vLLM's PagedAttention:
- Introduced `BlockAllocator`, a pool-based memory manager that pre-allocates fixed-size blocks of KV memory, avoiding dynamic tensor concatenation on every decode step.
- Introduced `PagedKvCache`, a per-layer cache backed by `BlockAllocator`, using a block table to track allocated slots and gather live KV entries efficiently via index selection.
- Default block size is **16 tokens** (`DEFAULT_BLOCK_SIZE`).
- Memory exhaustion now returns a descriptive error instead of panicking.
- The `KvCache` module (`src/model/common/kv_cache.rs`) has been removed. All references across `attention.rs`, `block.rs`, and `qwen3/model.rs` have been updated to use `PagedKvCache`.
- `Qwen3::load` now requires a `DType` parameter to correctly initialize the typed KV pool tensors.
- The number of allocated blocks is derived from `max_position_embeddings` and `DEFAULT_BLOCK_SIZE` at model load time.

**Full Changelog**: https://github.com/giovannifil-64/rllm/compare/0.0.0-alpha.3...0.0.0-alpha.4

---

## 0.0.0-alpha.3

### KV Cache

Dramatically faster autoregressive generation via key-value caching.
- Introduced a `KvCache` structure that accumulates past key and value tensors across decoding steps, eliminating redundant recomputation of the full sequence at each step.
- Each transformer layer now holds its own dedicated cache instance, correctly reset before each new generation.
- The generation loop now processes the full prompt in a single forward pass, then feeds only the latest token at each subsequent step.
- The `Model` trait and `generate` function updated to require mutable access, reflecting stateful inference.

**Full Changelog**: https://github.com/giovannifil-64/rllm/compare/0.0.0-alpha.2...0.0.0-alpha.3

---

## 0.0.0-alpha.2

### Sampling & CLI Improvements

Configurable text generation with advanced sampling strategies.
- Replaced greedy decoding with a flexible sampling pipeline supporting temperature scaling, Top-K, Top-P (nucleus), Min-P, and repetition penalty.
- Extended the CLI with optional flags: `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`.
- Added unit tests for all sampling methods (greedy, temperature, Top-K, repetition penalty, Min-P).
- Improved argument parsing to handle flags in any order alongside positional arguments.

**Full Changelog**: https://github.com/giovannifil-64/rllm/compare/0.0.0-alpha.1...0.0.0-alpha.2

---

## 0.0.0-alpha.1

### Initial Release

First working prototype of rllm with Qwen3 support.
- Implemented the core model architecture including attention, feed-forward networks, RMS normalization, rotary positional embeddings (RoPE), and causal masking.
- Added support for loading Qwen3 models from safetensors weight files (single file or sharded via index).
- Introduced a tokenizer wrapper for encoding/decoding text using `tokenizers`.
- Implemented greedy decoding for text generation.
- Added automatic device selection: CUDA → Metal → CPU fallback.
- Basic CLI: `rllm <model-dir> <prompt>`.

**Full Changelog**: https://github.com/giovannifil-64/rllm/commits/0.0.0-alpha.1