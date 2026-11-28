# Quality and TPS fixes (Kaggle T4 relay path)

Scope: `scripts/kaggle_node0.py` → relay → `scripts/kaggle_node1.py`, plus the shared `shardflow/` modules they use.
Tested on an RTX 3050 4 GB with TinyLlama-1.1B in fp16 (T4 has no bf16). I could not test on a real T4 or over a real WAN link.

## How it was verified

- **HF reference:** `AutoModelForCausalLM.generate(do_sample=False)` on the full model, fp16, 40 tokens, using the same prompt token IDs.
- **End-to-end harness:** a local stand-in for the EC2 relay, which pairs two clients after the `0xAD` auth byte and can add a fixed one-way delay.
  - `kaggle_node1.py` runs as its own process: layers 11–22, LM head.
  - Node 0 (layers 0–11) is driven through the real `kaggle_node0.generate()`.
  - Each run does two prompts back to back, to check the session reset between prompts.
- **Unit tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p asyncio tests`: 47 passed. Plain `pytest` crashes in this environment because of a trio/eventlet plugin, with or without these changes.

End-to-end results after the fixes (every row matches HF greedy token for token):

| Mode | Spec K | Async spec | Result |
|---|---|---|---|
| eager, DynamicCache | 0 | – | match |
| eager, DynamicCache | 4 (n-gram) | off / on | match |
| CUDA graphs + static KV, both nodes | 0 | – | match |
| CUDA graphs + static KV, both nodes | 4 (n-gram) | off / on | match |

## Fixes, in the order applied

### 1. Stop tokens cut Qwen output short
- **Bug:** both Kaggle scripts always added `{151643, 151645, 128001, 128009, 2}` to the stop set. In Qwen's vocabulary, id 2 is `#`, 128001 is ` отно` and 128009 is `ナル`. Generation stopped silently on `#include`, `C#`, Python comments, and so on.
- **Fix:** new `get_stop_token_ids()` in `shardflow/orchestrator/tokenizer_utils.py`. It uses the tokenizer's eos id(s), the `generation_config` eos ids, and known end-of-turn names only when they are registered special tokens. `get_eos_token_ids()` in both scripts now calls it.
- **Verified:** Qwen2.5-7B → `{<|endoftext|>, <|im_end|>}`. TinyLlama → `{</s>}`.

### 2. UI temperature, top_k and top_p never reached Node 1
- **Bug:** the relay frame carried no sampling settings. Node 1 always sampled with its own CLI defaults (temperature 0 = greedy), so the Gradio sliders only affected the draft model. When the UI temperature was above 0, the drafts were sampled while the target was greedy, and acceptance collapsed.
- **Fix:**
  - `shardflow/transport/relay.py` adds a new frame type `0x04` (`MSG_TENSOR_SAMPLED`) that carries `(temperature, top_k, top_p)`. Receivers still accept `0x01`.
  - Node 0 sends its settings on every frame. Node 1 uses them, falling back to its CLI values for old frames.
  - The send path now has a single serializer (it used to be duplicated). The receive path builds the tensor straight from the receive buffer instead of copying it twice more.
- **Verified:** socket-pair round trip of tensor, drafts, round id and sampling; old-format frames still parse; relay unit tests pass.

### 3. CUDA graphs produced wrong outputs
- **Bug:** `CUDAGraphRunner` captured the layers without an `attention_mask`.
  - Single-token decode attended to all `max_cache_len` slots, including the empty zero ones.
  - Verify (K+1 tokens) fell back to SDPA `is_causal`, which aligns from the top-left against the full 2048-slot cache, so each query only saw cache slots 0..4.
  - Measured over 11 layers, compared with eager: decode cosine similarity 0.30–0.66; verify −0.006.
- **Fix:** `shardflow/node/cuda_graph.py`.
  - The causal mask and RoPE are computed inside the graph from the static position buffer, so replay only writes the hidden-state input and the start position.
  - The per-element position writes in `replay_verify` are now a single `torch.add`.
  - The cache is reset after capture.
  - The eager static-cache mask in `node.py`, previously a Python loop with one GPU write per row, is now vectorized.
- **Verified:** graph vs eager over 20 decode steps and a K+1 verify block: cos = 1.0000 everywhere, relative error 0.1–0.2% (fp16 noise).
- **Test change:** `tests/unit/test_cuda_graph_runner.py` had the same bug in its eager reference (no mask, no `cache_position`). The reference is now masked.

### 3b. Graph capture held 1.43 GB of extra VRAM (found while testing #3)
- **Bug:** weights loaded by `load_layer_slice` kept `requires_grad=True` (100 of 100 tensors). Graph capture runs outside `inference_mode`, so autograd kept activations alive. The draft model had the same problem.
- **Fix:**
  - `load_layer_slice` calls `requires_grad_(False)` on every module it returns.
  - The draft model is set to `requires_grad_(False)`.
  - Both graph captures run under `torch.no_grad()`.
- **Verified:** capture on 11 TinyLlama layers: +1.43 GB before, +0.03 GB after. The original code ran out of memory on the 4 GB card in the two-node graph test for this reason. On a T4 the leak would be larger for 7B/14B slices.

### 4. Draft model fell out of sync after a full accept
- **Bug:** `generate_drafts(k)` feeds the current token plus d0..d(k−2), never the last draft. When all k drafts were accepted, `rewind()` set the length past what the draft model had stored. The next round then had a hole in the static cache, or a position off by one in the dynamic cache.
- **Fix:** `shardflow/node/draft_model.py`.
  - The draft sampler remembers the last draft it hasn't fed. `rewind(target)` feeds it when `target == seq_len + 1`, and otherwise truncates.
  - The greedy graph path now keeps argmax → next input on the GPU, with one `.tolist()` for all k drafts instead of one `.item()` per token.
  - The sampling path passes explicit `position_ids` / `cache_position`.
  - The draft cache is now 2048 tokens to match the target (it was 1024).
- **Verified:** TinyLlama drafting for itself must never be rejected.
  - Original code: 11 rejections (eager) and 5 (graphs).
  - Fixed: 0 in both modes.

### 5. LM head over the whole prompt at prefill
- **Bug:** Node 1 ran norm + LM head over every prompt position and then used only the last row. For Qwen-7B with a 2k prompt that is about a 600 MB logits tensor and wasted matmul.
- **Fix:** Node 1 slices `[:, -1:]` before norm and LM head. `PipelineNode._forward(..., head_last_only=True)` does the same for the prefill and plain-decode callers. Verify still gets all K+1 positions.

### 6. Smaller TPS fixes
- **Batched verify sampling:** `sample_tokens_batched()` in `shardflow/orchestrator/sampler.py` picks a token for all K+1 positions with one host sync. It is used by Node 1 and `node.py`. Checked: greedy output is identical to `sample_next_token`, and the sampled distribution matches within sampling noise.
- **Eager `_forward`:** layer devices are resolved once, instead of `list(layer.parameters())` per layer per token. The timing `cuda.synchronize()` calls now run only when a profiler is attached (`node.profile_forward`), which `generate()` sets from its `profiler` argument.
- **Send path:** the extra `cuda.synchronize()` before `.cpu()` is gone (`.cpu()` already waits).

### 7. Output text and token-limit fixes on Node 0
- **Streaming text:** it used to decode one token at a time, which dropped SentencePiece spaces ("Theskyisblue" with Llama tokenizers) and could split multi-byte characters. It now decodes the whole generated sequence and emits the difference, holding back a trailing partial character.
- **Double BOS:** `tokenizer.encode()` no longer adds a second BOS when the chat template already starts with one (Llama-3). Qwen is unaffected.
- **Token limit:** speculative rounds could overshoot `max_tokens` by up to K. They are now capped.

### 8. Pipelined speculation (`--async-spec`)
- **Bug:** `generate()` accepted `enable_async_spec` / `spec_window` but never used them. Node 0 never sent a `parent_round_id`, so this feature didn't exist in the code.
- **Design (window 1, greedy only):**
  - While round r is on the wire, Node 0 assumes r will be fully accepted. It guesses r's bonus token g (the draft model's next token via `DraftSampler.predict_after_drafts()`, or the n-gram continuation), drafts K tokens after g, and runs its own layers on them.
  - It sends this as round r+1 with `parent=r` and g as the first draft token.
  - Node 1 runs r+1 only if r was fully accepted *and* its bonus equals g. Otherwise it sends a stale reply, and Node 0 rolls back its KV and draft state to the committed length.
  - Replies to discarded rounds are drained before `generate()` returns, so the next prompt can't read one as its prefill token.
- **Measured** (local relay with 43 ms one-way delay = 86 ms RTT, both nodes with graphs, n-gram K=4):

| Prompt | Sync TPS | Async TPS | Pipelined hits |
|---|---|---|---|
| repetitive ("I like green apples." ×10) | 32.5 | **46.0** (+41%) | 5/6 |
| normal ("why is the sky blue") | 9.1 | 9.1 | 0/2 |

- **Caveats:** the gain depends on how often rounds are fully accepted. With the 0.5B neural draft (README: ~65% hit rate) it should land between these two rows, but I have not measured it. Output was identical to HF greedy in every run.

## Results on real Kaggle T4s (2026-11-28)

**Setup:**
- Qwen2.5-7B-Instruct in fp16, branch `perf-quality-fixes` (commit `b63c2dc`), torch 2.10 (cu128), transformers 4.57.1.
- Node 0: 2× T4. Layers 0–14 on cuda:0, Qwen2.5-0.5B draft on cuda:1, K=4.
- Node 1: layers 14–28 + LM head on one T4.
- Both Kaggle sessions were in Council Bluffs, Iowa. The relay is on EC2 us-east-2. Measured network RTT ≈ 43 ms.
- `--benchmark`: 3 fixed prompts × 128 tokens, greedy.

| Run | Node 0 | Node 1 | Avg TPS | Max TPS | Avg TTFT |
|---|---|---|---|---|---|
| 1 | eager, sync spec | eager | 12.14 | 13.83 | 617 ms |
| 2 | CUDA graphs, sync spec | eager | 15.96 | 17.71 | 164 ms |
| 3 | CUDA graphs, `--async-spec` | eager | 19.90 | 23.02 | 168 ms |
| 4 | CUDA graphs, `--async-spec` | CUDA graphs + static KV | **20.45** | **23.30** | 170 ms |

**Correctness:** all four runs gave identical output: 123 spec rounds, 3.11 tokens/round, 52.8% bonus accept, and the same text. The graph paths on both nodes and the pipelined speculation therefore change speed only, not tokens.

**Pipelining:** in Run 3, prompt 1 ran at 21.97 TPS with 17 of 34 pipelined rounds used.

**Per-round profile:**
- Draft generation: 124 ms (eager) → 72 ms (draft CUDA graph) → about 35 ms with async, where part of it overlaps the network wait.
- Node 0's 14 layers: 36 ms eager vs about 42 ms as a graph. The static cache attends over all 2048 slots, so the graph is not faster for the big model's layers. The win comes from the draft graph.
- Node 1: about 41 ms for its 14 layers. The LM head is now 0.2–0.5 ms per token.

**Reference:** the September run of the old code in the same notebook (eager, K=4, one prompt, 256 tokens) reported 9.08 TPS with a 37.7% draft accept rate. Different prompt length, so it is not a strict comparison.

**Where the README's 28.10 TPS came from:** it was a single-prompt peak at K=8 over 63 tokens. The same config reproduces it on this branch (graphs + async, K=8, `--max-tokens 64`):

| Prompt | README (Aug 19) | This branch | Accept |
|---|---|---|---|
| Quantum entanglement | 28.10 | **31.12** | 86.1% (7.89 tok/round) |
| Fibonacci DP | 19.13 | 17.88 | 48.1% |
| Pipeline parallelism | 13.69 | 11.18 | 25.0% |
| Average | 20.31 | 20.06 | |

- **Prompt dependence:** TPS mostly tracks how predictable the text is for the 0.5B draft. The opening of a well-known explanation is near-perfectly drafted, and the number falls on harder text.
- **K=8 at 128 tokens:** 16.26 TPS average, below K=4's 20.45. K=8 drafts cost about 87 ms per round, and Node 1 runs the 9-token verify eagerly because its graph was captured for K+1=5.

**Adaptive K (`--adaptive-k`, commit `d341ee9`), measured:**
- **Config:** K between 2 and 8 (+2 after a fully accepted round, −1 when fewer than half the drafts are accepted), graphs + async on both nodes. Node 1 now captures verify graphs for lengths 2..9 (`--max-spec-k 8`).
- **Result:** 18.13 TPS average over 128 tokens (21.76 / 18.49 / 14.13; average K 5.9 / 6.3 / 4.2). That is below fixed K=4 (20.45).
- **Why:** with the draft at about 9 ms per token, each extra draft costs more than it gains. `--adaptive-k` stays off by default, and **fixed K=4 is the best measured setting on T4**. Adaptive K should be revisited once the draft model is faster, using a gentler growth rule.

**Attention-length buckets (commit `f223947`), measured on the same T4 setup:**
- **The change:** static caches used to attend over all 2048 slots on every step. Graphs are now captured per bucket (256/512/1024/2048) on a shared cache, and the smallest bucket that fits is used. This applies to the draft model and to both nodes.
- **Draft model:** 16.4 → 11.9 ms per token at short context (RTX 3050). On the T4 run, draft time per round fell from 35 ms to 24 ms.

| Config (3 prompts × 128 tokens) | Before buckets | With buckets |
|---|---|---|
| K=4, graphs + async on both nodes | 20.45 avg / 23.30 max | **26.13 avg / 29.63 max** |
| K=8, adaptive K | 18.13 avg / 21.76 max | 23.88 avg / 28.76 max |

- **Same output:** the K=4 rows produced identical output (123 rounds, 3.11 tokens/round, 52.8% accept), so the gain is speed only.
- **Best setting:** fixed K=4 is still the best.
- **Relay retry (commit `4af9dba`):** Node 0 now retries the relay handshake. The relay pairs connections in arrival order, so a dead socket left by a stopped or timed-out node was getting paired with the next Node 0, which then failed.

**Tree speculation: assessed, not built.**
- **Gain estimate from these numbers:** a "top-2 leaf" tree (the draft's second-choice token at each depth) adds tokens only when the main chain fails and the alternative was right. When that happens it saves one bonus token, since the target's correction token is already emitted for free. That is roughly +0.2 tokens per round (about +5%).
- **Fuller trees:** branching cost more draft forwards; draft time is the cost being cut here.
- **Cost of building it:** a tree attention mask inside the CUDA graphs, depth-based positions, KV compaction of the accepted path on both nodes (static and dynamic caches), and a protocol change.
- **When it becomes worth it:** only with a much stronger drafter (EAGLE/Medusa-style head) or batched branch drafting.

**Next bottlenecks:**
1. **Draft generation:** still about 9 ms per token for the 0.5B draft on T4. It should be about 3 ms if bandwidth-bound, so it is worth profiling.
2. **Network:** both nodes were in Iowa but traffic went through an Ohio relay (about 43 ms RTT). A relay in the same region, or a direct connection, would remove most of that.
3. **Node 0 static cache:** the static-cache attention length should match the real context instead of always being 2048.

## Corrections to my earlier review
- I said the static KV cache allocates every model layer on every node. With transformers 4.57, `StaticCache` allocates lazily, and only the node's own layers got storage (11 of 22). What remains true is that `rewind_static_cache` / `reset` loop over all layer entries, which costs a few launches and no memory.

## Not done yet (still open)
- **Rejection sampling for temperature > 0:** proper speculative sampling (min(1, p/q)). It needs the draft probabilities sent over the wire. The current sample-and-compare method is correct but accepts less.
- **Repetition penalty:** none exists. Node 1 only sees hidden states, so it would need the token history.
- **Tied embeddings:** Qwen2.5-0.5B, 1.5B and 3B as the *target* model still leave `lm_head` uninitialized. 7B and 14B are fine.
- **RoPE fallback:** `node.py` hardcodes base 1e6 (wrong for Llama). The fallback is only used when `rotary_emb` is missing.
- **Prefill:** chunked, pipelined prefill (overlapping network and compute for long prompts) is not implemented.
- **Batching:** there's no multi-session support or batching. Node 1 still uses one `relay_session`.
- **n-gram drafter:** `min_ngram_size=1` gives noisy matches. It could also always propose K tokens, since verifying extra tokens over WAN is almost free.
- **Static-cache rewinds:** they zero the whole tail of every layer. That isn't needed now that masking is correct.
- **`scripts/colab_node1.py`:** it has its own verify loop and wasn't updated for sampling-over-wire or the bonus-guess check. Don't pair it with a Node 0 running `--async-spec`.
