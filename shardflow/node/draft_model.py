"""
Speculative Decoding Draft Sampler and KV Cache Rewind Utilities.
Enables generating K candidate tokens locally on Node 0 in a single network roundtrip.
"""

import logging
import queue
import threading
import time
from typing import Optional, List, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig
from transformers.cache_utils import DynamicCache, StaticCache, Cache
from shardflow.orchestrator.sampler import sample_next_token
from shardflow.node.kv_cache import BucketedStaticCache, cache_buckets, pick_bucket

logger = logging.getLogger(__name__)


def rewind_dynamic_cache(cache: DynamicCache, target_seq_len: int) -> None:
    """Rewind DynamicCache to target_seq_len across all HuggingFace Transformers versions."""
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = target_seq_len

    # Try native crop if available
    if hasattr(cache, "crop"):
        try:
            cache.crop(target_seq_len)
            return
        except Exception:
            pass

    # Legacy key_cache / value_cache
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache") and cache.key_cache:
        for layer_idx in range(len(cache.key_cache)):
            if cache.key_cache[layer_idx] is not None:
                cache.key_cache[layer_idx] = cache.key_cache[layer_idx][:, :, :target_seq_len, :]
            if cache.value_cache[layer_idx] is not None:
                cache.value_cache[layer_idx] = cache.value_cache[layer_idx][:, :, :target_seq_len, :]
        return

    # Modern transformers (DynamicLayer objects in cache.layers)
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            for attr in ("keys", "key_states", "k"):
                if hasattr(layer, attr) and getattr(layer, attr) is not None:
                    t = getattr(layer, attr)
                    if t.shape[2] > target_seq_len:
                        setattr(layer, attr, t[:, :, :target_seq_len, :])
            for attr in ("values", "value_states", "v"):
                if hasattr(layer, attr) and getattr(layer, attr) is not None:
                    t = getattr(layer, attr)
                    if t.shape[2] > target_seq_len:
                        setattr(layer, attr, t[:, :, :target_seq_len, :])


def rewind_static_cache(cache: StaticCache, target_seq_len: int) -> None:
    """Rewind StaticCache to target_seq_len by zeroing out rejected key/value slots."""
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = target_seq_len
    # ponytail: safely zero out all rejected slots under inference_mode
    with torch.inference_mode():
        if hasattr(cache, "layers"):
            for layer in cache.layers:
                if hasattr(layer, "keys") and layer.keys is not None:
                    try:
                        layer.keys[:, :, target_seq_len:, :].zero_()
                    except Exception:
                        pass
                if hasattr(layer, "values") and layer.values is not None:
                    try:
                        layer.values[:, :, target_seq_len:, :].zero_()
                    except Exception:
                        pass


def rewind_kv_cache(cache: Cache, target_seq_len: int) -> None:
    """Universal KV cache rewind for either DynamicCache or StaticCache."""
    if isinstance(cache, StaticCache):
        rewind_static_cache(cache, target_seq_len)
    elif isinstance(cache, DynamicCache):
        rewind_dynamic_cache(cache, target_seq_len)


# Global acceleration flags
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class DraftSampler:
    """
    Lightweight draft model sampler running on Node 0.
    Generates K candidate tokens locally at high throughput (~80+ TPS).
    ponytail: Uses StaticCache + CUDA Graph capture on CUDA devices for zero-allocation
    kernel dispatch, falling back to DynamicCache on CPU.
    """

    def __init__(
        self,
        model_path: str,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        spec_k: int = 4,
        max_cache_len: int = 2048,
        enable_cuda_graphs: bool = True,
    ):
        self.model_path = model_path
        self.device = torch.device(device) if isinstance(device, str) else device
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.float16
        self.dtype = dtype
        self.spec_k = spec_k
        self.max_cache_len = max_cache_len
        self._seq_len: int = 0
        # Last draft token returned by generate_drafts but not yet fed through the draft model
        self._unfed_token: Optional[int] = None
        self._is_cuda = (self.device.type == "cuda" and torch.cuda.is_available())
        self.use_cuda_graphs = self._is_cuda and enable_cuda_graphs

        logger.info("Loading draft model %s on %s (dtype=%s, K=%d, cuda_graphs=%s)...", model_path, device, dtype, spec_k, self.use_cuda_graphs)
        import os
        target_cache = "/kaggle/working/hf_home" if os.path.exists("/kaggle") else None
        actual_path = model_path
        if not os.path.exists(actual_path):
            if "0.5B" in actual_path:
                actual_path = "Qwen/Qwen2.5-0.5B-Instruct"
            elif "1.5B" in actual_path:
                actual_path = "Qwen/Qwen2.5-1.5B-Instruct"
            elif "7B" in actual_path:
                actual_path = "Qwen/Qwen2.5-7B-Instruct"

        self.model = AutoModelForCausalLM.from_pretrained(
            actual_path,
            torch_dtype=dtype,
            cache_dir=target_cache,
        ).to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self.transformer = getattr(self.model, "model", self.model)
        self.lm_head = getattr(self.model, "lm_head", None)

        self._decode_graph: Optional[torch.cuda.CUDAGraph] = None
        self._static_input_ids: Optional[torch.Tensor] = None
        self._static_pos_ids: Optional[torch.Tensor] = None
        self._static_cache_pos: Optional[torch.Tensor] = None
        self._static_argmax: Optional[torch.Tensor] = None
        self.static_cache: Optional[StaticCache] = None
        self.cache: Optional[DynamicCache] = None

        if self.use_cuda_graphs:
            try:
                with torch.no_grad():
                    self._init_cuda_graphs()
            except Exception as e:
                logger.warning("DraftSampler: CUDA Graph capture failed (%s), falling back to DynamicCache eager mode.", e)
                self.use_cuda_graphs = False
                self._decode_graph = None

        if not self.use_cuda_graphs:
            self.cache = DynamicCache()
            self._cur_tensor = torch.zeros((1, 1), dtype=torch.long, device=self.device)

    def _init_cuda_graphs(self) -> None:
        """
        Pre-allocate a StaticCache and capture one single-token decode graph per attention bucket.
        Each graph attends only to the first B cache slots (B = 256/512/1024/2048), and replay picks
        the smallest bucket that holds the current position: about 28% faster per draft token
        than always attending to all 2048 slots (Qwen2.5-0.5B, measured).
        """
        self.static_cache = BucketedStaticCache(
            config=self.model.config,
            max_batch_size=1,
            max_cache_len=self.max_cache_len,
            device=self.device,
            dtype=self.dtype,
        )
        self._static_input_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_cache_pos = self._static_pos_ids.view(1)
        self._static_argmax = torch.zeros((1, 1), dtype=torch.long, device=self.device)

        def step():
            out = self.transformer(
                input_ids=self._static_input_ids,
                past_key_values=self.static_cache,
                position_ids=self._static_pos_ids,
                cache_position=self._static_cache_pos,
                use_cache=True,
                return_dict=False,
            )
            h = out[0] if isinstance(out, (tuple, list)) else out
            logits = self.lm_head(h[:, -1:, :]) if self.lm_head is not None else h[:, -1:, :]
            self._static_argmax.copy_(logits.argmax(dim=-1))

        self._buckets = cache_buckets(self.max_cache_len)
        self._decode_graphs = {}
        s = torch.cuda.Stream(device=self.device)
        pool = None
        try:
            for bucket in self._buckets:
                self.static_cache.attend_len = bucket
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        step()
                torch.cuda.current_stream(device=self.device).wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=s, pool=pool):
                    step()
                pool = pool or graph.pool()
                self._decode_graphs[bucket] = graph
        finally:
            self.static_cache.attend_len = None
        self._decode_graph = self._decode_graphs[self._buckets[-1]]

        # Warmups wrote into the cache; clear it
        rewind_static_cache(self.static_cache, 0)
        logger.info("DraftSampler: captured CUDA decode graphs on %s for attention buckets %s", self.device, self._buckets)

    def _graph_for(self, needed: int):
        """Decode graph whose attention bucket holds `needed` positions."""
        return self._decode_graphs[pick_bucket(needed, self.max_cache_len)]

    @property
    def seq_len(self) -> int:
        """Current absolute sequence length of the draft model's KV cache."""
        return self._seq_len

    def reset(self) -> None:
        """Reset draft model KV cache for a new session."""
        if self.use_cuda_graphs and self.static_cache is not None:
            rewind_static_cache(self.static_cache, 0)
        else:
            self.cache = DynamicCache()
        self._seq_len = 0
        self._unfed_token = None

    @torch.inference_mode()
    def prefill(self, prompt_tokens: List[int]) -> None:
        """
        Prefill draft model with prompt tokens so candidate tokens are generated
        in the correct conversational context (prevents gibberish / repetition loops).
        """
        self.reset()
        if not prompt_tokens:
            return
        input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=self.device)
        if self.use_cuda_graphs and self.static_cache is not None:
            pos_ids = torch.arange(len(prompt_tokens), dtype=torch.long, device=self.device).unsqueeze(0)
            cache_pos = torch.arange(len(prompt_tokens), dtype=torch.long, device=self.device)
            self.static_cache.attend_len = pick_bucket(len(prompt_tokens), self.max_cache_len)
            try:
                self.transformer(
                    input_ids=input_ids,
                    past_key_values=self.static_cache,
                    position_ids=pos_ids,
                    cache_position=cache_pos,
                    use_cache=True,
                    return_dict=False,
                )
            finally:
                self.static_cache.attend_len = None
        else:
            self.transformer(
                input_ids=input_ids,
                past_key_values=self.cache,
                use_cache=True,
                return_dict=False,
            )
        self._seq_len = len(prompt_tokens)

    def rewind(self, target_seq_len: int) -> None:
        """
        Set the draft KV cache to target_seq_len after verification.

        generate_drafts(k) feeds the current token plus the first k-1 drafts, so when all k drafts
        are accepted the target is one past what the draft model has seen: feed the last draft now,
        otherwise the next round runs with a hole (static cache) or an off-by-one position (dynamic).
        """
        unfed, self._unfed_token = self._unfed_token, None
        if target_seq_len == self._seq_len + 1 and unfed is not None:
            self._feed(unfed)
            return
        target_seq_len = min(target_seq_len, self._seq_len)
        if self.use_cuda_graphs and self.static_cache is not None:
            rewind_static_cache(self.static_cache, target_seq_len)
        elif self.cache is not None:
            rewind_dynamic_cache(self.cache, target_seq_len)
        self._seq_len = target_seq_len

    @torch.inference_mode()
    def predict_after_drafts(self) -> Optional[int]:
        """
        Greedy guess of the token after the last returned draft (feeds that draft, which
        generate_drafts left unfed). Used by pipelined speculation to start the next round
        before the current one is verified. Returns None if there is no pending draft.
        """
        tok, self._unfed_token = self._unfed_token, None
        if tok is None:
            return None
        out = self._feed(tok)
        if out.dim() == 1:  # eager path returns logits
            return int(out.argmax(-1).item())
        return int(out.view(-1)[0].item())  # graph path returns the argmax buffer

    @torch.inference_mode()
    def _feed(self, token: int, need_logits: bool = False) -> torch.Tensor:
        """Run one token through the draft model at position _seq_len; returns logits (eager) or the graph's argmax buffer."""
        if not need_logits and self.use_cuda_graphs and self._decode_graph is not None:
            self._static_input_ids.fill_(token)
            self._static_pos_ids.fill_(self._seq_len)  # cache_position is a view of this buffer
            self._graph_for(self._seq_len + 1).replay()
            self._seq_len += 1
            return self._static_argmax
        pos = torch.tensor([[self._seq_len]], dtype=torch.long, device=self.device)
        static = self.use_cuda_graphs and self.static_cache is not None
        if static:
            self.static_cache.attend_len = pick_bucket(self._seq_len + 1, self.max_cache_len)
        try:
            out = self.model(
                input_ids=torch.tensor([[token]], dtype=torch.long, device=self.device),
                past_key_values=self.static_cache if static else self.cache,
                position_ids=pos,
                cache_position=pos.view(1),
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            if static:
                self.static_cache.attend_len = None
        self._seq_len += 1
        return out.logits[0, -1, :]

    @torch.inference_mode()
    def generate_drafts(
        self,
        current_token: int,
        k: Optional[int] = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> List[int]:
        """
        Generate K candidate draft tokens locally.
        ponytail: Replays captured CUDA Graph with zero CPU kernel launches when greedy and on CUDA.
        """
        k = k or self.spec_k
        if k <= 0:
            return []

        # CUDA Graph fast path for greedy decode
        if (temperature <= 0 or temperature < 1e-8) and self.use_cuda_graphs and self._decode_graph is not None:
            # Feed each argmax back on-device; one host sync for all k drafts instead of one per token
            out = torch.empty((k,), dtype=torch.long, device=self.device)
            self._static_input_ids.fill_(current_token)
            self._static_pos_ids.fill_(self._seq_len)  # cache_position is a view of this buffer
            graph = self._graph_for(self._seq_len + k)  # one bucket that holds all k positions
            for i in range(k):
                graph.replay()
                out[i : i + 1].copy_(self._static_argmax.view(1))
                self._static_input_ids.copy_(self._static_argmax)
                self._static_pos_ids.add_(1)
            self._seq_len += k
            draft_tokens = out.tolist()
            self._unfed_token = draft_tokens[-1]
            return draft_tokens

        # Eager greedy path (fallback for CPU or non-graph mode)
        if temperature <= 0 or temperature < 1e-8:
            self._cur_tensor.fill_(current_token)
            gpu_drafts: List[torch.Tensor] = []

            for _ in range(k):
                hidden_states = self.transformer(
                    input_ids=self._cur_tensor,
                    past_key_values=self.cache,
                    use_cache=True,
                    return_dict=False,
                )[0]
                if self.lm_head is not None:
                    next_tok = self.lm_head(hidden_states[:, -1:, :]).argmax(dim=-1)
                else:
                    next_tok = hidden_states[:, -1:, :].argmax(dim=-1)
                gpu_drafts.append(next_tok)
                self._cur_tensor.copy_(next_tok)
                self._seq_len += 1

            if not gpu_drafts:
                return []
            draft_tokens = torch.cat(gpu_drafts, dim=-1).squeeze(0).tolist()
            self._unfed_token = draft_tokens[-1]
            return draft_tokens

        # Sampling path (when temperature > 0)
        draft_tokens: List[int] = []
        next_tok = current_token

        for _ in range(k):
            logits = self._feed(next_tok, need_logits=True)
            sampled_id = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            draft_tokens.append(sampled_id)
            next_tok = sampled_id

        self._unfed_token = draft_tokens[-1] if draft_tokens else None
        return draft_tokens


class AsyncDraftSampler:
    """
    Dedicated background worker thread for DraftSampler running on secondary GPU (e.g. cuda:1).
    Decouples draft generation from main inference thread so drafting on cuda:1 overlaps
    100% with Node 0 forward pass and TCP network verification round-trip.
    """

    def __init__(self, sampler: DraftSampler):
        self.sampler = sampler
        self._jobs: queue.Queue = queue.Queue(maxsize=4)
        self._results: queue.Queue = queue.Queue(maxsize=4)
        self._stopped = threading.Event()
        self._active_job_id = 0
        self._lock = threading.Lock()

        self._thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="AsyncDraftSamplerWorker",
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        if self.sampler.device.type == "cuda":
            try:
                torch.cuda.set_device(self.sampler.device)
            except Exception:
                pass

        while not self._stopped.is_set():
            try:
                job = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue

            if job is None:
                break

            job_id, current_token, k, temperature, top_k, top_p = job
            t0 = time.perf_counter()
            try:
                drafts = self.sampler.generate_drafts(
                    current_token=current_token,
                    k=k,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
            except Exception as e:
                logger.error("AsyncDraftSampler error in worker: %s", e)
                drafts = []
            t1 = time.perf_counter()
            draft_time_ms = (t1 - t0) * 1000.0

            self._results.put((job_id, drafts, draft_time_ms))
            self._jobs.task_done()

    def submit(
        self,
        current_token: int,
        k: Optional[int] = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> int:
        """Submit an asynchronous draft generation job to cuda:1."""
        with self._lock:
            self._active_job_id += 1
            jid = self._active_job_id
            # Clear old unprocessed results if any
            while not self._results.empty():
                try:
                    self._results.get_nowait()
                except queue.Empty:
                    break
            self._jobs.put((jid, current_token, k, temperature, top_k, top_p))
            return jid

    def get(self, job_id: int, timeout: Optional[float] = None) -> Tuple[List[int], float, float]:
        """
        Wait for draft result.
        Returns: (draft_tokens, draft_gen_ms, wait_at_recon_ms)
        """
        t_wait_0 = time.perf_counter()
        while True:
            res_jid, drafts, draft_time_ms = self._results.get(timeout=timeout)
            if res_jid == job_id:
                t_wait_1 = time.perf_counter()
                wait_at_recon_ms = (t_wait_1 - t_wait_0) * 1000.0
                return drafts, draft_time_ms, wait_at_recon_ms

    def prefill(self, prompt_tokens: List[int]) -> None:
        """Synchronously prefill draft model cache before starting decode."""
        self.sampler.prefill(prompt_tokens)

    def rewind(self, target_seq_len: int) -> None:
        """Rewind draft model cache to target sequence length."""
        self.sampler.rewind(target_seq_len)

    @property
    def seq_len(self) -> int:
        return self.sampler.seq_len

    @property
    def spec_k(self) -> int:
        return self.sampler.spec_k

    @spec_k.setter
    def spec_k(self, val: int) -> None:
        self.sampler.spec_k = val

    def stop(self) -> None:
        self._stopped.set()
        try:
            self._jobs.put_nowait(None)
        except Exception:
            pass
