"""
CUDA Graph Runner for ShardFlow Pipeline Nodes.

Captures and replays static computation graphs for transformer layer slices,
eliminating PyTorch CPU kernel launch overhead and memory management jitter.

Supports dual-shape captured graphs:
1. Decode Graph: shape [1, 1, hidden_dim] for single-token autoregressive generation
2. Verify Graph: shape [1, spec_k, hidden_dim] for speculative multi-token verification
"""

import logging
from typing import Optional, Tuple
import torch
import torch.nn as nn
from transformers.cache_utils import StaticCache

logger = logging.getLogger(__name__)


class CUDAGraphRunner:
    """
    Manages CUDA Graph capture and fast replay for a ModelSlice.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        hidden_size: int,
        device: torch.device,
        dtype: torch.dtype,
        spec_k: int = 4,
        rotary_emb: Optional[nn.Module] = None,
        enabled: bool = True,
        verify_lengths: Optional[list] = None,
    ):
        self.layers = layers
        # Multi-token lengths to capture verify graphs for (default: just K+1). Adaptive K and
        # n-gram drafts produce varying lengths; any length without a graph falls back to eager.
        self.verify_lengths = sorted({int(n) for n in (verify_lengths or [spec_k + 1]) if int(n) > 1})
        self.hidden_size = hidden_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.spec_k = spec_k
        self.rotary_emb = rotary_emb
        self.enabled = enabled and (self.device.type == "cuda" and torch.cuda.is_available())

        # Inspect layer signature once for position_embeddings parameter compatibility
        self._layer_accepts_pos_emb = False
        if self.layers and len(self.layers) > 0:
            import inspect
            try:
                sig = inspect.signature(self.layers[0].forward)
                self._layer_accepts_pos_emb = "position_embeddings" in sig.parameters
            except Exception:
                self._layer_accepts_pos_emb = False

        # Graphs
        self._decode_graph: Optional[torch.cuda.CUDAGraph] = None
        self._verify_graph: Optional[torch.cuda.CUDAGraph] = None

        # Static IO Buffers for Decode [1, 1, D]
        self._static_decode_in: Optional[torch.Tensor] = None
        self._static_decode_out: Optional[torch.Tensor] = None
        self._static_decode_pos: Optional[torch.Tensor] = None
        # ponytail: cache_position must be a static in-place buffer so graph replay
        # writes to the correct KV slot — derived tensors freeze at capture position 0
        self._static_decode_cache_pos: Optional[torch.Tensor] = None

        # length -> (graph, static_in, static_cache_pos, static_out, base_arange)
        self._verify_graphs: dict = {}

        # Static Cache dedicated to graph capture
        self._capture_cache: Optional[StaticCache] = None
        self.is_captured = False

    def can_use_graph(self, seq_len: int) -> bool:
        """Return True if a graph exists for this sequence length."""
        if not self.enabled or not self.is_captured:
            return False
        return seq_len == 1 or seq_len in self._verify_graphs

    def capture(self, static_cache: StaticCache) -> bool:
        """
        Capture CUDA Graphs for [1, 1, D] and [1, K+1, D] forward passes.

        Everything that depends on the position (RoPE cos/sin and the attention mask) is computed
        inside the graph from the static position/cache_position buffers, so replay only has to
        write those buffers. The mask is required: without it SDPA attends to every one of the
        max_cache_len slots (decode) or uses top-left causal alignment (verify), both of which
        give wrong outputs.
        """
        if not self.enabled:
            logger.info("CUDA Graphs disabled or running on non-CUDA device.")
            return False

        try:
            with torch.no_grad():
                return self._capture(static_cache)
        except Exception as e:
            logger.warning("CUDA Graph capture failed (falling back to eager execution): %s", e)
            self.is_captured = False
            self._decode_graph = None
            self._verify_graph = None
            self._verify_graphs = {}
            return False

    def _capture(self, static_cache: StaticCache) -> bool:
        logger.info("Capturing CUDA Graphs on %s (hidden_size=%d, spec_k=%d)...", self.device, self.hidden_size, self.spec_k)
        self._capture_cache = static_cache
        max_len = static_cache.get_max_cache_shape() if hasattr(static_cache, "get_max_cache_shape") else static_cache.max_cache_len
        self._key_idx = torch.arange(int(max_len), device=self.device, dtype=torch.long).view(1, -1)

        s = torch.cuda.Stream(device=self.device)

        # 1. Decode graph [1, 1, D]
        self._static_decode_in = torch.zeros((1, 1, self.hidden_size), device=self.device, dtype=self.dtype)
        self._static_decode_pos = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self._static_decode_cache_pos = self._static_decode_pos.view(1)
        self._decode_graph, self._static_decode_out = self._capture_one(
            s, self._static_decode_in, self._static_decode_pos, self._static_decode_cache_pos
        )

        # 2. Verify graphs [1, L, D] for each configured length
        for verify_len in self.verify_lengths:
            base = torch.arange(verify_len, device=self.device, dtype=torch.long)
            static_in = torch.zeros((1, verify_len, self.hidden_size), device=self.device, dtype=self.dtype)
            static_pos = base.clone().unsqueeze(0)
            static_cache_pos = static_pos.view(verify_len)
            graph, static_out = self._capture_one(s, static_in, static_pos, static_cache_pos)
            self._verify_graphs[verify_len] = (graph, static_in, static_cache_pos, static_out, base)
            static_cache.reset()
        if self.spec_k + 1 in self._verify_graphs:  # keep the old single-graph attributes populated
            self._verify_graph = self._verify_graphs[self.spec_k + 1][0]

        # Capture warmups wrote garbage K/V into the slot; clear it before real use
        static_cache.reset()
        self.is_captured = True
        logger.info("CUDA Graphs successfully captured for decode [1, 1, D] and verify lengths %s!", self.verify_lengths)
        return True

    def _capture_one(self, stream, static_in, static_pos, static_cache_pos):
        stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward_eager(static_in, static_pos, self._capture_cache, static_cache_pos)
        torch.cuda.current_stream(device=self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_out = self._forward_eager(static_in, static_pos, self._capture_cache, static_cache_pos)
        return graph, static_out

    def replay_decode(self, hidden_states: torch.Tensor, position: int) -> torch.Tensor:
        """Replay captured decode graph for [1, 1, D] at absolute position `position`."""
        if not self.is_captured or self._decode_graph is None:
            raise RuntimeError("Decode graph not captured")
        self._static_decode_in.copy_(hidden_states)
        self._static_decode_pos.fill_(position)  # cache_position is a view of this buffer
        self._decode_graph.replay()
        return self._static_decode_out

    def replay_verify(self, hidden_states: torch.Tensor, start_position: int) -> torch.Tensor:
        """Replay the captured verify graph for [1, L, D] starting at absolute position `start_position`."""
        entry = self._verify_graphs.get(hidden_states.shape[1]) if self.is_captured else None
        if entry is None:
            raise RuntimeError(f"Verify graph not captured for length {hidden_states.shape[1]}")
        graph, static_in, static_cache_pos, static_out, base = entry
        static_in.copy_(hidden_states)
        torch.add(base, int(start_position), out=static_cache_pos)
        graph.replay()
        return static_out

    def _forward_eager(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[StaticCache],
        cache_position: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Eager forward used for warmup and graph capture (all position-dependent tensors derive from the buffers)."""
        h = hidden_states
        if cache_position is None:
            cache_position = position_ids.view(-1)

        pos_emb = None
        if self.rotary_emb is not None:
            try:
                pos_emb = self.rotary_emb(h, position_ids)
            except Exception:
                pos_emb = None

        # Additive causal mask over the full static cache: query i (absolute position p_i) sees keys 0..p_i
        allowed = self._key_idx <= cache_position.view(-1, 1)
        mask = torch.zeros(allowed.shape, device=h.device, dtype=h.dtype).masked_fill_(~allowed, torch.finfo(h.dtype).min)
        mask = mask.view(1, 1, allowed.shape[0], allowed.shape[1])

        for layer in self.layers:
            kwargs = {
                "attention_mask": mask,
                "position_ids": position_ids,
                "past_key_values": cache,
                "use_cache": True,
                "cache_position": cache_position,
            }
            if self._layer_accepts_pos_emb and pos_emb is not None:
                kwargs["position_embeddings"] = pos_emb

            out = layer(h, **kwargs)
            h = out[0] if isinstance(out, tuple) else out

        return h
