"""
Token sampling — converts logits to next token ID.

Supports:
    - Greedy (argmax)
    - Temperature scaling
    - Top-k filtering
    - Top-p (nucleus) filtering
"""

import torch
import torch.nn.functional as F


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    """
    Sample the next token from logits.

    Args:
        logits: [vocab_size] logits for the last position
        temperature: scaling factor (0 = greedy, >0 = sampling)
        top_k: if > 0, keep only top-k logits
        top_p: if < 1.0, use nucleus sampling

    Returns:
        Token ID (int)
    """
    # Greedy
    if temperature <= 0 or temperature < 1e-8:
        return logits.argmax(dim=-1).item()

    # Temperature scaling
    logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_val = torch.topk(logits, top_k, dim=-1).values[..., -1]
        logits = torch.where(logits < kth_val, torch.full_like(logits, float("-inf")), logits)

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold (always keep top-1)
        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_mask[..., 0] = False
        sorted_logits[sorted_mask] = float("-inf")

        # Scatter back to original ordering
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    # Sample
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


def sample_tokens_batched(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> list[int]:
    """
    Sample one token per row of logits [n, vocab] with a single host sync.

    Same per-row distribution as sample_next_token; used for speculative verification so the
    K+1 candidate positions cost one .tolist() instead of K+1 .item() round-trips.
    """
    if temperature <= 0 or temperature < 1e-8:
        return logits.argmax(dim=-1).tolist()

    logits = logits.float() / temperature
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_val = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth_val, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        sorted_mask = (torch.cumsum(sorted_probs, dim=-1) - sorted_probs) >= top_p
        sorted_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
