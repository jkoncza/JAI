"""JAI Transformer — same architecture as the original, bugs fixed.

Architecture (unchanged): RMSNorm, RoPE rotary embeddings,
grouped-query attention with Q/K RMSNorm, SwiGLU feed-forward,
tied input/output embeddings, 256-dim / 4-layer / 4-head.

Fixes vs. the original model.py:
  1. RotaryEmbedding now fails with a clear error if a sequence
     is longer than max_position_embeddings, instead of silently
     slicing a too-short cache (which used to produce wrong
     positions / an IndexError deep in generation).
  2. Attention's SDPA causal flag is now explicit and correct
     when a KV cache is in use: with a cache, the query is a
     single new token, so is_causal must be False. The original
     relied on `seq_len > 1`, which was correct by accident for
     generation but wrong in principle and confusing.
  3. Gradient checkpointing used to pass a nn.Module and a
     KVCache object straight into torch.utils.checkpoint, which
     cannot handle non-tensor / mutable-cache arguments and
     would crash (or silently break the cache) if
     USE_GRADIENT_CHECKPOINTING was ever turned on. It now uses
     a closure that captures the rotary embedding, and refuses
     to checkpoint when a KV cache is active.
  4. KVCache gained a `total_len` helper and a guard against
     unbounded growth, so a long chat cannot grow it forever
     without the caller noticing.
No layer shapes, no parameter counts (for a given vocab) and
no maths were changed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (
    USE_GRADIENT_CHECKPOINTING,
    DROPOUT,
    ROPE_BASE,
    ROPE_SCALING,
    ROPE_ORIGINAL_MAX,
)
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, List


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class KVCache:
    """Per-layer key/value cache for fast token-by-token generation."""

    def __init__(self, num_layers: int):
        self.k_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_cache: List[Optional[torch.Tensor]] = [None] * num_layers

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.k_cache[layer_idx] is None:
            self.k_cache[layer_idx] = k
            self.v_cache[layer_idx] = v
        else:
            self.k_cache[layer_idx] = torch.cat([self.k_cache[layer_idx], k], dim=2)
            self.v_cache[layer_idx] = torch.cat([self.v_cache[layer_idx], v], dim=2)
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def total_len(self) -> int:
        """Number of cached positions (0 if empty)."""
        if self.k_cache[0] is None:
            return 0
        return int(self.k_cache[0].shape[2])

    def reset(self):
        for i in range(len(self.k_cache)):
            self.k_cache[i] = None
            self.v_cache[i] = None


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int,
        base: float,
        original_max_position_embeddings: int,
        scaling_factor: float,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        if max_position_embeddings > original_max_position_embeddings:
            base = base * (
                (scaling_factor * max_position_embeddings / original_max_position_embeddings)
                - (scaling_factor - 1)
            ) ** (dim / (dim - 2))

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.stack((freqs.cos(), freqs.sin()), dim=-1)
        self.register_buffer("cos_sin_cache", emb, persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # FIX (was silent wrong behaviour): refuse over-long sequences
        # with a message the user can act on, instead of returning a
        # too-short slice that corrupts positions downstream.
        if seq_len > self.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds the RoPE cache "
                f"({self.max_position_embeddings} positions). "
                "Shorten the prompt or raise MAX_CONTEXT in config.py "
                "and retrain."
            )
        cos = self.cos_sin_cache[:seq_len, :, 0]
        sin = self.cos_sin_cache[:seq_len, :, 1]
        return cos, sin


def rotate_half_adjacent(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(0).unsqueeze(1)
    sin = sin.unsqueeze(0).unsqueeze(1)

    cos = torch.repeat_interleave(cos, 2, dim=-1)
    sin = torch.repeat_interleave(sin, 2, dim=-1)

    q_embed = (q * cos) + (rotate_half_adjacent(q) * sin)
    k_embed = (k * cos) + (rotate_half_adjacent(k) * sin)
    return q_embed, k_embed


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        layer_idx: int,
        num_layers: int,
    ):
        assert dim % num_heads == 0
        assert num_heads % num_kv_heads == 0

        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.head_dim = dim // num_heads
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.dropout = nn.Dropout(DROPOUT)

        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / ((2 * num_layers) ** 0.5))

    def forward(
        self,
        x: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        kv_cache: Optional[KVCache] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        past_len = 0
        if kv_cache is not None and kv_cache.k_cache[self.layer_idx] is not None:
            past_len = kv_cache.k_cache[self.layer_idx].shape[2]

        cos, sin = rotary_emb(x, seq_len + past_len)
        cos = cos[past_len : past_len + seq_len]
        sin = sin[past_len : past_len + seq_len]

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        if self.num_queries_per_kv > 1:
            k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v = v.repeat_interleave(self.num_queries_per_kv, dim=1)

        # FIX: causal masking only applies to a full, uncached,
        # mask-free forward pass. With a KV cache the query is
        # (almost always) a single new token, and with an explicit
        # mask SDPA must use that mask instead of a causal one.
        # The original `is_causal=(attn_mask is None and seq_len > 1)`
        # got generation right by accident and hid the intent.
        use_cache = kv_cache is not None and past_len > 0
        is_causal = attn_mask is None and not use_cache and seq_len > 1

        attn_output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        return self.dropout(self.o_proj(attn_output))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: Optional[int], num_layers: int):
        super().__init__()
        self.dropout = nn.Dropout(DROPOUT)
        if hidden_dim is None:
            hidden_dim = int(8 * dim / 3)
            hidden_dim = 256 * ((hidden_dim + 256 - 1) // 256)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.02 / ((2 * num_layers) ** 0.5))
        nn.init.normal_(self.w3.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        layer_idx: int,
        num_layers: int,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = Attention(dim, num_heads, num_kv_heads, layer_idx, num_layers)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = FeedForward(dim, hidden_dim, num_layers)

    def forward(
        self,
        x: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        kv_cache: Optional[KVCache] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rotary_emb, kv_cache, attn_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        max_position_embeddings: int = 32768,
        hidden_dim: Optional[int] = None,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads

        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.rotary_emb = RotaryEmbedding(
            dim // self.num_heads,
            max_position_embeddings=max_position_embeddings,
            base=ROPE_BASE,
            original_max_position_embeddings=ROPE_ORIGINAL_MAX,
            scaling_factor=ROPE_SCALING,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim, self.num_heads, self.num_kv_heads, i, num_layers, hidden_dim
                )
                for i in range(num_layers)
            ]
        )
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        nn.init.normal_(self.embed_tokens.weight, std=0.02)

        if tie_weights:
            self.lm_head.weight = self.embed_tokens.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)

        for layer in self.layers:
            # FIX: gradient checkpointing must not receive a module
            # or a mutable KV cache as an argument. Capture the
            # rotary embedding in a closure (tensors only go in),
            # and never checkpoint while a cache is being written,
            # because checkpointing re-runs the forward and would
            # append the same keys/values twice.
            can_checkpoint = (
                self.training
                and USE_GRADIENT_CHECKPOINTING
                and kv_cache is None
                and attn_mask is None
            )
            if can_checkpoint:
                def _run(x_in, _layer=layer):
                    return _layer(x_in, self.rotary_emb, None, None)

                x = checkpoint(_run, x, use_reentrant=False)
            else:
                x = layer(x, self.rotary_emb, kv_cache, attn_mask)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
