"""An encoder–decoder Transformer (Vaswani et al., 2017), written out layer by layer.

Only PyTorch's basic modules are used (``nn.Linear``, ``nn.Embedding``, ``nn.LayerNorm``);
attention, masking, positional encoding and the layer stacks are implemented here.

Differences from the original paper, all common practice since:

* **Pre-norm** layers (LayerNorm before each sub-layer, plus a final one), which train stably
  without careful warmup tuning.
* One **shared embedding matrix** for source, target and the output projection, which suits a
  joint English–Hindi vocabulary and saves ~33M parameters at the base size.

The base configuration (6+6 layers, d_model 512, 8 heads, d_ff 2048, 32k vocabulary) has about
60M parameters.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32_000
    d_model: int = 512
    n_heads: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    max_positions: int = 1024

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


PRESETS = {
    "base": ModelConfig(),
    # For tests and CPU smoke runs only.
    "tiny": ModelConfig(
        vocab_size=1000, d_model=64, n_heads=4, n_encoder_layers=2, n_decoder_layers=2, d_ff=128
    ),
}


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, dropout: float = 0.0) -> Tensor:
    """Scaled dot-product attention: softmax(q·kᵀ / √d) · v.

    ``q`` is (batch, heads, queries, d), ``k`` and ``v`` are (batch, heads, keys, d). ``mask`` is
    boolean and broadcasts to (batch, heads, queries, keys); True marks keys a query may see.
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    if dropout:
        weights = F.dropout(weights, p=dropout)
    return weights @ v


class MultiHeadAttention(nn.Module):
    """Projects to ``n_heads`` smaller heads, attends in each, and recombines.

    ``fused`` switches to PyTorch's fused kernel (``scaled_dot_product_attention``), which
    computes the same function with less memory; tests check the two agree.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.fused = True

    def _split(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_head).transpose(1, 2)

    def keys_values(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._split(self.k_proj(x)), self._split(self.v_proj(x))

    def forward(self, x: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        q = self._split(self.q_proj(x))
        p = self.dropout if self.training else 0.0
        if self.fused:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        else:
            out = attention(q, k, v, mask, dropout=p)
        batch, _, length, _ = out.shape
        return self.out_proj(out.transpose(1, 2).reshape(batch, length, -1))


class FeedForward(nn.Sequential):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, *self.self_attn.keys_values(h), mask))
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderCache:
    """Keys and values computed in earlier decoding steps, per decoder layer.

    Self-attention keys/values grow by one position per step; cross-attention keys/values over
    the encoder output are computed once. ``reorder`` follows beams in beam search.
    """

    def __init__(self) -> None:
        self.self_kv: dict[int, tuple[Tensor, Tensor]] = {}
        self.cross_kv: dict[int, tuple[Tensor, Tensor]] = {}

    @property
    def length(self) -> int:
        return self.self_kv[0][0].size(2) if self.self_kv else 0

    def reorder(self, index: Tensor) -> None:
        for store in (self.self_kv, self.cross_kv):
            for layer, (k, v) in store.items():
                store[layer] = (k.index_select(0, index), v.index_select(0, index))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, index: int) -> None:
        super().__init__()
        self.index = index
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        self_mask: Tensor | None,
        memory_mask: Tensor,
        cache: DecoderCache | None = None,
    ) -> Tensor:
        h = self.norm1(x)
        k, v = self.self_attn.keys_values(h)
        if cache is not None:
            if self.index in cache.self_kv:
                past_k, past_v = cache.self_kv[self.index]
                k, v = torch.cat([past_k, k], dim=2), torch.cat([past_v, v], dim=2)
            cache.self_kv[self.index] = (k, v)
        x = x + self.drop(self.self_attn(h, k, v, self_mask))

        if cache is not None and self.index in cache.cross_kv:
            mk, mv = cache.cross_kv[self.index]
        else:
            mk, mv = self.cross_attn.keys_values(memory)
            if cache is not None:
                cache.cross_kv[self.index] = (mk, mv)
        x = x + self.drop(self.cross_attn(self.norm2(x), mk, mv, memory_mask))
        return x + self.drop(self.ff(self.norm3(x)))


def sinusoids(length: int, d_model: int) -> Tensor:
    """Fixed positional encodings: sin/cos at geometrically spaced frequencies."""
    position = torch.arange(length, dtype=torch.float32)[:, None]
    freq = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model)
    )
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * freq)
    table[:, 1::2] = torch.cos(position * freq)
    return table


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.register_buffer(
            "positions", sinusoids(cfg.max_positions, cfg.d_model), persistent=False
        )
        self.encoder_layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_encoder_layers))
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(cfg, i) for i in range(cfg.n_decoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(cfg.d_model)
        self.decoder_norm = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # Tied embeddings: N(0, 1/d) keeps output logits at a sensible scale at the start.
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model**-0.5)
        with torch.no_grad():
            self.embed.weight[PAD_ID].zero_()

    def set_fused_attention(self, fused: bool) -> None:
        for module in self.modules():
            if isinstance(module, MultiHeadAttention):
                module.fused = fused

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _embed(self, ids: Tensor, offset: int = 0) -> Tensor:
        length = ids.size(1)
        if offset + length > self.cfg.max_positions:
            raise ValueError(f"sequence longer than max_positions={self.cfg.max_positions}")
        x = self.embed(ids) * math.sqrt(self.cfg.d_model)
        return self.drop(x + self.positions[offset : offset + length])

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor]:
        """Encoder output and the source mask (batch, 1, 1, src_len): True for real tokens."""
        mask = (src != PAD_ID)[:, None, None, :]
        x = self._embed(src)
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return self.encoder_norm(x), mask

    def decode(
        self, tgt: Tensor, memory: Tensor, memory_mask: Tensor, cache: DecoderCache | None = None
    ) -> Tensor:
        """Next-token logits (batch, tgt_len, vocab) for each target position.

        With a ``cache``, ``tgt`` holds only the new positions and earlier ones are reused.
        """
        offset = cache.length if cache is not None else 0
        length = tgt.size(1)
        # Position i (absolute offset + i) may see keys 0 … offset + i: causal masking.
        keys = torch.arange(offset + length, device=tgt.device)
        queries = torch.arange(offset, offset + length, device=tgt.device)
        self_mask = (keys[None, :] <= queries[:, None])[None, None]
        x = self._embed(tgt, offset)
        for layer in self.decoder_layers:
            x = layer(x, memory, self_mask, memory_mask, cache)
        return self.decoder_norm(x) @ self.embed.weight.T

    def forward(self, src: Tensor, tgt_in: Tensor) -> Tensor:
        memory, mask = self.encode(src)
        return self.decode(tgt_in, memory, mask)
