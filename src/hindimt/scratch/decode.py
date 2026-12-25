"""Decoders for the scratch Transformer: greedy, temperature sampling and beam search.

All of them encode the source once and then extend the target one token at a time, reusing
earlier keys and values through :class:`~hindimt.scratch.model.DecoderCache`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from hindimt.scratch.model import BOS_ID, EOS_ID, PAD_ID, DecoderCache, Transformer


@dataclass
class Hypotheses:
    """Token ids per input (BOS, EOS and padding removed) and whether each hit the length cap."""

    tokens: list[list[int]]
    capped: list[bool]


def _strip(row: list[int]) -> tuple[list[int], bool]:
    """Cut at the first EOS; report whether there was one."""
    if EOS_ID in row:
        return row[: row.index(EOS_ID)], True
    return [t for t in row if t != PAD_ID], False


@torch.inference_mode()
def greedy(
    model: Transformer,
    src: Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> Hypotheses:
    """Pick the most likely token each step, or sample from softmax(logits / temperature)."""
    memory, memory_mask = model.encode(src)
    batch = src.size(0)
    cache = DecoderCache()
    last = torch.full((batch, 1), BOS_ID, dtype=torch.long, device=src.device)
    finished = torch.zeros(batch, dtype=torch.bool, device=src.device)
    steps: list[Tensor] = []
    for _ in range(max_new_tokens):
        logits = model.decode(last, memory, memory_mask, cache)[:, -1].float()
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            # Sample on the CPU so a seeded generator gives the same draws on every device.
            nxt = torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(1).to(src.device)
        else:
            nxt = logits.argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
        steps.append(nxt)
        finished |= nxt == EOS_ID
        if finished.all():
            break
        last = nxt[:, None]
    rows = torch.stack(steps, dim=1).tolist() if steps else [[] for _ in range(batch)]
    stripped = [_strip(row) for row in rows]
    return Hypotheses([t for t, _ in stripped], [not done for _, done in stripped])


@torch.inference_mode()
def beam_search(
    model: Transformer,
    src: Tensor,
    max_new_tokens: int,
    num_beams: int,
    length_penalty: float = 1.0,
) -> Hypotheses:
    """Keep the ``num_beams`` best partial translations per input; finished ones are scored by
    total log-probability divided by length ** ``length_penalty``.

    A sentence stops once it has ``num_beams`` finished hypotheses (early stopping). With one
    beam this is exactly greedy decoding.
    """
    batch, k = src.size(0), num_beams
    memory, memory_mask = model.encode(src)
    memory = memory.repeat_interleave(k, dim=0)
    memory_mask = memory_mask.repeat_interleave(k, dim=0)
    cache = DecoderCache()
    device = src.device

    scores = torch.zeros(batch, k, device=device)
    scores[:, 1:] = float("-inf")  # all beams start identical: expand only the first
    seqs = torch.full((batch * k, 1), BOS_ID, dtype=torch.long, device=device)
    finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(batch)]
    done = [False] * batch

    for _ in range(max_new_tokens):
        logits = model.decode(seqs[:, -1:], memory, memory_mask, cache)[:, -1].float()
        logp = torch.log_softmax(logits, dim=-1).view(batch, k, -1)
        vocab = logp.size(-1)
        candidates = (scores[:, :, None] + logp).view(batch, -1)
        top_scores, top_ids = candidates.topk(2 * k, dim=-1)

        new_scores = torch.full((batch, k), float("-inf"), device=device)
        origin = torch.zeros(batch, k, dtype=torch.long, device=device)
        token = torch.full((batch, k), PAD_ID, dtype=torch.long, device=device)
        for b in range(batch):
            if done[b]:
                origin[b] = torch.arange(k, device=device)
                continue
            live = 0
            for score, flat in zip(top_scores[b].tolist(), top_ids[b].tolist(), strict=True):
                beam, tok = divmod(flat, vocab)
                if score == float("-inf"):
                    break
                if tok == EOS_ID:
                    hyp = seqs[b * k + beam, 1:].tolist()
                    finished[b].append((score / max(len(hyp) + 1, 1) ** length_penalty, hyp))
                else:
                    new_scores[b, live], origin[b, live], token[b, live] = score, beam, tok
                    live += 1
                if live == k:
                    break
            if len(finished[b]) >= k or live == 0:
                done[b] = True
        if all(done):
            break
        index = (torch.arange(batch, device=device)[:, None] * k + origin).view(-1)
        cache.reorder(index)
        seqs = torch.cat([seqs.index_select(0, index), token.view(-1, 1)], dim=1)
        scores = new_scores

    tokens, capped = [], []
    for b in range(batch):
        if finished[b]:
            tokens.append(max(finished[b], key=lambda item: item[0])[1])
            capped.append(False)
        else:  # nothing ended within max_new_tokens: take the best live beam
            best = int(scores[b].argmax())
            tokens.append([t for t in seqs[b * k + best, 1:].tolist() if t != PAD_ID])
            capped.append(True)
    return Hypotheses(tokens, capped)
