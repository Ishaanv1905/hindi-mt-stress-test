"""The hand-written Transformer and its decoders: shapes, masks, caching, and that it learns."""

import pytest

torch = pytest.importorskip("torch")

from hindimt.scratch.decode import beam_search, greedy  # noqa: E402
from hindimt.scratch.model import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    PAD_ID,
    PRESETS,
    DecoderCache,
    ModelConfig,
    Transformer,
)

SMALL = ModelConfig(
    vocab_size=24,
    d_model=32,
    n_heads=4,
    n_encoder_layers=2,
    n_decoder_layers=2,
    d_ff=64,
    dropout=0.0,
)


def small_model(seed=0, cfg=SMALL):
    torch.manual_seed(seed)
    return Transformer(cfg).eval()


def test_base_model_has_about_60m_parameters():
    cfg = PRESETS["base"]
    d, ff, v = cfg.d_model, cfg.d_ff, cfg.vocab_size
    attn = 4 * (d * d + d)
    ffn = d * ff + ff + ff * d + d
    norm = 2 * d
    expected = (
        v * d  # one shared embedding matrix (also the output projection)
        + cfg.n_encoder_layers * (attn + ffn + 2 * norm)
        + cfg.n_decoder_layers * (2 * attn + ffn + 3 * norm)
        + 2 * norm  # final encoder and decoder norms
    )
    assert Transformer(cfg).num_parameters() == expected == 60_524_544


def test_config_round_trip_and_validation():
    assert ModelConfig.from_dict({**SMALL.to_dict(), "unknown": 1}) == SMALL
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)


def test_output_shape():
    model = small_model()
    src = torch.randint(4, 24, (3, 7))
    tgt = torch.randint(4, 24, (3, 5))
    assert model(src, tgt).shape == (3, 5, 24)


def test_fused_attention_matches_the_hand_written_one():
    model = small_model()
    src = torch.tensor([[5, 6, 7, EOS_ID, PAD_ID], [8, 9, 10, 11, EOS_ID]])
    tgt = torch.tensor([[BOS_ID, 5, 6], [BOS_ID, 7, 8]])
    fused = model(src, tgt)
    model.set_fused_attention(False)
    manual = model(src, tgt)
    assert torch.allclose(fused, manual, atol=1e-5)


def test_decoder_cannot_see_future_tokens():
    model = small_model()
    src = torch.tensor([[5, 6, 7, EOS_ID]])
    a = model(src, torch.tensor([[BOS_ID, 5, 6, 7]]))
    b = model(src, torch.tensor([[BOS_ID, 5, 9, 9]]))
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-6)  # positions before the change agree
    assert not torch.allclose(a[:, 2:], b[:, 2:])


def test_source_padding_is_ignored():
    model = small_model()
    tgt = torch.tensor([[BOS_ID, 5, 6]])
    short = model(torch.tensor([[5, 6, EOS_ID]]), tgt)
    padded = model(torch.tensor([[5, 6, EOS_ID, PAD_ID, PAD_ID]]), tgt)
    assert torch.allclose(short, padded, atol=1e-6)


def test_cached_step_by_step_decoding_matches_full_decoding():
    model = small_model()
    src = torch.tensor([[5, 6, 7, EOS_ID], [8, 9, EOS_ID, PAD_ID]])
    tgt = torch.tensor([[BOS_ID, 5, 6, 7], [BOS_ID, 9, 8, 7]])
    memory, mask = model.encode(src)
    full = model.decode(tgt, memory, mask)
    cache = DecoderCache()
    steps = [model.decode(tgt[:, i : i + 1], memory, mask, cache) for i in range(tgt.size(1))]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


def test_too_long_input_is_an_error():
    model = small_model(cfg=ModelConfig(**{**SMALL.to_dict(), "max_positions": 4}))
    with pytest.raises(ValueError, match="max_positions"):
        model(torch.randint(4, 24, (1, 5)), torch.tensor([[BOS_ID]]))


# --- learning: a tiny model must master a toy task in a few hundred steps on CPU -------------


def reversal_batch(generator, size=64):
    """Random token sequences (ids 4–23, length 2–6); the target is the sequence reversed."""
    lengths = torch.randint(2, 7, (size,), generator=generator)
    width = int(lengths.max())
    src = torch.full((size, width + 1), PAD_ID)
    tgt_in = torch.full((size, width + 1), PAD_ID)
    tgt_out = torch.full((size, width + 1), PAD_ID)
    for i, n in enumerate(lengths.tolist()):
        seq = torch.randint(4, 24, (n,), generator=generator)
        rev = seq.flip(0)
        src[i, :n], src[i, n] = seq, EOS_ID
        tgt_in[i, 0], tgt_in[i, 1 : n + 1] = BOS_ID, rev
        tgt_out[i, :n], tgt_out[i, n] = rev, EOS_ID
    return src, tgt_in, tgt_out


@pytest.fixture(scope="module")
def trained_reverser():
    torch.manual_seed(0)
    model = Transformer(SMALL)
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-3)
    generator = torch.Generator().manual_seed(0)
    model.train()
    for _ in range(300):
        src, tgt_in, tgt_out = reversal_batch(generator)
        logits = model(src, tgt_in)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, SMALL.vocab_size), tgt_out.view(-1), ignore_index=PAD_ID
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def eval_src():
    seqs = [[5, 9, 13], [20, 4, 7, 11, 16], [8, 8, 19, 6]]
    src = torch.full((len(seqs), 6), PAD_ID)
    for i, seq in enumerate(seqs):
        src[i, : len(seq)] = torch.tensor(seq)
        src[i, len(seq)] = EOS_ID
    return seqs, src


def test_model_learns_to_reverse_sequences(trained_reverser):
    seqs, src = eval_src()
    hyps = greedy(trained_reverser, src, max_new_tokens=10)
    assert hyps.tokens == [seq[::-1] for seq in seqs]
    assert hyps.capped == [False, False, False]


def test_beam_search_with_one_beam_is_greedy(trained_reverser):
    _, src = eval_src()
    assert (
        beam_search(trained_reverser, src, 10, num_beams=1).tokens
        == greedy(trained_reverser, src, 10).tokens
    )


def test_beam_search_finds_the_answer_too(trained_reverser):
    seqs, src = eval_src()
    hyps = beam_search(trained_reverser, src, 10, num_beams=4)
    assert hyps.tokens == [seq[::-1] for seq in seqs]


def test_sampling_is_reproducible_with_a_seed():
    model = small_model()
    _, src = eval_src()
    a = greedy(model, src, 8, temperature=1.0, generator=torch.Generator().manual_seed(1))
    b = greedy(model, src, 8, temperature=1.0, generator=torch.Generator().manual_seed(1))
    assert a.tokens == b.tokens


def test_untrained_model_hits_the_cap():
    model = small_model()
    _, src = eval_src()
    hyps = greedy(model, src, max_new_tokens=3)
    assert all(len(t) <= 3 for t in hyps.tokens)
    assert any(hyps.capped)
