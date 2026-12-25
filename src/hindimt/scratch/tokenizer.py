"""A joint English–Hindi SentencePiece vocabulary for the scratch model.

One unigram model covers both languages, so the source, target and output layers can share a
single embedding matrix. Ids 0–3 are fixed: padding, unknown, begin and end of sentence.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

from hindimt.data import Pair
from hindimt.scratch.model import BOS_ID, EOS_ID, PAD_ID, UNK_ID

DEFAULT_VOCAB_SIZE = 32_000
DEFAULT_SAMPLE = 2_000_000  # sentences (both languages together) used to fit the vocabulary


def train_tokenizer(
    pairs: Sequence[Pair],
    model_path: Path,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    sample: int = DEFAULT_SAMPLE,
    seed: int = 42,
) -> Path:
    """Fit a unigram model on a seeded sample of both sides of ``pairs``; returns its path.

    Writes ``<model_path>`` (the ``.model`` file) and the matching ``.vocab`` next to it.
    """
    import sentencepiece as spm

    sentences = [text for pair in pairs for text in (pair.en, pair.hi)]
    if len(sentences) > sample:
        sentences = random.Random(seed).sample(sentences, sample)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    corpus = model_path.with_suffix(".train.txt")
    corpus.write_bytes(("\n".join(sentences) + "\n").encode("utf-8"))
    try:
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(model_path.with_suffix("")),
            model_type="unigram",
            vocab_size=vocab_size,
            character_coverage=1.0,
            pad_id=PAD_ID,
            unk_id=UNK_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            input_sentence_size=0,  # use every line: the sample above is already seeded
            num_threads=4,
            minloglevel=2,
        )
    finally:
        corpus.unlink(missing_ok=True)
    return model_path.with_suffix(".model")


class Tokenizer:
    """Wraps a trained SentencePiece model: text ↔ token ids (no BOS/EOS added)."""

    def __init__(self, path: str | Path) -> None:
        import sentencepiece as spm

        self.path = Path(path)
        self.sp = spm.SentencePieceProcessor(model_file=str(self.path))
        ids = (self.sp.pad_id(), self.sp.unk_id(), self.sp.bos_id(), self.sp.eos_id())
        if ids != (PAD_ID, UNK_ID, BOS_ID, EOS_ID):
            raise ValueError(f"{path}: special token ids are {ids}, expected 0-3")

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        return self.sp.encode(list(texts))

    def decode(self, ids: Sequence[Sequence[int]]) -> list[str]:
        return [self.sp.decode(list(row)) for row in ids]
