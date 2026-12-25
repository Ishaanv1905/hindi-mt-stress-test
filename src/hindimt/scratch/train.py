"""Train the scratch Transformer: token-budget batches, mixed precision, resumable checkpoints.

Layout of the output directory::

    <out>/tokens.npz          training pairs as token ids (built once, reused on resume)
    <out>/checkpoint.pt       latest full state (model, optimiser, scaler, data position)
    <out>/train_log.jsonl     one line per log interval and per validation
    <out>/best/               best model so far by validation chrF:
        model.safetensors, config.json, tokenizer.model

Training stops at ``max_steps`` or when ``max_hours`` of training time have been used in
this session, always after saving a checkpoint, so a Kaggle session (12 h limit) can end
cleanly and the next one continues with ``--resume``.
"""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hindimt.data import Pair, load_pairs
from hindimt.scratch.decode import greedy
from hindimt.scratch.model import BOS_ID, EOS_ID, PAD_ID, PRESETS, ModelConfig, Transformer
from hindimt.scratch.tokenizer import Tokenizer

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    max_tokens: int = 12_000  # per batch, counting padding, on the longer side
    accumulate: int = 2  # batches per optimiser step (~24k tokens per update)
    peak_lr: float = 7e-4
    warmup_steps: int = 4000
    label_smoothing: float = 0.1
    weight_decay: float = 0.0
    clip_norm: float = 1.0
    max_len: int = 128  # longer training pairs (in tokens) are skipped
    max_steps: int = 200_000
    max_hours: float = 11.0  # training time per session
    eval_every: int = 2000
    save_every: int = 1000
    log_every: int = 100
    eval_sentences: int | None = None  # None = the whole validation set
    eval_max_new_tokens: int = 192
    seed: int = 42
    model: dict[str, Any] = field(default_factory=lambda: PRESETS["base"].to_dict())


# --- data ------------------------------------------------------------------------------------


class TokenPairs:
    """Token ids of every pair, stored as two flat uint16 arrays with offsets."""

    def __init__(self, src: np.ndarray, src_off: np.ndarray, tgt: np.ndarray, tgt_off: np.ndarray):
        self.src, self.src_off, self.tgt, self.tgt_off = src, src_off, tgt, tgt_off

    def __len__(self) -> int:
        return len(self.src_off) - 1

    def src_lengths(self) -> np.ndarray:
        return np.diff(self.src_off)

    def tgt_lengths(self) -> np.ndarray:
        return np.diff(self.tgt_off)

    def pair(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.src[self.src_off[i] : self.src_off[i + 1]],
            self.tgt[self.tgt_off[i] : self.tgt_off[i + 1]],
        )

    @classmethod
    def build(cls, pairs: Sequence[Pair], tokenizer: Tokenizer, chunk: int = 100_000):
        if tokenizer.vocab_size > np.iinfo(np.uint16).max:
            raise ValueError("vocabulary too large for uint16 storage")
        parts: dict[str, list[np.ndarray]] = {"src": [], "tgt": []}
        lengths: dict[str, list[np.ndarray]] = {"src": [], "tgt": []}
        for start in range(0, len(pairs), chunk):
            batch = pairs[start : start + chunk]
            for side, texts in (("src", [p.en for p in batch]), ("tgt", [p.hi for p in batch])):
                ids = tokenizer.encode(texts)
                lengths[side].append(np.fromiter(map(len, ids), dtype=np.int64, count=len(ids)))
                parts[side].append(np.fromiter((t for row in ids for t in row), dtype=np.uint16))
            log.info("tokenised %d/%d pairs", min(start + chunk, len(pairs)), len(pairs))

        def offsets(side: str) -> np.ndarray:
            return np.concatenate([[0], np.cumsum(np.concatenate(lengths[side]))])

        return cls(
            np.concatenate(parts["src"]),
            offsets("src"),
            np.concatenate(parts["tgt"]),
            offsets("tgt"),
        )

    def save(self, path: Path) -> None:
        np.savez(path, src=self.src, src_off=self.src_off, tgt=self.tgt, tgt_off=self.tgt_off)

    @classmethod
    def load(cls, path: Path) -> TokenPairs:
        data = np.load(path)
        return cls(data["src"], data["src_off"], data["tgt"], data["tgt_off"])


def make_batches(
    src_len: np.ndarray, tgt_len: np.ndarray, max_tokens: int, max_len: int, seed: int
) -> list[np.ndarray]:
    """Group pair indices into batches of similar length within a token budget.

    Pairs are shuffled, sorted by length inside large chunks (so batches need little padding
    but still mix the corpus), packed until ``batch size × longest sequence`` would exceed
    ``max_tokens``, and the batches shuffled again. Same seed, same batches.
    """
    rng = np.random.default_rng(seed)
    # +1 for EOS on the source and BOS/EOS on the target side.
    longest = np.maximum(src_len + 1, tgt_len + 1)
    keep = np.flatnonzero((src_len > 0) & (tgt_len > 0) & (src_len < max_len) & (tgt_len < max_len))
    order = rng.permutation(keep)
    batches: list[np.ndarray] = []
    chunk = max(1, 100 * max_tokens // 32)
    for start in range(0, len(order), chunk):
        part = order[start : start + chunk]
        part = part[np.argsort(longest[part], kind="stable")]
        current: list[int] = []
        width = 0
        for idx in part.tolist():
            new_width = max(width, int(longest[idx]))
            if current and new_width * (len(current) + 1) > max_tokens:
                batches.append(np.array(current))
                current, new_width = [], int(longest[idx])
            current.append(idx)
            width = new_width
        if current:
            batches.append(np.array(current))
    rng.shuffle(batches)
    return batches


def collate(
    data: TokenPairs, indices: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(src, tgt_in, tgt_out): source + EOS; BOS + target; target + EOS; padded with PAD."""
    srcs, tgts = zip(*(data.pair(int(i)) for i in indices), strict=True)
    src = torch.full((len(srcs), max(map(len, srcs)) + 1), PAD_ID, dtype=torch.long)
    tgt_in = torch.full((len(tgts), max(map(len, tgts)) + 1), PAD_ID, dtype=torch.long)
    tgt_out = tgt_in.clone()
    for row, (s, t) in enumerate(zip(srcs, tgts, strict=True)):
        s_ids, t_ids = torch.from_numpy(s.astype(np.int64)), torch.from_numpy(t.astype(np.int64))
        src[row, : len(s)] = s_ids
        src[row, len(s)] = EOS_ID
        tgt_in[row, 0] = BOS_ID
        tgt_in[row, 1 : len(t) + 1] = t_ids
        tgt_out[row, : len(t)] = t_ids
        tgt_out[row, len(t)] = EOS_ID
    return src, tgt_in, tgt_out


# --- schedule, loss, evaluation --------------------------------------------------------------


def learning_rate(step: int, peak: float, warmup: int) -> float:
    """Linear warmup to ``peak``, then decay with the inverse square root of the step."""
    step = max(step, 1)
    return peak * min(step / warmup, math.sqrt(warmup / step))


def loss_fn(logits: torch.Tensor, target: torch.Tensor, smoothing: float) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().view(-1, logits.size(-1)),
        target.view(-1),
        ignore_index=PAD_ID,
        label_smoothing=smoothing,
    )


def translate(
    model: Transformer,
    tokenizer: Tokenizer,
    texts: Sequence[str],
    *,
    device: str,
    max_new_tokens: int,
    batch_size: int = 64,
    max_src_tokens: int = 256,
) -> list[str]:
    """Greedy translations of ``texts`` (used for validation during training)."""
    model.eval()
    encoded = [[*ids[:max_src_tokens], EOS_ID] for ids in tokenizer.encode(texts)]
    order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
    outputs = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(encoded[i]) for i in idx)
        src = torch.full((len(idx), width), PAD_ID, dtype=torch.long)
        for row, i in enumerate(idx):
            src[row, : len(encoded[i])] = torch.tensor(encoded[i])
        hyps = greedy(model, src.to(device), max_new_tokens)
        for i, text in zip(idx, tokenizer.decode(hyps.tokens), strict=True):
            outputs[i] = text
    return outputs


def validate(
    model: Transformer,
    tokenizer: Tokenizer,
    dev: Sequence[Pair],
    dev_tokens: TokenPairs,
    cfg: TrainConfig,
    device: str,
) -> dict[str, float]:
    from hindimt.metrics import corpus_scores

    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for batch in make_batches(
            dev_tokens.src_lengths(), dev_tokens.tgt_lengths(), cfg.max_tokens, 10**9, cfg.seed
        ):
            src, tgt_in, tgt_out = (t.to(device) for t in collate(dev_tokens, batch))
            with torch.autocast(device_type=device.split(":")[0], enabled=device != "cpu"):
                logits = model(src, tgt_in)
            n = int((tgt_out != PAD_ID).sum())
            total += float(
                F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    tgt_out.view(-1),
                    ignore_index=PAD_ID,
                    reduction="sum",
                )
            )
            count += n
    with torch.autocast(device_type=device.split(":")[0], enabled=device != "cpu"):
        hyps = translate(
            model,
            tokenizer,
            [p.en for p in dev],
            device=device,
            max_new_tokens=cfg.eval_max_new_tokens,
        )
    scores = corpus_scores(hyps, [p.hi for p in dev])
    model.train()
    return {
        "val_loss": total / max(count, 1),
        "val_chrf": scores["chrf"],
        "val_bleu": scores["bleu"],
    }


# --- checkpoints and export ------------------------------------------------------------------


def export_model(model: Transformer, tokenizer_path: Path, out_dir: Path, info: dict[str, Any]):
    """Write the inference files: weights, config (model + training info) and tokenizer."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out_dir / "model.safetensors"))
    config = {"model": model.cfg.to_dict(), **info}
    (out_dir / "config.json").write_bytes((json.dumps(config, indent=2) + "\n").encode("utf-8"))
    if tokenizer_path.resolve() != (out_dir / "tokenizer.model").resolve():
        shutil.copyfile(tokenizer_path, out_dir / "tokenizer.model")


def load_exported(path: Path, device: str = "cpu") -> tuple[Transformer, Tokenizer, dict[str, Any]]:
    from safetensors.torch import load_file

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    model = Transformer(ModelConfig.from_dict(config["model"]))
    model.load_state_dict(load_file(str(path / "model.safetensors"), device="cpu"))
    return model.to(device).eval(), Tokenizer(path / "tokenizer.model"), config


def _log(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record) + "\n")
    log.info("%s", record)


# --- the loop --------------------------------------------------------------------------------


def _epoch_batches(data: TokenPairs, cfg: TrainConfig, epoch: int) -> list[np.ndarray]:
    return make_batches(
        data.src_lengths(), data.tgt_lengths(), cfg.max_tokens, cfg.max_len, cfg.seed + epoch
    )


def _batch_stream(
    data: TokenPairs, cfg: TrainConfig, epoch: int, position: int
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yields (epoch, position after this batch, batch) forever, starting mid-epoch."""
    while True:
        batches = _epoch_batches(data, cfg, epoch)
        for pos in range(position, len(batches)):
            yield epoch, pos + 1, batches[pos]
        epoch, position = epoch + 1, 0


def train(
    train_file: Path,
    dev_file: Path,
    tokenizer_path: Path,
    out_dir: Path,
    cfg: TrainConfig,
    *,
    resume: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Run (or continue) training; returns a summary of this session."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, ckpt_path = out_dir / "train_log.jsonl", out_dir / "checkpoint.pt"
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    tokenizer = Tokenizer(tokenizer_path)
    tokens_path = out_dir / "tokens.npz"
    if tokens_path.exists():
        data = TokenPairs.load(tokens_path)
    else:
        data = TokenPairs.build(load_pairs(train_file), tokenizer)
        data.save(tokens_path)
    dev = load_pairs(dev_file)[: cfg.eval_sentences]
    dev_tokens = TokenPairs.build(dev, tokenizer)

    model_cfg = ModelConfig.from_dict({**cfg.model, "vocab_size": tokenizer.vocab_size})
    model = Transformer(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.peak_lr,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=cfg.weight_decay,
    )
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    state = {"step": 0, "epoch": 0, "position": 0, "best_chrf": -1.0, "train_hours": 0.0}

    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        state = ckpt["state"]
        torch.set_rng_state(ckpt["rng"]["torch"])
        if use_amp and ckpt["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state(ckpt["rng"]["cuda"])
        log.info("resumed at step %d (epoch %d)", state["step"], state["epoch"])
    elif ckpt_path.exists():
        raise FileExistsError(f"{ckpt_path} exists: pass resume=True to continue it")

    info = {
        "training": asdict(cfg),
        "train_file": str(train_file),
        "train_pairs": len(data),
        "dev_file": str(dev_file),
        "num_parameters": model.num_parameters(),
    }

    def save_checkpoint() -> None:
        rng = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if use_amp else None,
        }
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "state": state,
                "rng": rng,
                "config": asdict(cfg),
            },
            tmp,
        )
        tmp.replace(ckpt_path)

    model.train()
    session_start = time.time()
    hours_before = state["train_hours"]
    # Running sums stay on the device: reading them every batch would stall the GPU.
    window_loss = torch.zeros((), device=device)
    window_tokens = torch.zeros((), device=device)
    window_start = time.time()
    stream = _batch_stream(data, cfg, state["epoch"], state["position"])
    stop_reason = "max_steps"

    while state["step"] < cfg.max_steps:
        for group in range(cfg.accumulate):
            epoch, position, batch = next(stream)
            src, tgt_in, tgt_out = (t.to(device, non_blocking=True) for t in collate(data, batch))
            with torch.autocast(device_type=device.split(":")[0], enabled=use_amp):
                logits = model(src, tgt_in)
            loss = loss_fn(logits, tgt_out, cfg.label_smoothing)
            scaler.scale(loss / cfg.accumulate).backward()
            n_tokens = (tgt_out != PAD_ID).sum()
            window_loss += loss.detach().float() * n_tokens
            window_tokens += n_tokens
            if group == cfg.accumulate - 1:
                state["epoch"], state["position"] = epoch, position

        state["step"] += 1
        lr = learning_rate(state["step"], cfg.peak_lr, cfg.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        state["train_hours"] = hours_before + (time.time() - session_start) / 3600
        step = state["step"]

        if step % cfg.log_every == 0:
            elapsed = time.time() - window_start
            _log(
                log_path,
                {
                    "step": step,
                    "epoch": state["epoch"],
                    "lr": lr,
                    "train_loss": float(window_loss) / max(float(window_tokens), 1.0),
                    "target_tokens_per_s": float(window_tokens) / max(elapsed, 1e-9),
                    "train_hours": round(state["train_hours"], 4),
                },
            )
            window_loss.zero_()
            window_tokens.zero_()
            window_start = time.time()

        if step % cfg.eval_every == 0:
            scores = validate(model, tokenizer, dev, dev_tokens, cfg, device)
            improved = scores["val_chrf"] > state["best_chrf"]
            if improved:
                state["best_chrf"] = scores["val_chrf"]
                export_model(
                    model,
                    tokenizer_path,
                    out_dir / "best",
                    {**info, "step": step, **scores, "train_hours": state["train_hours"]},
                )
            _log(log_path, {"step": step, **scores, "best": improved})

        out_of_time = (time.time() - session_start) / 3600 >= cfg.max_hours
        if step % cfg.save_every == 0 or out_of_time:
            save_checkpoint()
        if out_of_time:
            stop_reason = "max_hours"
            break

    save_checkpoint()
    if not (out_dir / "best").exists():  # never validated (very short run): export as is
        scores = validate(model, tokenizer, dev, dev_tokens, cfg, device)
        export_model(
            model,
            tokenizer_path,
            out_dir / "best",
            {**info, "step": state["step"], **scores, "train_hours": state["train_hours"]},
        )
    summary = {
        "stopped": stop_reason,
        **state,
        "session_hours": (time.time() - session_start) / 3600,
    }
    _log(log_path, {"event": "session_end", **summary})
    return summary
