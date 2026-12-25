"""``python -m hindimt.scratch``: prepare data, fit the tokenizer, train, upload.

Typical run (the Kaggle notebook does exactly this)::

    python -m hindimt.scratch prep
    python -m hindimt.scratch tokenizer
    python -m hindimt.scratch train --max-hours 11
    python -m hindimt.scratch train --resume          # next session
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import fields
from pathlib import Path

DATA = Path("data")
CLEAN = DATA / "scratch" / "train.clean.jsonl"
MODEL_DIR = Path("models") / "scratch-transformer"
TOKENIZER = MODEL_DIR / "tokenizer.model"


def cmd_prep(args: argparse.Namespace) -> int:
    from hindimt.scratch.prep import prepare

    stats = prepare(args.train, args.out, args.held_out, None if args.no_cases else args.cases)
    print(json.dumps(stats["counts"], indent=2))
    return 0


def cmd_tokenizer(args: argparse.Namespace) -> int:
    from hindimt.data import load_pairs
    from hindimt.scratch.tokenizer import train_tokenizer

    path = train_tokenizer(load_pairs(args.data), args.out, args.vocab_size, args.sample)
    print(f"wrote {path}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from hindimt.scratch.model import PRESETS
    from hindimt.scratch.train import TrainConfig, train

    overrides = {
        f.name: getattr(args, f.name)
        for f in fields(TrainConfig)
        if f.name != "model" and getattr(args, f.name, None) is not None
    }
    cfg = TrainConfig(**overrides, model=PRESETS[args.preset].to_dict())
    summary = train(
        args.data, args.dev, args.tokenizer, args.out, cfg, resume=args.resume, device=args.device
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    from hindimt.scratch.hub import upload

    url = upload(args.model, args.repo, private=args.private)
    print(f"uploaded to {url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hindimt.scratch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prep", help="clean the IITB training pairs")
    p.add_argument("--train", type=Path, default=DATA / "iitb" / "train.jsonl")
    p.add_argument("--out", type=Path, default=CLEAN)
    p.add_argument(
        "--held-out",
        type=Path,
        nargs="*",
        default=[DATA / "iitb" / "test.jsonl", DATA / "iitb" / "validation.jsonl"],
        help="evaluation files whose sentences must not appear in training",
    )
    p.add_argument("--cases", type=Path, default=Path("stress_tests"))
    p.add_argument("--no-cases", action="store_true", help="do not hold out stress sources")
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("tokenizer", help="fit the joint SentencePiece vocabulary")
    p.add_argument("--data", type=Path, default=CLEAN)
    p.add_argument("--out", type=Path, default=TOKENIZER)
    p.add_argument("--vocab-size", type=int, default=32_000)
    p.add_argument("--sample", type=int, default=2_000_000)
    p.set_defaults(func=cmd_tokenizer)

    p = sub.add_parser("train", help="train (or --resume) the model")
    p.add_argument("--data", type=Path, default=CLEAN)
    p.add_argument("--dev", type=Path, default=DATA / "iitb" / "validation.jsonl")
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument("--out", type=Path, default=MODEL_DIR)
    p.add_argument("--preset", choices=("base", "tiny"), default="base")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device")
    for name, kind in (
        ("max_tokens", int),
        ("accumulate", int),
        ("peak_lr", float),
        ("warmup_steps", int),
        ("max_steps", int),
        ("max_hours", float),
        ("eval_every", int),
        ("save_every", int),
        ("log_every", int),
        ("eval_sentences", int),
    ):
        p.add_argument("--" + name.replace("_", "-"), dest=name, type=kind)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("upload", help="upload the best model to the Hugging Face Hub")
    p.add_argument("--model", type=Path, default=MODEL_DIR / "best")
    p.add_argument("--repo", required=True, help="e.g. your-username/hindimt-scratch-transformer")
    p.add_argument("--private", action="store_true")
    p.set_defaults(func=cmd_upload)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
