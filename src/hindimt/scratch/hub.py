"""Upload the trained scratch model to the Hugging Face Hub, with a generated model card.

The card states only what ``config.json`` records about the run. The weights are trained on the
IIT Bombay corpus (CC BY-NC 4.0), so they are released under the same non-commercial licence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LICENSE = "cc-by-nc-4.0"
REPO_URL = "https://github.com/Ishaanv1905/hindi-mt-stress-test"


def model_card(config: dict[str, Any]) -> str:
    model = config["model"]
    training = config.get("training", {})
    lines = [
        "---",
        f"license: {LICENSE}",
        "language: [en, hi]",
        "pipeline_tag: translation",
        "tags: [translation, transformer, from-scratch, english-hindi]",
        "datasets: [cfilt/iitb-english-hindi]",
        "---",
        "",
        "# English→Hindi Transformer trained from scratch",
        "",
        "An encoder–decoder Transformer written from scratch in PyTorch (attention, masking and "
        "layers implemented by hand) and trained only on the IIT Bombay English–Hindi corpus. "
        f"Code, training notebook and evaluation: <{REPO_URL}>.",
        "",
        "## Model",
        "",
        f"- Parameters: {config.get('num_parameters', 0):,}",
        f"- Layers: {model['n_encoder_layers']} encoder + {model['n_decoder_layers']} decoder, "
        f"d_model {model['d_model']}, {model['n_heads']} heads, feed-forward {model['d_ff']}",
        f"- Vocabulary: {model['vocab_size']:,} joint SentencePiece unigram pieces "
        "(`tokenizer.model`), shared input/output embeddings, pre-norm layers",
        "",
        "## Training",
        "",
        f"- Data: {config.get('train_pairs', 0):,} cleaned IITB training pairs; pairs overlapping "
        "the IITB test/validation sets or the stress-test sources were removed",
        f"- Steps: {config.get('step', 0):,}; training time: {config.get('train_hours', 0):.1f} h",
        f"- Batch: ~{training.get('max_tokens', 0) * training.get('accumulate', 1):,} tokens per "
        f"update; peak learning rate {training.get('peak_lr')}, "
        f"{training.get('warmup_steps')} warmup steps; label smoothing "
        f"{training.get('label_smoothing')}",
        "",
        "## Validation (IITB validation set, greedy decoding, at the saved step)",
        "",
        f"- chrF: {config.get('val_chrf', float('nan')):.2f}",
        f"- BLEU: {config.get('val_bleu', float('nan')):.2f}",
        "",
        "Test-set results and behavioural stress tests are in the repository README.",
        "",
        "## Usage",
        "",
        "```bash",
        f'pip install "hindimt[models] @ git+{REPO_URL}"',
        'hindimt translate -s scratch-transformer -o source=<this-repo-id> "How are you?"',
        "```",
        "",
        "## Licence",
        "",
        "CC BY-NC 4.0, inherited from the training data (IIT Bombay English–Hindi corpus). "
        "Non-commercial use only.",
        "",
    ]
    return "\n".join(lines)


def upload(model_dir: Path, repo: str, private: bool = False) -> str:
    from huggingface_hub import HfApi

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    (model_dir / "README.md").write_bytes(model_card(config).encode("utf-8"))
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo,
        commit_message=f"Upload model at step {config.get('step')}",
    )
    return f"https://huggingface.co/{repo}"
