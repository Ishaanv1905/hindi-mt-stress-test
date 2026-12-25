"""A Transformer translation model written from scratch and trained on the IITB corpus.

* :mod:`~hindimt.scratch.prep`: clean the training pairs and keep test sentences out of them.
* :mod:`~hindimt.scratch.tokenizer`: a joint English–Hindi SentencePiece vocabulary.
* :mod:`~hindimt.scratch.model`: the encoder–decoder model, attention and masks included.
* :mod:`~hindimt.scratch.decode`: greedy, beam-search and sampling decoders with a KV cache.
* :mod:`~hindimt.scratch.train`: the training loop (resumable, mixed precision, validation).

``python -m hindimt.scratch --help`` lists the commands that run each step. The trained model
is evaluated like every other system, as ``scratch-transformer``.
"""
