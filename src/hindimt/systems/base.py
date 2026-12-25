"""The translator interface, a name-based system registry, and an on-disk translation cache.

A translation system is anything with a ``name``, a ``config`` dict (model id, decoding
settings, prompt name; recorded in every results file and hashed into cache keys) and a
``translate(texts) -> list[str]`` method. Systems register a factory under a name; heavy
imports belong inside the factory so that listing systems never loads torch.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

log = logging.getLogger(__name__)

# Modules that register built-in systems when imported. They must stay cheap to import.
BUILTIN_SYSTEM_MODULES = (
    "hindimt.systems.echo",
    "hindimt.systems.nllb",
    "hindimt.systems.hf_llm",
    "hindimt.systems.indictrans2",
    "hindimt.systems.scratch",
)


@runtime_checkable
class Translator(Protocol):
    name: str
    config: dict[str, Any]

    def translate(self, texts: Sequence[str]) -> list[str]: ...


@dataclass(frozen=True)
class SystemSpec:
    name: str
    factory: Callable[..., Translator]
    description: str


_REGISTRY: dict[str, SystemSpec] = {}
_builtins_loaded = False


def register(name: str, description: str = "") -> Callable[[Callable[..., Translator]], Any]:
    """Decorator that registers a translator class or factory function under ``name``."""

    def decorator(factory: Callable[..., Translator]) -> Callable[..., Translator]:
        if name in _REGISTRY:
            raise ValueError(f"system {name!r} is already registered")
        doc = description or (inspect.getdoc(factory) or "").split("\n", 1)[0]
        _REGISTRY[name] = SystemSpec(name, factory, doc)
        return factory

    return decorator


def _load_builtin_systems() -> None:
    global _builtins_loaded
    if not _builtins_loaded:
        for module in BUILTIN_SYSTEM_MODULES:
            importlib.import_module(module)
        _builtins_loaded = True


def available_systems() -> list[SystemSpec]:
    _load_builtin_systems()
    return sorted(_REGISTRY.values(), key=lambda spec: spec.name)


def get_system(name: str, **options: Any) -> Translator:
    """Build the system registered as ``name``, passing ``options`` to its factory."""
    _load_builtin_systems()
    try:
        spec = _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown system {name!r} (available: {known})") from None
    params = inspect.signature(spec.factory).parameters
    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    unsupported = [key for key in options if key not in params and not takes_kwargs]
    if unsupported:
        raise ValueError(f"system {name!r} does not accept option(s): {', '.join(unsupported)}")
    return spec.factory(**options)


def config_id(config: dict[str, Any]) -> str:
    """Stable short hash of a system config (independent of key order)."""
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def num_parameters(system: Translator) -> int | None:
    """Model size if the system reports it (``num_parameters`` attribute), unwrapping wrappers."""
    while True:
        if getattr(system, "num_parameters", None) is not None:
            return int(system.num_parameters)
        inner = getattr(system, "inner", None)
        if inner is None:
            return None
        system = inner


def run_stats(system: Translator) -> dict[str, Any]:
    """Counters a system reports about its own run (via a ``stats()`` method), if any."""
    while system is not None:
        stats = getattr(system, "stats", None)
        if callable(stats):
            return dict(stats())
        system = getattr(system, "inner", None)
    return {}


def translate_all(
    translator: Translator, texts: Sequence[str], batch_size: int = 16, what: str = "sentences"
) -> list[str]:
    """Translate ``texts`` in batches and return the outputs in input order.

    Batches are formed from length-sorted inputs, so that sentences of similar length are
    padded together: neural systems then waste far less compute on padding. Each output is
    still placed back at its input's position.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs = [""] * len(texts)
    done = 0
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = [texts[i] for i in indices]
        translated = translator.translate(batch)
        if len(translated) != len(batch):
            raise RuntimeError(
                f"{translator.name} returned {len(translated)} outputs for {len(batch)} inputs"
            )
        for i, output in zip(indices, translated, strict=True):
            outputs[i] = output
        done += len(batch)
        log.info("%s: translated %d/%d %s", translator.name, done, len(texts), what)
    return outputs


class TimedTranslator:
    """Measures wall-clock time spent inside the wrapped system's ``translate`` calls.

    Wrap the model *inside* the cache (``CachedTranslator(TimedTranslator(model))``) so that
    only real model calls are timed and cache hits do not inflate the throughput.
    """

    def __init__(self, inner: Translator) -> None:
        self.inner = inner
        self.name = inner.name
        self.config = inner.config
        self.seconds = 0.0
        self.sentences = 0

    def translate(self, texts: Sequence[str]) -> list[str]:
        started = time.perf_counter()
        outputs = self.inner.translate(texts)
        self.seconds += time.perf_counter() - started
        self.sentences += len(texts)
        return outputs

    def timing(self) -> dict[str, Any]:
        rate = self.sentences / self.seconds if self.seconds > 0 else None
        return {
            "translated_sentences": self.sentences,
            "translation_seconds": round(self.seconds, 3),
            "sentences_per_second": round(rate, 2) if rate is not None else None,
        }


class CachedTranslator:
    """Wraps a translator with an append-only JSONL cache.

    Each line stores one source and its output, keyed by a hash of (config id, source). The
    cache file is named after the system and its config id, so changing the model, decoding
    settings or prompt starts a new cache instead of returning stale outputs.
    """

    def __init__(self, inner: Translator, cache_dir: str | Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.config = inner.config
        self._config_id = config_id(inner.config)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", inner.name)
        self.path = Path(cache_dir) / f"{safe_name}-{self._config_id}.jsonl"
        self.hits = 0
        self.misses = 0
        self._cache = self._load()

    def _key(self, source: str) -> str:
        return hashlib.sha256(f"{self._config_id}\x00{source}".encode()).hexdigest()

    def _load(self) -> dict[str, str]:
        cache: dict[str, str] = {}
        if not self.path.exists():
            return cache
        with self.path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                try:
                    record = json.loads(line)
                    cache[record["key"]] = record["output"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    log.warning("skipping malformed cache line %s:%d", self.path, lineno)
        return cache

    def translate(self, texts: Sequence[str]) -> list[str]:
        keys = [self._key(text) for text in texts]
        todo = list(
            dict.fromkeys(t for t, k in zip(texts, keys, strict=True) if k not in self._cache)
        )
        self.hits += len(texts) - sum(k not in self._cache for k in keys)
        self.misses += len(todo)
        if todo:
            outputs = self.inner.translate(todo)
            if len(outputs) != len(todo):
                raise RuntimeError(
                    f"{self.name} returned {len(outputs)} outputs for {len(todo)} inputs"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                for source, output in zip(todo, outputs, strict=True):
                    key = self._key(source)
                    self._cache[key] = output
                    record = {"key": key, "source": source, "output": output}
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return [self._cache[key] for key in keys]
