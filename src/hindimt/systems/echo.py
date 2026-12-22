"""Trivial systems: ``echo`` (a floor every check should catch) and a lookup table for tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from hindimt.systems.base import register


@register("echo")
class EchoTranslator:
    """Returns the English source unchanged; a floor that the stress suite should fail."""

    name = "echo"

    def __init__(self) -> None:
        self.config: dict[str, Any] = {"system": "echo"}

    def translate(self, texts: Sequence[str]) -> list[str]:
        return list(texts)


class TableTranslator:
    """Looks translations up in a dict. Used by tests and to replay saved outputs."""

    def __init__(
        self, table: Mapping[str, str], name: str = "table", missing: str | None = None
    ) -> None:
        self.table = dict(table)
        self.name = name
        self.missing = missing
        digest = hashlib.sha256(
            json.dumps(sorted(self.table.items()), ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        self.config: dict[str, Any] = {"system": name, "table": digest}

    def translate(self, texts: Sequence[str]) -> list[str]:
        if self.missing is None:
            missing = [t for t in texts if t not in self.table]
            if missing:
                raise KeyError(f"no translation for {missing[0]!r}")
        return [self.table.get(t, self.missing or "") for t in texts]
