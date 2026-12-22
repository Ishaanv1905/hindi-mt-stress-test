"""Translation systems and the registry that names them."""

from hindimt.systems.base import (
    CachedTranslator,
    SystemSpec,
    Translator,
    available_systems,
    config_id,
    get_system,
    register,
)

__all__ = [
    "CachedTranslator",
    "SystemSpec",
    "Translator",
    "available_systems",
    "config_id",
    "get_system",
    "register",
]
