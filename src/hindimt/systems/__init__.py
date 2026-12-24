"""Translation systems and the registry that names them."""

from hindimt.systems.base import (
    CachedTranslator,
    SystemSpec,
    TimedTranslator,
    Translator,
    available_systems,
    config_id,
    get_system,
    num_parameters,
    register,
    translate_all,
)

__all__ = [
    "CachedTranslator",
    "SystemSpec",
    "TimedTranslator",
    "Translator",
    "available_systems",
    "config_id",
    "get_system",
    "num_parameters",
    "register",
    "translate_all",
]
