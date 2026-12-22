"""Behavioural stress tests and benchmarks for English→Hindi machine translation.

Importing the package stays cheap: heavy libraries (torch, transformers) are only imported
inside the constructors of the translation systems that need them.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hindimt")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
