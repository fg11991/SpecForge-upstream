"""Dependency-lazy access to the offline SGLang capture backend.

Two implementations exist: the modules beside this file follow the current
upstream sglang API (0.5.18), and ``v0514`` keeps the backend for sglang
0.5.14. The installed sglang version picks one; ``SPECFORGE_SGLANG_BACKEND``
(``v0514`` or ``current``) overrides it.
"""

import os
import re
from importlib import import_module

__all__ = ["OfflineSGLangCaptureBackend", "backend_package"]

_BACKEND_ENV = "SPECFORGE_SGLANG_BACKEND"
# Release 0.5.14 and its local/post builds, not 0.5.140.
_V0514 = re.compile(r"^0\.5\.14(?![0-9])")


def _installed_sglang_version():
    from importlib import metadata

    try:
        return metadata.version("sglang")
    except metadata.PackageNotFoundError:
        return getattr(import_module("sglang"), "__version__", None)


def backend_package(version=None) -> str:
    """Return the package that implements the backend for ``version``."""

    choice = os.environ.get(_BACKEND_ENV)
    if choice:
        if choice == "v0514":
            return f"{__name__}.v0514"
        if choice == "current":
            return __name__
        raise ValueError(f"{_BACKEND_ENV} must be 'v0514' or 'current', got {choice!r}")
    if version is None:
        version = _installed_sglang_version()
    if version is not None and _V0514.match(str(version)):
        return f"{__name__}.v0514"
    return __name__


def __getattr__(name):
    if name != "OfflineSGLangCaptureBackend":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{backend_package()}.capture"), name)
    globals()[name] = value
    return value
