import warnings

from .config import CONFIG


def suppress_warnings(state: bool = True):
    """Globally suppress all user warnings in the module."""
    global _suppress_warnings
    _suppress_warnings = state


def warn(message: str, category: type[Warning] | None = None, stacklevel: int = 2):
    if not CONFIG["supress_warnings"]:
        warnings.warn(message, category=category, stacklevel=stacklevel)
