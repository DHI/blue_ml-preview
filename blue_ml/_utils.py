from .config import CONFIG
import warnings


def suppress_warnings(state: bool = True):
    """Globally suppress all user warnings in the module."""
    global _suppress_warnings
    _suppress_warnings = state


def warn(message, category=UserWarning, stacklevel=2):
    if not CONFIG["supress_warnings"]:
        warnings.warn(message, category=category, stacklevel=stacklevel)
