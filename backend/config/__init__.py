"""Django project config package.

Extends __path__ with the repository root's config/ directory so shared
observability (config.logging) resolves cleanly alongside Django's config.
"""

from pathlib import Path

_ROOT_CONFIG_DIR = str(Path(__file__).resolve().parent.parent.parent / "config")
if _ROOT_CONFIG_DIR not in __path__:
    __path__.append(_ROOT_CONFIG_DIR)
