"""Django explanation app bridging root explanation/ into CausalTwin's backend."""

from pathlib import Path

_ROOT_EXPLANATION_DIR = str(Path(__file__).resolve().parent.parent.parent / "explanation")
if _ROOT_EXPLANATION_DIR not in __path__:
    __path__.append(_ROOT_EXPLANATION_DIR)
