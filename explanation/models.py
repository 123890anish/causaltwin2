"""Re-export ExplanationRecord from the Django explanation app."""

from explanation.models import ExplanationRecord

__all__ = ["ExplanationRecord"]
