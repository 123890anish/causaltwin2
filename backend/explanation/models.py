"""Immutable ExplanationRecord model storing auditable explanation reports."""

from __future__ import annotations

from django.conf import settings
from django.db import models


class ExplanationRecord(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="explanation_records",
        null=True,
        blank=True,
    )
    decision_id = models.CharField(max_length=64, unique=True, db_index=True)
    status = models.CharField(max_length=32)
    report = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
