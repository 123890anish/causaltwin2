"""RankingRecord model linked to ForecastRecord for closed-loop ranker training."""

from __future__ import annotations

from django.conf import settings
from django.db import models


class RankingRecord(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="ranking_records",
        null=True,
        blank=True,
    )
    forecast_record = models.ForeignKey(
        "forecasting.ForecastRecord",
        on_delete=models.CASCADE,
        related_name="ranking_records",
        null=True,
        blank=True,
    )
    service = models.CharField(max_length=64, db_index=True)
    model_version = models.CharField(max_length=128)
    candidates_json = models.JSONField(default=list)
    features_json = models.JSONField(default=list)
    scores_json = models.JSONField(default=list)
    rejected_json = models.JSONField(default=list)
    selected_action = models.CharField(max_length=64, null=True, blank=True)
    measured_before_json = models.JSONField(null=True, blank=True)
    measured_after_json = models.JSONField(null=True, blank=True)
    realized_utility_score = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]


class ExecutedActionRecord(models.Model):
    """Authoritative record of an approved, actually executed remediation action.

    Only the execution/approval path writes this model. A ranking record alone
    is NOT evidence that an action was applied. Records are scoped to the
    owning user/session so reads cannot cross tenants.
    """

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="executed_actions",
    )
    session = models.ForeignKey(
        "chat.ChatSession",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="executed_actions",
    )
    service = models.CharField(max_length=64, db_index=True)
    action_id = models.CharField(max_length=128)
    action_type = models.CharField(max_length=64)
    executed_at = models.DateTimeField(db_index=True)
    approved_by = models.CharField(max_length=64, blank=True)
    source = models.CharField(max_length=64, default="authorized_execution")
    idempotency_key = models.CharField(max_length=128, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-executed_at", "-id"]
