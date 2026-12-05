"""ForecastRecord model for persisting counterfactual forecasts and closed-loop actuals."""

from __future__ import annotations

from django.conf import settings
from django.db import models


class ForecastRecord(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="forecast_records",
        null=True,
        blank=True,
    )
    service = models.CharField(max_length=64, db_index=True)
    model_version = models.CharField(max_length=128)
    candidates_json = models.JSONField(default=dict)
    forecasts_json = models.JSONField(default=dict)
    ranked_interventions_json = models.JSONField(default=list)
    selected_action = models.CharField(max_length=64, null=True, blank=True)
    actual_metrics_json = models.JSONField(null=True, blank=True)
    realized_error_json = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
