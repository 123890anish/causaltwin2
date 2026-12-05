"""Django ORM models for persisting telemetry datasets, causal graphs, and DoWhy estimates."""

from __future__ import annotations

from django.conf import settings
from django.db import models


class TelemetryDataset(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="causal_datasets",
        null=True,
        blank=True,
    )
    incident_id = models.CharField(max_length=64, db_index=True)
    scenario_category = models.CharField(max_length=48)
    records_json = models.JSONField()
    service_dependencies_json = models.JSONField(default=list)
    is_experimental_data = models.BooleanField(default=False)
    sampling_interval_seconds = models.IntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]


class CausalAnalysisRun(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="causal_analyses",
        null=True,
        blank=True,
    )
    dataset = models.ForeignKey(
        TelemetryDataset,
        on_delete=models.CASCADE,
        related_name="analyses",
    )
    incident_id = models.CharField(max_length=64, db_index=True)
    scenario_category = models.CharField(max_length=48)
    algorithm_used = models.CharField(max_length=32)
    ci_test_used = models.CharField(max_length=32)
    variables_analyzed = models.JSONField(default=list)
    preprocessing_summary = models.JSONField(default=dict)
    causal_assumptions = models.JSONField(default=list)
    statistical_evidence = models.JSONField(default=dict)
    overall_evidence_status = models.CharField(max_length=40)
    limitations = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]


class DiscoveredRelationship(models.Model):
    analysis = models.ForeignKey(
        CausalAnalysisRun,
        on_delete=models.CASCADE,
        related_name="relationships",
    )
    source_variable = models.CharField(max_length=64)
    target_variable = models.CharField(max_length=64)
    time_lag = models.IntegerField()
    edge_type = models.CharField(max_length=32)
    test_statistic = models.FloatField()
    p_value = models.FloatField()
    adjusted_p_value = models.FloatField(null=True, blank=True)
    selected_method = models.CharField(max_length=32)
    ci_test_used = models.CharField(max_length=32)
    supporting_observations = models.IntegerField()
    discovery_status = models.CharField(max_length=40)

    class Meta:
        ordering = ["p_value", "id"]


class CausalGraphSnapshot(models.Model):
    analysis = models.OneToOneField(
        CausalAnalysisRun,
        on_delete=models.CASCADE,
        related_name="graph_snapshot",
    )
    version = models.IntegerField(default=1)
    content_hash = models.CharField(max_length=32)
    graph_json = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)


class CausalEffectEstimate(models.Model):
    analysis = models.ForeignKey(
        CausalAnalysisRun,
        on_delete=models.CASCADE,
        related_name="effect_estimates",
    )
    treatment = models.CharField(max_length=64)
    outcome = models.CharField(max_length=64)
    common_causes = models.JSONField(default=list)
    identifiability_status = models.CharField(max_length=40)
    identified_estimand = models.TextField(null=True, blank=True)
    estimation_method = models.CharField(max_length=64, null=True, blank=True)
    estimated_effect = models.FloatField(null=True, blank=True)
    confidence_interval = models.JSONField(null=True, blank=True)
    standard_error = models.FloatField(null=True, blank=True)
    refutation_results = models.JSONField(default=list)
    causal_assumptions = models.JSONField(default=list)
    evidence_status = models.CharField(max_length=40)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
