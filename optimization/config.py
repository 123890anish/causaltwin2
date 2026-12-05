"""YAML loader for per-service OperationalLimits with percent-to-fraction normalization."""

from __future__ import annotations

from pathlib import Path

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from optimization.schemas import OperationalLimits


def _fallback_parse_service_yaml(text: str) -> dict:
    """Minimal parser for optimization/configs/*.yaml when PyYAML is unavailable."""
    data: dict = {
        "service": "payment-service",
        "resources": {
            "min_replicas": 2,
            "max_replicas": 8,
            "max_cpu_percent": 80.0,
            "max_memory_percent": 85.0,
        },
        "budget": {"max_hourly_cost": 100.0},
        "slo": {
            "max_p99_latency_ms": 300.0,
            "max_error_rate": 0.01,
            "min_cpu_headroom_percent": 20.0,
            "min_memory_headroom_percent": 15.0,
        },
        "operational": {
            "cooldown_seconds": 300,
            "max_replica_change_per_interval": 2,
            "allowed_actions": [
                "replica_scaling",
                "rate_limiting",
                "traffic_shifting",
                "parameter_tuning",
            ],
            "allowed_combinations": [["replica_scaling", "parameter_tuning"]],
        },
    }
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("service:"):
            data["service"] = stripped.split(":", 1)[1].strip().strip("\"'")
    return data


def load_limits(path: str | Path) -> OperationalLimits:
    """Load YAML policy and normalize percent values to 0..1 fractions."""
    with open(path, encoding="utf-8") as f:
        if yaml is not None:
            c = yaml.safe_load(f)
        else:
            c = _fallback_parse_service_yaml(f.read())

    r, b, s, o = c["resources"], c["budget"], c["slo"], c["operational"]
    return OperationalLimits(
        service=c["service"],
        min_replicas=int(r["min_replicas"]),
        max_replicas=int(r["max_replicas"]),
        max_cpu=float(r["max_cpu_percent"]) / 100.0,
        max_memory=float(r["max_memory_percent"]) / 100.0,
        max_hourly_cost=float(b["max_hourly_cost"]),
        max_p99_latency_ms=float(s["max_p99_latency_ms"]),
        max_error_rate=float(s["max_error_rate"]),
        min_cpu_headroom=float(s["min_cpu_headroom_percent"]) / 100.0,
        min_memory_headroom=float(s.get("min_memory_headroom_percent", 0.0)) / 100.0,
        cooldown_seconds=int(o["cooldown_seconds"]),
        max_replica_change=int(o["max_replica_change_per_interval"]),
        allowed_actions=frozenset(o["allowed_actions"]),
        allowed_combinations=tuple(tuple(x) for x in o.get("allowed_combinations", [])),
    )


def load_limits_for_service(
    service: str,
    *,
    configs_dir: str | Path = "optimization/configs",
    fallback_path: str | Path | None = None,
    k8s_resources: dict[str, int | float] | None = None,
    write_if_missing: bool = False,
) -> OperationalLimits:
    """Resolve per-service OperationalLimits without single-service YAML lock-in.

    1. Loads `<configs_dir>/<service>.yaml` if present.
    2. Otherwise builds dynamic OperationalLimits (optionally from Kubernetes/Helm resource specs
       or `fallback_path` template) and optionally persists `<configs_dir>/<service>.yaml`.
    """
    cfg_dir = Path(configs_dir)
    service_yaml = cfg_dir / f"{service}.yaml"
    if service_yaml.exists():
        return load_limits(service_yaml)

    base: dict = {}
    if fallback_path and Path(fallback_path).exists():
        with open(fallback_path, encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}

    res = dict(base.get("resources", {}))
    budget = dict(base.get("budget", {}))
    slo = dict(base.get("slo", {}))
    op = dict(base.get("operational", {}))

    if k8s_resources:
        if "min_replicas" in k8s_resources:
            res["min_replicas"] = int(k8s_resources["min_replicas"])
        if "max_replicas" in k8s_resources:
            res["max_replicas"] = int(k8s_resources["max_replicas"])
        if "max_cpu_percent" in k8s_resources:
            res["max_cpu_percent"] = float(k8s_resources["max_cpu_percent"])
        if "max_memory_percent" in k8s_resources:
            res["max_memory_percent"] = float(k8s_resources["max_memory_percent"])

    spec = {
        "service": service,
        "resources": {
            "min_replicas": int(res.get("min_replicas", 1)),
            "max_replicas": int(res.get("max_replicas", 12)),
            "max_cpu_percent": float(res.get("max_cpu_percent", 85.0)),
            "max_memory_percent": float(res.get("max_memory_percent", 85.0)),
        },
        "budget": {"max_hourly_cost": float(budget.get("max_hourly_cost", 25.0))},
        "slo": {
            "max_p99_latency_ms": float(slo.get("max_p99_latency_ms", 250.0)),
            "max_error_rate": float(slo.get("max_error_rate", 0.05)),
            "min_cpu_headroom_percent": float(slo.get("min_cpu_headroom_percent", 15.0)),
            "min_memory_headroom_percent": float(slo.get("min_memory_headroom_percent", 15.0)),
        },
        "operational": {
            "cooldown_seconds": int(op.get("cooldown_seconds", 60)),
            "max_replica_change_per_interval": int(op.get("max_replica_change_per_interval", 4)),
            "allowed_actions": list(
                op.get(
                    "allowed_actions",
                    ["scale_replicas", "rate_limiting", "traffic_shift", "parameter_tuning"],
                )
            ),
            "allowed_combinations": list(op.get("allowed_combinations", [])),
        },
    }

    if write_if_missing:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        service_yaml.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    r, b, s, o = spec["resources"], spec["budget"], spec["slo"], spec["operational"]
    return OperationalLimits(
        service=service,
        min_replicas=r["min_replicas"],
        max_replicas=r["max_replicas"],
        max_cpu=r["max_cpu_percent"] / 100.0,
        max_memory=r["max_memory_percent"] / 100.0,
        max_hourly_cost=b["max_hourly_cost"],
        max_p99_latency_ms=s["max_p99_latency_ms"],
        max_error_rate=s["max_error_rate"],
        min_cpu_headroom=s["min_cpu_headroom_percent"] / 100.0,
        min_memory_headroom=s["min_memory_headroom_percent"] / 100.0,
        cooldown_seconds=o["cooldown_seconds"],
        max_replica_change=o["max_replica_change_per_interval"],
        allowed_actions=frozenset(o["allowed_actions"]),
        allowed_combinations=tuple(tuple(x) for x in o["allowed_combinations"]),
    )
