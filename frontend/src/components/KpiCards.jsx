import { Activity, AlertTriangle, Cpu, Gauge, Server, Zap } from "lucide-react";

export function KpiCards({ summary }) {
  if (!summary) return null;

  const cards = [
    {
      label: "Twin Health Score",
      value: `${summary.health_score}%`,
      sub: (
        <span className={`pill pill-${summary.overall_status}`}>
          {summary.overall_status}
        </span>
      ),
      icon: Gauge,
    },
    {
      label: "Avg Twin Load",
      value: `${summary.avg_load_pct}%`,
      sub: "Across active twin nodes",
      icon: Cpu,
    },
    {
      label: "P95 Latency",
      value: `${summary.p95_latency_ms} ms`,
      sub: "95th percentile response",
      icon: Zap,
    },
    {
      label: "Causal Drift",
      value: summary.avg_causal_drift.toFixed(3),
      sub: "Baseline structural drift",
      icon: Activity,
    },
    {
      label: "Active Nodes",
      value: summary.active_nodes,
      sub: `${summary.avg_throughput_rps} req/s avg`,
      icon: Server,
    },
    {
      label: "Anomalies",
      value: summary.anomaly_count,
      sub: "Warning + degraded samples",
      icon: AlertTriangle,
    },
  ];

  return (
    <section className="kpi-grid" aria-label="KPI Summary">
      {cards.map(({ label, value, sub, icon: Icon }) => (
        <div key={label} className="card">
          <div className="kpi-label">
            <span>{label}</span>
            <Icon size={16} color="#818cf8" />
          </div>
          <div className="kpi-value">{value}</div>
          <div className="kpi-sub">{sub}</div>
        </div>
      ))}
    </section>
  );
}
