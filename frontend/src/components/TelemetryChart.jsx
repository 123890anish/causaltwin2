import { useMemo, useState } from "react";

const METRICS = {
  twin_load_pct: { label: "Twin Load (%)", color: "#818cf8" },
  latency_ms: { label: "Latency (ms)", color: "#38bdf8" },
  causal_drift_score: { label: "Causal Drift", color: "#f59e0b" },
  throughput_rps: { label: "Throughput (req/s)", color: "#22c55e" },
};

const STATUS_COLORS = {
  healthy: "#22c55e",
  warning: "#f59e0b",
  degraded: "#ef4444",
};

export function TelemetryChart({ series, statusFilter, onStatusFilterChange }) {
  const [metricKey, setMetricKey] = useState("twin_load_pct");
  const [hoveredIdx, setHoveredIdx] = useState(null);

  const metricMeta = METRICS[metricKey];
  const width = 820;
  const height = 240;
  const padX = 44;
  const padY = 24;

  const { pointsAttr, coords, minVal, maxVal } = useMemo(() => {
    if (!series || series.length === 0) {
      return { pointsAttr: "", coords: [], minVal: 0, maxVal: 1 };
    }
    const values = series.map((pt) => Number(pt[metricKey]));
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const innerW = width - padX * 2;
    const innerH = height - padY * 2;

    const mapped = series.map((pt, idx) => {
      const x =
        series.length === 1
          ? padX + innerW / 2
          : padX + (idx / (series.length - 1)) * innerW;
      const y = padY + innerH - ((Number(pt[metricKey]) - min) / span) * innerH;
      return { x, y, point: pt };
    });

    return {
      pointsAttr: mapped.map((m) => `${m.x.toFixed(1)},${m.y.toFixed(1)}`).join(" "),
      coords: mapped,
      minVal: min,
      maxVal: max,
    };
  }, [series, metricKey]);

  const hovered = hoveredIdx !== null ? coords[hoveredIdx] : null;

  return (
    <section className="card">
      <div className="toolbar">
        <div>
          <h2 style={{ margin: 0, fontSize: "1.08rem" }}>
            Time-Series &amp; Node Status
          </h2>
          <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            Showing {series.length} sampled telemetry points
          </span>
        </div>

        <div className="toolbar-controls">
          <select
            aria-label="Select metric"
            className="select-input"
            style={{ width: "auto" }}
            value={metricKey}
            onChange={(e) => setMetricKey(e.target.value)}
          >
            {Object.entries(METRICS).map(([key, meta]) => (
              <option key={key} value={key}>
                {meta.label}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by status"
            className="select-input"
            style={{ width: "auto" }}
            value={statusFilter}
            onChange={(e) => onStatusFilterChange(e.target.value)}
          >
            <option value="all">All statuses</option>
            <option value="healthy">Healthy</option>
            <option value="warning">Warning</option>
            <option value="degraded">Degraded</option>
          </select>
        </div>
      </div>

      {series.length === 0 ? (
        <p style={{ color: "var(--text-muted)" }}>
          No telemetry points match the selected filter.
        </p>
      ) : (
        <div className="chart-wrap">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            style={{ width: "100%", minWidth: "560px", height: "250px" }}
            role="img"
            aria-label={metricMeta.label}
          >
            <line
              x1={padX}
              y1={padY}
              x2={padX}
              y2={height - padY}
              stroke="#27335c"
            />
            <line
              x1={padX}
              y1={height - padY}
              x2={width - padX}
              y2={height - padY}
              stroke="#27335c"
            />
            <text x={8} y={padY + 6} fill="#94a3b8" fontSize="11">
              {maxVal.toFixed(1)}
            </text>
            <text x={8} y={height - padY} fill="#94a3b8" fontSize="11">
              {minVal.toFixed(1)}
            </text>

            <polyline
              fill="none"
              stroke={metricMeta.color}
              strokeWidth="2.2"
              points={pointsAttr}
            />

            {coords.map((item, idx) => (
              <circle
                key={item.point.timestamp + idx}
                cx={item.x}
                cy={item.y}
                r={hoveredIdx === idx ? 5 : 2.6}
                fill={STATUS_COLORS[item.point.status] || metricMeta.color}
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
                style={{ cursor: "pointer" }}
              />
            ))}
          </svg>
        </div>
      )}

      {hovered && (
        <div
          style={{
            marginTop: "8px",
            fontSize: "0.84rem",
            color: "var(--text-muted)",
            display: "flex",
            gap: "16px",
            flexWrap: "wrap",
          }}
        >
          <span>
            <strong>{metricMeta.label}:</strong> {hovered.point[metricKey]}
          </span>
          <span>
            <strong>Status:</strong> {hovered.point.status}
          </span>
          <span>
            <strong>Time:</strong>{" "}
            {new Date(hovered.point.timestamp).toLocaleTimeString()}
          </span>
        </div>
      )}
    </section>
  );
}
