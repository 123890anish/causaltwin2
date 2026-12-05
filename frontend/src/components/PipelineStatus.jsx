import { RefreshCw } from "lucide-react";

export function PipelineStatus({ pipeline, refreshing, onRefresh }) {
  if (!pipeline) return null;

  return (
    <section className="card">
      <div className="toolbar" style={{ marginBottom: "6px" }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.08rem" }}>
            Data Pipeline Status
          </h2>
          <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            Run ID: <code>{pipeline.run_id}</code> · Last run:{" "}
            {new Date(pipeline.last_run_at).toLocaleTimeString()}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <span
            className={`pill ${
              pipeline.cache_hit ? "pill-healthy" : "pill-warning"
            }`}
          >
            {pipeline.cache_hit ? "Cache Hit" : "Fresh Run"}
          </span>
          <button
            type="button"
            className="btn btn-primary"
            onClick={onRefresh}
            disabled={refreshing}
          >
            <RefreshCw size={15} />
            <span>{refreshing ? "Refreshing…" : "Refresh Pipeline"}</span>
          </button>
        </div>
      </div>

      <div className="pipeline-grid">
        <div className="metric-chip">
          <span>Points Processed</span>
          <strong>{pipeline.total_points}</strong>
        </div>
        <div className="metric-chip">
          <span>Chunk Size</span>
          <strong>{pipeline.chunk_size}</strong>
        </div>
        <div className="metric-chip">
          <span>Total Duration</span>
          <strong>{pipeline.total_ms} ms</strong>
        </div>
        <div className="metric-chip">
          <span>Ingest Step</span>
          <strong>{pipeline.step_timings_ms?.ingest_ms ?? 0} ms</strong>
        </div>
        <div className="metric-chip">
          <span>Preprocess Step</span>
          <strong>{pipeline.step_timings_ms?.preprocess_ms ?? 0} ms</strong>
        </div>
        <div className="metric-chip">
          <span>Cache Write</span>
          <strong>{pipeline.step_timings_ms?.cache_ms ?? 0} ms</strong>
        </div>
      </div>
    </section>
  );
}
