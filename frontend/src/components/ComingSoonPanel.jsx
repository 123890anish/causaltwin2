import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Cloud,
  Cpu,
  FlaskConical,
  GitCompare,
  MessageSquare,
  Plus,
  RotateCcw,
  Send,
  ShieldAlert,
  Trash2,
  User,
} from "lucide-react";
import { dashboardApi } from "../api/client";

const TEST_CASE_PRESETS = [
  {
    id: "payment_saturation",
    label: "Payment CPU & Latency Spike",
    prompt:
      "payment-service p95 latency jumped to 184ms with CPU saturation at 86% and error rate 3.4% during checkout burst.",
  },
  {
    id: "checkout_Cascade",
    label: "Checkout Retry Queue Contention",
    prompt:
      "checkout-service experiencing p95 tail latency degradation and downstream worker thread contention under flash traffic.",
  },
  {
    id: "auth_token_bottleneck",
    label: "Auth Service Token Verification Spike",
    prompt:
      "auth-service CPU utilization reached 88% with elevated JWT verification latency and request queuing.",
  },
];

const EVIDENCE_MODES = [
  {
    id: "measured",
    label: "Measured Docker Testbed (3 Trials)",
    options: { dry_run: false, missing_metrics: false },
  },
  {
    id: "unverified_dry_run",
    label: "Dry-Run Only (Unverified → NO_VALIDATED_SOLUTION)",
    options: { dry_run: true, missing_metrics: false },
  },
  {
    id: "missing_telemetry",
    label: "Missing Metrics Gate (Null Integrity → NO_VALIDATED_SOLUTION)",
    options: { dry_run: false, missing_metrics: true },
  },
];

function StatusBadge({ status }) {
  const normalized = String(status || "UNVERIFIED").toUpperCase();
  return <span className={`status-badge status-${normalized}`}>{normalized}</span>;
}

function formatMetricImpact(spec) {
  if (!spec) return "missing (null)";
  if (spec.value === null || spec.value === undefined || spec.basis === "missing") {
    return `null [${spec.basis || "missing"}]`;
  }
  const num = Number(spec.value);
  const sign = num > 0 ? "+" : "";
  return `${sign}${num.toFixed(2)} ${spec.unit || ""} [${spec.basis}]`;
}

function QwenMcdaDecisionWorkbench({ result }) {
  if (!result) return null;
  const wf = result.qwen3_mcda_decision_workflow;

  // Fallback for legacy session payloads if any exist
  if (!wf) {
    const exp = result.layer3_4_explanation || {};
    const hv = exp.human_view || {};
    return (
      <div className="pipeline-trace-card">
        <div className="pipeline-trace-row">
          <StatusBadge status={result.selection_status || hv.execution_status || "UNVERIFIED"} />
          <span style={{ color: "var(--text-muted)" }}>
            Affected: {(hv.affected_services || []).join(", ") || "N/A"}
          </span>
        </div>
        <div>
          <strong>Recommendation:</strong>{" "}
          {hv.selected_decision?.action || "NO_VALIDATED_SOLUTION"}
        </div>
      </div>
    );
  }

  const qwenGen = wf.qwen3_generation || {};
  const hypotheses = qwenGen.root_cause_hypotheses || [];
  const candidates = qwenGen.candidates || [];
  const valSummary = wf.candidate_validation || {};
  const valOutcomes = valSummary.outcomes || {};
  const expSummary = wf.experimental_verification || {};
  const expByCandidate = expSummary.experiments_by_candidate || {};
  const mcda = wf.mcda_evaluation || {};
  const mcdaEvals = mcda.evaluations || [];
  const finalRec = wf.final_recommendation || {};
  const selectedSolution = finalRec.selected_solution || null;
  const isSelected = finalRec.status === "SELECTED" && selectedSolution;
  const timings = wf.stage_timings_ms || result.stage_timings_ms || {};

  return (
    <div className="pipeline-trace-card">
      {/* Architecture Status Header */}
      <div className="pipeline-trace-row" style={{ justifyContent: "space-between" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px" }}>
          <StatusBadge status={finalRec.status || "NO_VALIDATED_SOLUTION"} />
          <span className="status-badge status-SAFE_TO_TEST">
            Model: {qwenGen.model_name || "Qwen/Qwen3-1.7B"} (Singleton Reused)
          </span>
          <span className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
            Test Case: {wf.test_case_id} · Target: {wf.target_service}
          </span>
        </div>
        <div className="mono" style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
          Generated: {valSummary.total_generated ?? candidates.length} · Safe-to-Test:{" "}
          {valSummary.safe_to_test_count ?? 0} · Shortlisted for Docker:{" "}
          {valSummary.shortlisted_count ?? (wf.shortlisted_candidate_ids || []).length} · Failed:{" "}
          {valSummary.validation_failed_count ?? 0}
        </div>
      </div>

      {Object.keys(timings).length > 0 && (
        <div
          className="mono"
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "10px",
            fontSize: "0.72rem",
            color: "var(--text-muted)",
            padding: "6px 10px",
            borderRadius: "6px",
            background: "rgba(99, 102, 241, 0.08)",
            border: "1px solid rgba(99, 102, 241, 0.2)",
          }}
        >
          <span>
            <strong>Stage Timings:</strong>
          </span>
          <span>Qwen3 Init: {Number(timings.qwen3_init_ms ?? 0).toFixed(1)}ms</span>
          <span>·</span>
          <span>Qwen3 Inference: {Number(timings.qwen3_inference_ms ?? 0).toFixed(1)}ms</span>
          <span>·</span>
          <span>Causal+DoWhy: {Number((timings.causal_discovery_ms ?? 0) + (timings.dowhy_estimation_ms ?? 0)).toFixed(1)}ms</span>
          <span>·</span>
          <span>Validation+Prelim MCDA: {Number((timings.candidate_validation_ms ?? 0) + (timings.preliminary_mcda_ms ?? 0)).toFixed(1)}ms</span>
          <span>·</span>
          <span>Docker Shortlist Trials: {Number(timings.docker_experiment_ms ?? 0).toFixed(1)}ms</span>
          <span>·</span>
          <span>Final MCDA: {Number(timings.final_mcda_ms ?? 0).toFixed(1)}ms</span>
          <span>·</span>
          <span>Total: {Number(timings.total_execution_ms ?? 0).toFixed(1)}ms</span>
        </div>
      )}

      {/* Section 1: Final Selected Recommendation or NO_VALIDATED_SOLUTION */}
      <div className={`recommendation-hero ${isSelected ? "" : "no-solution"}`}>
        <div className="mcda-section-header">
          <div className="mcda-section-title">
            {isSelected ? (
              <CheckCircle2 size={15} color="#22c55e" />
            ) : (
              <AlertTriangle size={15} color="#f59e0b" />
            )}
            <span>
              {isSelected
                ? `Selected Validated Solution: ${selectedSolution.candidate_id}`
                : "Decision Outcome: NO_VALIDATED_SOLUTION"}
            </span>
          </div>
          <StatusBadge status={finalRec.status || "NO_VALIDATED_SOLUTION"} />
        </div>

        <div style={{ fontSize: "0.86rem", lineHeight: 1.5 }}>{finalRec.explanation}</div>

        {isSelected && (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
              gap: "10px",
              paddingTop: "6px",
              borderTop: "1px solid rgba(34, 197, 94, 0.25)",
            }}
          >
            <div>
              <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                Action &amp; Parameters
              </div>
              <div className="mono" style={{ fontWeight: 600, marginTop: "2px" }}>
                {selectedSolution.intervention_type}{" "}
                {JSON.stringify(selectedSolution.parameters)}
              </div>
            </div>
            <div>
              <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                Final MCDA Score &amp; Risk
              </div>
              <div className="mono" style={{ fontWeight: 600, marginTop: "2px" }}>
                Score: {Number(mcda.selected_mcda_score || 0).toFixed(4)} · Risk:{" "}
                {String(selectedSolution.risk_level || "low").toUpperCase()}
              </div>
            </div>
            <div>
              <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                Rollback Plan (Reversible: {selectedSolution.reversibility ? "Yes" : "No"})
              </div>
              <div className="mono" style={{ fontSize: "0.75rem", marginTop: "2px" }}>
                {(selectedSolution.rollback_plan || []).join(" → ")}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Section 2: Qwen3 Root-Cause Hypotheses */}
      <div className="mcda-section">
        <div className="mcda-section-header">
          <div className="mcda-section-title">
            <Cpu size={14} color="#818cf8" />
            <span>1. Qwen3 Root-Cause Hypotheses ({hypotheses.length})</span>
          </div>
          <span className="mono" style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
            Primary Service: {qwenGen.primary_service || wf.target_service}
          </span>
        </div>

        <div className="hypothesis-grid">
          {hypotheses.map((h) => (
            <div key={h.hypothesis_id} className="hypothesis-card">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: "6px",
                }}
              >
                <code style={{ fontWeight: 600, color: "#c7d2fe" }}>{h.hypothesis_id}</code>
                <span className="status-badge status-SAFE_TO_TEST">
                  {h.service} · conf: {h.confidence_label}
                </span>
              </div>
              <div style={{ fontSize: "0.81rem", color: "var(--text)" }}>{h.mechanism}</div>
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                <strong>Signals:</strong> {(h.supporting_signals || []).join(" · ")}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Section 3: Candidate Generation & Validation Gate */}
      <div className="mcda-section">
        <div className="mcda-section-header">
          <div className="mcda-section-title">
            <ShieldAlert size={14} color="#818cf8" />
            <span>
              2. Candidate Solutions &amp; Safety Validation ({candidates.length} Generated)
            </span>
          </div>
          <span style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
            Enforces schema, unit rules, non-zero-fill missing gate, and resource bounds
          </span>
        </div>

        <div className="mcda-table-wrap">
          <table className="mcda-table">
            <thead>
              <tr>
                <th>Candidate ID</th>
                <th>Intervention &amp; Parameters</th>
                <th>Validation Gate</th>
                <th>Expected Latency Δ</th>
                <th>Expected CPU Δ</th>
                <th>Expected Error Δ</th>
                <th>Risk / Reversible</th>
                <th>Validation Notes / Rejection Reasons</th>
              </tr>
            </thead>
            <tbody>
              {candidates.map((c) => {
                const outcome = valOutcomes[c.candidate_id] || {};
                const impacts = c.expected_metric_impacts || {};
                return (
                  <tr
                    key={c.candidate_id}
                    className={
                      c.status === "SELECTED"
                        ? "row-selected"
                        : c.status === "REJECTED" || c.status === "VALIDATION_FAILED"
                        ? "row-rejected"
                        : ""
                    }
                  >
                    <td>
                      <div className="mono" style={{ fontWeight: 600 }}>
                        {c.candidate_id}
                      </div>
                      <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                        {c.title}
                      </div>
                    </td>
                    <td>
                      <div className="mono" style={{ fontWeight: 600, color: "#c7d2fe" }}>
                        {c.intervention_type}
                      </div>
                      <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                        {JSON.stringify(c.parameters)}
                      </div>
                    </td>
                    <td>
                      <StatusBadge status={outcome.status || c.status} />
                    </td>
                    <td className="num-cell">{formatMetricImpact(impacts.latency_p95)}</td>
                    <td className="num-cell">{formatMetricImpact(impacts.cpu_pct)}</td>
                    <td className="num-cell">{formatMetricImpact(impacts.error_rate)}</td>
                    <td className="mono">
                      {String(c.risk_level || "medium").toUpperCase()} /{" "}
                      {c.reversibility ? "REV" : "IRREV"}
                    </td>
                    <td>
                      {outcome.rejection_reasons && outcome.rejection_reasons.length > 0 ? (
                        <span style={{ color: "#fca5a5" }}>
                          {outcome.rejection_reasons.join("; ")}
                        </span>
                      ) : (
                        <span style={{ color: "#86efac" }}>
                          Passed safety, prerequisite, unit &amp; rollback validation
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 4: Docker Testbed Experimental Verification */}
      <div className="mcda-section">
        <div className="mcda-section-header">
          <div className="mcda-section-title">
            <FlaskConical size={14} color="#22c55e" />
            <span>3. Docker Testbed Experimental Verification</span>
          </div>
          <span className="mono" style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
            Mode: {expSummary.dry_run ? "DRY_RUN (Unverified)" : "DOCKER_TESTBED_MEASURED"} ·
            Verified: {expSummary.verified_count ?? 0}
          </span>
        </div>

        <div className="mcda-table-wrap">
          <table className="mcda-table">
            <thead>
              <tr>
                <th>Candidate ID</th>
                <th>Experiment ID</th>
                <th>Experiment Status</th>
                <th>Trials</th>
                <th className="num-cell">Baseline → Post Latency</th>
                <th className="num-cell">Baseline → Post CPU</th>
                <th className="num-cell">Baseline → Post Error Rate</th>
                <th className="num-cell">Baseline → Post Throughput</th>
                <th>Rollback Restoration</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(expByCandidate).map(([cid, exp]) => {
                const base = exp.baseline_metrics || {};
                const post = exp.post_intervention_metrics || {};
                return (
                  <tr key={cid}>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {cid}
                    </td>
                    <td className="mono" style={{ fontSize: "0.73rem" }}>
                      {exp.experiment_id}
                    </td>
                    <td>
                      <StatusBadge status={exp.lifecycle_status} />
                    </td>
                    <td className="num-cell">{exp.repeated_trials ?? 0}</td>
                    <td className="num-cell">
                      {base.latency_p95 != null && post.latency_p95 != null
                        ? `${Number(base.latency_p95).toFixed(1)} → ${Number(
                            post.latency_p95
                          ).toFixed(1)} ms`
                        : "null (unmeasured)"}
                    </td>
                    <td className="num-cell">
                      {base.cpu_pct != null && post.cpu_pct != null
                        ? `${Number(base.cpu_pct).toFixed(1)}% → ${Number(post.cpu_pct).toFixed(
                            1
                          )}%`
                        : "null (unmeasured)"}
                    </td>
                    <td className="num-cell">
                      {base.error_rate != null && post.error_rate != null
                        ? `${(Number(base.error_rate) * 100).toFixed(2)}% → ${(
                            Number(post.error_rate) * 100
                          ).toFixed(2)}%`
                        : "null (unmeasured)"}
                    </td>
                    <td className="num-cell">
                      {base.throughput_rps != null && post.throughput_rps != null
                        ? `${Number(base.throughput_rps).toFixed(1)} → ${Number(
                            post.throughput_rps
                          ).toFixed(1)} rps`
                        : "null (unmeasured)"}
                    </td>
                    <td>
                      {exp.rollback_performed && exp.environment_restored ? (
                        <span className="mono" style={{ color: "#86efac", fontSize: "0.74rem" }}>
                          <RotateCcw size={12} style={{ verticalAlign: "middle" }} /> RESTORED
                        </span>
                      ) : (
                        <span className="mono" style={{ color: "#fde68a", fontSize: "0.74rem" }}>
                          {exp.failure_reasons?.[0] || "NOT_EXECUTED"}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 5: 9-Criterion MCDA Evaluation & Comparison Matrix */}
      <div className="mcda-section">
        <div className="mcda-section-header">
          <div className="mcda-section-title">
            <GitCompare size={14} color="#818cf8" />
            <span>4. 9-Criterion Multi-Criteria Decision Analysis (MCDA) Matrix</span>
          </div>
          <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Deterministic Ranking · Tie-breakers: (1) Evidence Strength (2) Lower Risk (3) Lower
            Cost (4) Rollback (5) ID
          </span>
        </div>

        <div className="mcda-table-wrap">
          <table className="mcda-table">
            <thead>
              <tr>
                <th>Rank / ID</th>
                <th>Lifecycle Status</th>
                <th className="num-cell" title="Weight: 0.22">
                  Latency (0.22)
                </th>
                <th className="num-cell" title="Weight: 0.14">
                  CPU (0.14)
                </th>
                <th className="num-cell" title="Weight: 0.08">
                  Memory (0.08)
                </th>
                <th className="num-cell" title="Weight: 0.16">
                  Error (0.16)
                </th>
                <th className="num-cell" title="Weight: 0.10">
                  Throughput (0.10)
                </th>
                <th className="num-cell" title="Weight: 0.08">
                  Cost (0.08)
                </th>
                <th className="num-cell" title="Weight: 0.08">
                  Risk (0.08)
                </th>
                <th className="num-cell" title="Weight: 0.08">
                  Evidence (0.08)
                </th>
                <th className="num-cell" title="Weight: 0.06">
                  Rollback (0.06)
                </th>
                <th className="num-cell">Final MCDA</th>
              </tr>
            </thead>
            <tbody>
              {mcdaEvals.map((ev, idx) => {
                const cs = ev.criterion_scores || {};
                return (
                  <tr
                    key={ev.candidate_id}
                    className={
                      ev.lifecycle_status === "SELECTED"
                        ? "row-selected"
                        : ev.lifecycle_status === "REJECTED"
                        ? "row-rejected"
                        : ""
                    }
                  >
                    <td>
                      <div className="mono" style={{ fontWeight: 600 }}>
                        #{idx + 1} · {ev.candidate_id}
                      </div>
                      {ev.rejection_reasons && ev.rejection_reasons.length > 0 && (
                        <div style={{ fontSize: "0.71rem", color: "#fca5a5", marginTop: "2px" }}>
                          {ev.rejection_reasons.join("; ")}
                        </div>
                      )}
                    </td>
                    <td>
                      <StatusBadge status={ev.lifecycle_status} />
                    </td>
                    <td className="num-cell">{Number(cs.latency_improvement ?? 0).toFixed(3)}</td>
                    <td className="num-cell">
                      {Number(cs.cpu_utilization_improvement ?? 0).toFixed(3)}
                    </td>
                    <td className="num-cell">{Number(cs.memory_impact ?? 0).toFixed(3)}</td>
                    <td className="num-cell">{Number(cs.error_rate_impact ?? 0).toFixed(3)}</td>
                    <td className="num-cell">
                      {Number(cs.throughput_improvement ?? 0).toFixed(3)}
                    </td>
                    <td className="num-cell">{Number(cs.resource_consumption ?? 0).toFixed(3)}</td>
                    <td className="num-cell">{Number(cs.execution_risk ?? 0).toFixed(3)}</td>
                    <td className="num-cell">{Number(cs.evidence_strength ?? 0).toFixed(3)}</td>
                    <td className="num-cell">{Number(cs.rollback_feasibility ?? 0).toFixed(3)}</td>
                    <td
                      className="num-cell"
                      style={{
                        fontWeight: 700,
                        color: ev.lifecycle_status === "SELECTED" ? "#86efac" : "var(--text)",
                      }}
                    >
                      {ev.final_mcda_score != null ? Number(ev.final_mcda_score).toFixed(4) : "N/A"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function ComingSoonPanel() {
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [pipelineByMsgId, setPipelineByMsgId] = useState({});
  const [prompt, setPrompt] = useState("");
  const [evidenceModeId, setEvidenceModeId] = useState("measured");
  const [sending, setSending] = useState(false);

  const activeEvidenceMode =
    EVIDENCE_MODES.find((m) => m.id === evidenceModeId) || EVIDENCE_MODES[0];

  const loadSessions = async () => {
    try {
      const data = await dashboardApi.listChatSessions();
      const list = data.sessions || [];
      setSessions(list);
      if (list.length > 0 && !activeSessionId) {
        selectSession(list[0].id);
      }
    } catch {
      // Keep UI responsive
    }
  };

  const selectSession = async (sessionId) => {
    setActiveSessionId(sessionId);
    try {
      const data = await dashboardApi.getChatSession(sessionId);
      const loadedMessages = data.messages || [];
      setMessages(loadedMessages);
      const restored = {};
      for (const m of loadedMessages) {
        if (m.pipeline_result && m.id != null) {
          restored[m.id] = m.pipeline_result;
        }
      }
      if (Object.keys(restored).length > 0) {
        setPipelineByMsgId((prev) => ({ ...prev, ...restored }));
      }
    } catch {
      setMessages([]);
    }
  };

  useEffect(() => {
    loadSessions();
  }, []);

  const handleNewChat = () => {
    setActiveSessionId(null);
    setMessages([]);
  };

  const handleDeleteSession = async (e, sessionId) => {
    e.stopPropagation();
    try {
      await dashboardApi.deleteChatSession(sessionId);
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeSessionId === sessionId) {
        setActiveSessionId(null);
        setMessages([]);
      }
    } catch {
      // ignore
    }
  };

  const submitTestCasePrompt = async (textToSubmit) => {
    const trimmed = String(textToSubmit || "").trim();
    if (!trimmed || sending) return;

    const tempId = Date.now();
    setMessages((prev) => [...prev, { id: tempId, role: "user", content: trimmed }]);
    setPrompt("");
    setSending(true);

    try {
      const res = await dashboardApi.sendChatQuery(
        trimmed,
        activeSessionId,
        activeEvidenceMode.options
      );
      setActiveSessionId(res.session.id);
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== tempId),
        res.user_message,
        res.assistant_message,
      ]);
      if (res.pipeline_result && res.assistant_message?.id) {
        setPipelineByMsgId((prev) => ({
          ...prev,
          [res.assistant_message.id]: res.pipeline_result,
        }));
      }
      setSessions((prev) => {
        const without = prev.filter((s) => s.id !== res.session.id);
        return [res.session, ...without];
      });
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: tempId + 1,
          role: "assistant",
          content: `Pipeline error: ${err.message || "request failed"}.`,
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    await submitTestCasePrompt(prompt);
  };

  return (
    <section className="chat-gpt-shell" aria-label="Qwen3-1.7B MCDA Decision Engine">
      <aside className="chat-history-sidebar">
        <button type="button" className="btn btn-primary" onClick={handleNewChat}>
          <Plus size={16} />
          <span>New Test Case</span>
        </button>

        <div className="chat-history-list">
          {sessions.length === 0 ? (
            <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", padding: "6px" }}>
              No saved test cases yet
            </span>
          ) : (
            sessions.map((session) => (
              <div
                key={session.id}
                role="button"
                tabIndex={0}
                className={`chat-history-item ${
                  activeSessionId === session.id ? "active" : ""
                }`}
                onClick={() => selectSession(session.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") selectSession(session.id);
                }}
              >
                <MessageSquare size={14} />
                <span className="chat-history-title">{session.title}</span>
                <button
                  type="button"
                  className="chat-delete-btn"
                  aria-label="Delete session"
                  onClick={(e) => handleDeleteSession(e, session.id)}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      <div className="chat-main-pane">
        <div className="chat-main-header">
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <Bot size={18} color="#818cf8" />
            <span>Qwen3-1.7B Multi-Candidate Generation, Docker Verification &amp; MCDA Selection</span>
          </div>
          <div className="preset-bar">
            <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
              Verification Gate:
            </span>
            {EVIDENCE_MODES.map((mode) => (
              <button
                key={mode.id}
                type="button"
                className={`preset-btn ${evidenceModeId === mode.id ? "active" : ""}`}
                onClick={() => setEvidenceModeId(mode.id)}
              >
                {mode.label}
              </button>
            ))}
          </div>
        </div>

        <div className="arch-registry-bar">
          <span>
            <strong>Active Generator:</strong> <code>Qwen/Qwen3-1.7B</code>
          </span>
          <span>·</span>
          <span>
            <strong>Active Selector:</strong> <code>9-Criterion Deterministic MCDA</code>
          </span>
          <span>·</span>
          <span>
            <strong>CloudLSTM:</strong> <code>ARCHIVED_INACTIVE</code>
          </span>
          <span>·</span>
          <span>
            <strong>Chronos-2 LoRA:</strong> <code>ARCHIVED_INACTIVE</code>
          </span>
          <span>·</span>
          <span>
            <strong>NNR UtilityMLP:</strong> <code>DISABLED_ARCHIVED</code>
          </span>
        </div>

        <div className="chat-thread" aria-live="polite">
          {messages.length === 0 ? (
            <div className="chat-empty-state">
              <Bot size={28} color="#818cf8" style={{ marginBottom: "8px" }} />
              <div style={{ fontWeight: 600, color: "var(--text)", marginBottom: "6px" }}>
                Submit a Cloud Microservices Incident Test Case
              </div>
              <div style={{ fontSize: "0.84rem", marginBottom: "14px" }}>
                Qwen3 generates multiple root-cause hypotheses and candidate interventions. Each
                candidate is validated against safety &amp; unit schemas, verified on the Docker
                testbed with automatic rollback, and ranked across 9 MCDA criteria.
              </div>
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  justifyContent: "center",
                  gap: "8px",
                }}
              >
                {TEST_CASE_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className="preset-btn"
                    onClick={() => submitTestCasePrompt(preset.prompt)}
                  >
                    Run: {preset.label}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`chat-row ${
                  msg.role === "user" ? "chat-row-user" : "chat-row-assistant"
                }`}
              >
                <div
                  className={`chat-avatar ${
                    msg.role === "user" ? "chat-avatar-user" : ""
                  }`}
                >
                  {msg.role === "user" ? <User size={15} /> : <Bot size={15} />}
                </div>
                <div className="chat-bubble">
                  <div>{msg.content}</div>
                  {msg.role === "assistant" && pipelineByMsgId[msg.id] && (
                    <QwenMcdaDecisionWorkbench result={pipelineByMsgId[msg.id]} />
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <div className="chat-composer">
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "8px",
              fontSize: "0.78rem",
              color: "var(--text-muted)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
              <Cloud size={14} color="#818cf8" />
              <span>Quick Test Cases:</span>
              {TEST_CASE_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className="preset-btn"
                  disabled={sending}
                  onClick={() => submitTestCasePrompt(preset.prompt)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <form className="chat-form" onSubmit={handleSubmit}>
            <input
              type="text"
              placeholder="Describe a cloud microservice incident or select a test case preset above…"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              disabled={sending}
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={sending || !prompt.trim()}
            >
              <Send size={15} />
              <span>Evaluate</span>
            </button>
          </form>
        </div>
      </div>
    </section>
  );
}
