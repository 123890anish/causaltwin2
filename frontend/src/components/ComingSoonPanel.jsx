import { useEffect, useState } from "react";
import { Bot, Cloud, MessageSquare, Plus, Send, Trash2, User } from "lucide-react";
import { dashboardApi } from "../api/client";

function PipelineTraceDetails({ result }) {
  if (!result) return null;
  const exp = result.layer3_4_explanation || {};
  const hv = exp.human_view || {};
  const tv = exp.technical_view || {};
  const dec = result.layer3_4_decision || {};
  const contract = result.layer2_causal_contract || {};
  const val = result.layer5_validation || {};

  return (
    <div className="pipeline-trace-card">
      <div className="pipeline-trace-row">
        <span className="pill pill-stub">
          {hv.execution_status || exp.explanation_status || "Investigation required"}
        </span>
        <span style={{ color: "var(--text-muted)" }}>
          Affected: {(hv.affected_services || []).join(", ") || "N/A"}
        </span>
      </div>
      <div>
        <strong>Beneficial Recommendation:</strong>{" "}
        {hv.beneficial_action_exists && hv.selected_decision?.action
          ? hv.selected_decision.action
          : "None (no beneficial action)"}
      </div>
      {hv.missing_evidence && hv.missing_evidence.length > 0 && (
        <div style={{ color: "var(--warning)" }}>
          <strong>Missing Evidence:</strong> {hv.missing_evidence.join("; ")}
        </div>
      )}
      {hv.rejected_alternatives && hv.rejected_alternatives.length > 0 && (
        <div>
          <strong>Rejected Alternatives:</strong>{" "}
          {hv.rejected_alternatives
            .map((r) => `${r.action} (${(r.reasons || []).join(", ")})`)
            .join("; ")}
        </div>
      )}
      <details style={{ marginTop: "4px" }}>
        <summary style={{ cursor: "pointer", color: "var(--accent-hover)" }}>
          Technical Details (Models, Stats &amp; Audit)
        </summary>
        <div style={{ marginTop: "6px", display: "grid", gap: "4px", color: "var(--text-muted)" }}>
          {hv.diagnostic_details?.highest_ranked_diagnostic && (
            <div>
              <strong>{hv.diagnostic_details.highest_ranked_diagnostic.label}:</strong>{" "}
              {hv.diagnostic_details.highest_ranked_diagnostic.action_id} (utility{" "}
              {hv.diagnostic_details.highest_ranked_diagnostic.utility_score?.toFixed(3)})
            </div>
          )}
          <div>
            <strong>Internal Status:</strong> {tv.explanation_status || exp.explanation_status} ·{" "}
            {tv.execution_status || exp.execution_status}
          </div>
          <div>
            <strong>Pre-filtered:</strong> {result.pre_filtered_count ?? 0} ·{" "}
            <strong>Scored:</strong> {result.feasible_scored_count ?? 0}
          </div>
          <div>
            <strong>Causal Contract Covariates:</strong>{" "}
            {(contract.allowed_conditioning_covariates || []).join(", ") || "none"}
          </div>
          {val.feedback && (
            <div>
              <strong>Validation Feedback:</strong> Realized utility{" "}
              <code>{val.feedback.realized_utility}</code> · Docker{" "}
              <code>{val.docker_experiment?.mode || "dry_run"}</code>
            </div>
          )}
        </div>
      </details>
    </div>
  );
}

export function ComingSoonPanel() {
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [pipelineByMsgId, setPipelineByMsgId] = useState({});
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);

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
      setMessages(data.messages || []);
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

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed || sending) return;

    const tempId = Date.now();
    setMessages((prev) => [
      ...prev,
      { id: tempId, role: "user", content: trimmed },
    ]);
    setPrompt("");
    setSending(true);

    try {
      const res = await dashboardApi.sendChatQuery(trimmed, activeSessionId);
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

  return (
    <section className="chat-gpt-shell" aria-label="CausalTwin Chatbot">
      <aside className="chat-history-sidebar">
        <button type="button" className="btn btn-primary" onClick={handleNewChat}>
          <Plus size={16} />
          <span>New Chat</span>
        </button>

        <div className="chat-history-list">
          {sessions.length === 0 ? (
            <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", padding: "6px" }}>
              No saved chats yet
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
                  aria-label="Delete chat"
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
          <Bot size={18} color="#818cf8" />
          <span>CausalTwin Chatbot</span>
        </div>

        <div className="chat-thread" aria-live="polite">
          {messages.length === 0 ? (
            <div className="chat-empty-state">
              <Bot size={28} color="#818cf8" style={{ marginBottom: "8px" }} />
              <div style={{ fontWeight: 600, color: "var(--text)", marginBottom: "4px" }}>
                Ask CausalTwin about an incident
              </div>
              <div style={{ fontSize: "0.84rem" }}>
                Runs the 5-layer Understanding → Causal → Forecast → Decision → Validation pipeline.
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
                    <PipelineTraceDetails result={pipelineByMsgId[msg.id]} />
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
              alignItems: "center",
              gap: "6px",
              fontSize: "0.8rem",
              color: "var(--text-muted)",
              maxWidth: "780px",
              width: "100%",
              margin: "0 auto",
            }}
          >
            <Cloud size={14} color="#818cf8" />
            <span>Cloud Microservices</span>
          </div>

          <form className="chat-form" onSubmit={handleSubmit}>
            <input
              type="text"
              placeholder="Message CausalTwin…"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              disabled={sending}
            />
            <button
              type="submit"
              className="btn btn-primary"
              style={{ borderRadius: "999px" }}
              disabled={sending || !prompt.trim()}
            >
              <Send size={15} />
            </button>
          </form>
        </div>
      </div>
    </section>
  );
}
