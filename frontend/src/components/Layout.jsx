import { Activity, Bot, LayoutDashboard, LogOut } from "lucide-react";
import { useAuth } from "../context/AuthContext";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "telemetry", label: "Telemetry", icon: Activity },
  { id: "causal-chat", label: "Qwen3 Decision Engine", icon: Bot },
];

export function Layout({ activeTab, onTabChange, children }) {
  const { user, logout } = useAuth();

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <div className="brand">
            <Activity size={20} color="#818cf8" />
            <span>CausalTwin</span>
          </div>
          <nav className="nav-list">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                className={`nav-item ${activeTab === id ? "active" : ""}`}
                onClick={() => onTabChange(id)}
              >
                <Icon size={17} />
                <span>{label}</span>
              </button>
            ))}
          </nav>
        </div>

        <div style={{ display: "grid", gap: "10px" }}>
          <div className="metric-chip">
            <span>Signed in as</span>
            <strong>{user?.username}</strong>
          </div>
          <button type="button" className="btn btn-ghost" onClick={logout}>
            <LogOut size={16} />
            <span>Sign out</span>
          </button>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ fontWeight: 600 }}>
            Cloud Microservices Observability &amp; Qwen3-1.7B MCDA Decision Engine
          </div>
          <span className="pill pill-stub">Qwen/Qwen3-1.7B · 9-Criterion MCDA</span>
        </header>
        <main className="content">{children}</main>
      </div>
    </div>
  );
}
