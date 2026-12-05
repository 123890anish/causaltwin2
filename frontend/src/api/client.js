const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

const ACCESS_KEY = "causaltwin_access_token";
const REFRESH_KEY = "causaltwin_refresh_token";

export function getTokens() {
  return {
    access: localStorage.getItem(ACCESS_KEY),
    refresh: localStorage.getItem(REFRESH_KEY),
  };
}

export function setTokens({ access, refresh }) {
  if (access) localStorage.setItem(ACCESS_KEY, access);
  if (refresh) localStorage.setItem(REFRESH_KEY, refresh);
}

export function clearTokens() {
  localStorage.removeItem(ACCESS_KEY);
  localStorage.removeItem(REFRESH_KEY);
}

async function refreshAccessToken() {
  const { refresh } = getTokens();
  if (!refresh) return null;

  const res = await fetch(`${API_BASE}/api/auth/refresh/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh }),
  });

  if (!res.ok) {
    clearTokens();
    return null;
  }
  const data = await res.json();
  setTokens({ access: data.access });
  return data.access;
}

export async function apiRequest(path, options = {}) {
  const { access } = getTokens();
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };
  if (access) {
    headers.Authorization = `Bearer ${access}`;
  }

  let res = await fetch(`${API_BASE}${path}`, { ...options, headers });

  if (res.status === 401 && !options._retried) {
    const nextAccess = await refreshAccessToken();
    if (nextAccess) {
      headers.Authorization = `Bearer ${nextAccess}`;
      res = await fetch(`${API_BASE}${path}`, {
        ...options,
        headers,
        _retried: true,
      });
    }
  }

  const data = await res.json().catch(() => null);
  if (!res.ok) {
    if (!data) {
      throw new Error(
        `Server unreachable or invalid response (HTTP ${res.status}). Ensure Django/Uvicorn is running on port 8000.`
      );
    }
    const fieldMsg = Array.isArray(data.errors) && data.errors.length > 0
      ? ` ${data.errors.map((e) => `${e.loc?.join(".") || "field"}: ${e.msg}`).join("; ")}`
      : "";
    throw new Error(`${data.detail || "Request failed"}${fieldMsg}`);
  }
  return data || {};
}

export const authApi = {
  register: (payload) =>
    apiRequest("/api/auth/register/", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  login: (payload) =>
    apiRequest("/api/auth/login/", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  me: () => apiRequest("/api/auth/me/"),
};

export const dashboardApi = {
  getSummary: () => apiRequest("/api/dashboard/summary/"),
  getMetrics: (limit = 60, statusFilter = "all") =>
    apiRequest(
      `/api/dashboard/metrics/?limit=${encodeURIComponent(limit)}&status=${encodeURIComponent(statusFilter)}`
    ),
  refreshPipeline: () =>
    apiRequest("/api/dashboard/pipeline/refresh/", {
      method: "POST",
      body: JSON.stringify({ force: true }),
    }),
  getChatHealth: () => apiRequest("/api/chat/health/"),
  listChatSessions: () => apiRequest("/api/chat/sessions/"),
  createChatSession: (title = "New Chat") =>
    apiRequest("/api/chat/sessions/", {
      method: "POST",
      body: JSON.stringify({ title }),
    }),
  getChatSession: (sessionId) =>
    apiRequest(`/api/chat/sessions/${encodeURIComponent(sessionId)}/`),
  deleteChatSession: async (sessionId) => {
    const { access } = getTokens();
    const res = await fetch(
      `${API_BASE}/api/chat/sessions/${encodeURIComponent(sessionId)}/`,
      {
        method: "DELETE",
        headers: access ? { Authorization: `Bearer ${access}` } : {},
      }
    );
    if (!res.ok) {
      throw new Error("Failed to delete chat session");
    }
  },
  sendChatQuery: (prompt, sessionId = null, options = {}) =>
    apiRequest("/api/chat/query/", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        ...(sessionId ? { session_id: sessionId } : {}),
        ...options,
      }),
    }),
  evaluateTestCase: (prompt, options = {}) =>
    apiRequest("/api/chat/evaluate/", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        ...options,
      }),
    }),
};
