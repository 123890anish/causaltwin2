import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import { createProxyMiddleware } from "http-proxy-middleware";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// AI Studio routes traffic from nginx (PORT=8080) to the app server on port 3000.
function resolvePort(rawValue, fallback = 3000) {
  if (rawValue === undefined || String(rawValue).trim() === "") {
    return fallback;
  }
  const trimmed = String(rawValue).trim();
  const parsed = /^\d+$/.test(trimmed) ? Number.parseInt(trimmed, 10) : NaN;
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    console.warn(
      `[server] Invalid APP_PORT "${rawValue}" — falling back to port ${fallback}.`
    );
    return fallback;
  }
  return parsed;
}

function collectSourceFiles(targetPath, acc = []) {
  if (!fs.existsSync(targetPath)) return acc;
  const stat = fs.statSync(targetPath);
  if (!stat.isDirectory()) {
    acc.push(targetPath);
    return acc;
  }
  const entries = fs
    .readdirSync(targetPath, { withFileTypes: true })
    .sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    collectSourceFiles(path.join(targetPath, entry.name), acc);
  }
  return acc;
}

function computeFrontendSourceHash(frontendDir) {
  const watchTargets = [
    path.join(frontendDir, "src"),
    path.join(frontendDir, "public"),
    path.join(frontendDir, "index.html"),
    path.join(frontendDir, "vite.config.js"),
    path.join(frontendDir, "package.json"),
  ];
  const files = [];
  for (const target of watchTargets) {
    collectSourceFiles(target, files);
  }
  const hash = crypto.createHash("sha256");
  let latestMtimeMs = 0;
  for (const filePath of files) {
    const rel = path.relative(frontendDir, filePath).replaceAll("\\", "/");
    const stat = fs.statSync(filePath);
    if (stat.mtimeMs > latestMtimeMs) latestMtimeMs = stat.mtimeMs;
    hash.update(rel);
    hash.update("\0");
    hash.update(fs.readFileSync(filePath));
    hash.update("\0");
  }
  return { digest: hash.digest("hex"), latestMtimeMs };
}

function ensureFreshFrontendBuild(frontendDir, distDir) {
  const distIndex = path.join(distDir, "index.html");
  const hashFile = path.join(distDir, ".build-hash");
  const { digest, latestMtimeMs } = computeFrontendSourceHash(frontendDir);

  let buildReason = null;
  if (!fs.existsSync(distIndex)) {
    buildReason = "missing";
  } else if (fs.existsSync(hashFile)) {
    const recorded = fs.readFileSync(hashFile, "utf8").trim();
    if (recorded !== digest) {
      buildReason = "out of date (source files changed/renamed/deleted)";
    }
  } else {
    const distMtime = fs.statSync(distIndex).mtimeMs;
    if (latestMtimeMs >= distMtime) {
      buildReason = "stale (rebuilding to record content hash)";
    } else {
      fs.writeFileSync(hashFile, `${digest}\n`, "utf8");
    }
  }

  if (buildReason) {
    console.log(`[server] frontend/dist is ${buildReason} — building frontend bundle...`);
    execFileSync("npm", ["run", "build"], { cwd: __dirname, stdio: "inherit" });
    const postBuild = computeFrontendSourceHash(frontendDir);
    if (fs.existsSync(distDir)) {
      fs.writeFileSync(hashFile, `${postBuild.digest}\n`, "utf8");
    }
  }
}

const PORT = resolvePort(process.env.APP_PORT, 3000);
const HOST = (process.env.HOST || "").trim() || "0.0.0.0";
const API_TARGET = (process.env.API_TARGET || "").trim();
const FRONTEND_DIR = path.join(__dirname, "frontend");
const DIST_DIR = path.join(FRONTEND_DIR, "dist");

ensureFreshFrontendBuild(FRONTEND_DIR, DIST_DIR);

const app = express();
app.disable("x-powered-by");

function isValidHttpUrl(value) {
  try {
    const parsed = new URL(value);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

if (API_TARGET) {
  if (!isValidHttpUrl(API_TARGET)) {
    console.error(`[server] Invalid API_TARGET URL: "${API_TARGET}". Must start with http:// or https://`);
    process.exit(1);
  }
  console.log(`[server] Proxying /api requests to ${API_TARGET}`);
  app.use(
    createProxyMiddleware({
      pathFilter: "/api",
      target: API_TARGET,
      changeOrigin: true,
      ws: true,
      on: {
        error: (_err, _req, res) => {
          if (!res.headersSent) {
            res.status(502).json({
              detail: `Unable to reach upstream Django backend at ${API_TARGET}.`,
            });
          }
        },
      },
    })
  );
} else {
  console.log("[server] API_TARGET unset — serving in-memory mock /api responses");
  mountMockApi(app);
}

// Serve built React frontend
if (fs.existsSync(DIST_DIR)) {
  app.use(express.static(DIST_DIR));
}

app.get("*", (req, res) => {
  const indexHtml = path.join(DIST_DIR, "index.html");
  if (!fs.existsSync(indexHtml)) {
    return res
      .status(503)
      .send("Frontend build not found. Run `npm run build` first.");
  }
  return res.sendFile(indexHtml);
});

const server = app.listen(PORT, HOST, () => {
  console.log(`[server] CausalTwin listening on http://${HOST}:${PORT}`);
});

server.on("error", (err) => {
  if (err && err.code === "EADDRINUSE") {
    console.error(
      `[server] Port ${PORT} on ${HOST} is already in use (EADDRINUSE). ` +
        `Stop any lingering Node process occupying port ${PORT} or set APP_PORT to another port.`
    );
  } else if (err && err.code === "EACCES") {
    console.error(
      `[server] Permission denied binding to ${HOST}:${PORT} (EACCES). Use a non-privileged APP_PORT.`
    );
  } else {
    console.error("[server] Failed to start HTTP server:", err);
  }
  process.exit(1);
});

/* -------------------------------------------------------------------------- */
/*  In-memory Mock /api (active ONLY when API_TARGET is unset)                */
/* -------------------------------------------------------------------------- */

function mountMockApi(expressApp) {
  const api = express.Router();
  api.use(express.json({ limit: "2mb" }));

  const TOKEN_SECRET = crypto.randomBytes(32).toString("hex");
  const ACCESS_TTL_MS = 60 * 60 * 1000;
  const REFRESH_TTL_MS = 7 * 24 * 60 * 60 * 1000;

  let nextUserId = 1;
  let nextSessionId = 1;
  let nextMessageId = 1;

  const usersById = new Map();
  const usersByUsername = new Map();
  const usersByEmail = new Map();
  const snapshotsByUser = new Map();
  const sessionsById = new Map();

  function hashPassword(password, salt = crypto.randomBytes(16).toString("hex")) {
    const derived = crypto.scryptSync(password, salt, 32).toString("hex");
    return `${salt}:${derived}`;
  }

  function verifyPassword(password, stored) {
    const [salt, expected] = String(stored).split(":");
    if (!salt || !expected) return false;
    const actual = crypto.scryptSync(password, salt, 32).toString("hex");
    return crypto.timingSafeEqual(Buffer.from(actual, "hex"), Buffer.from(expected, "hex"));
  }

  function signToken(payload) {
    const encoded = Buffer.from(JSON.stringify(payload)).toString("base64url");
    const sig = crypto
      .createHmac("sha256", TOKEN_SECRET)
      .update(encoded)
      .digest("base64url");
    return `${encoded}.${sig}`;
  }

  function verifyToken(token, expectedType) {
    if (!token || typeof token !== "string") return null;
    const parts = token.split(".");
    if (parts.length !== 2) return null;
    const [encoded, sig] = parts;
    const expectedSig = crypto
      .createHmac("sha256", TOKEN_SECRET)
      .update(encoded)
      .digest("base64url");
    if (sig.length !== expectedSig.length) return null;
    if (!crypto.timingSafeEqual(Buffer.from(sig), Buffer.from(expectedSig))) {
      return null;
    }
    try {
      const payload = JSON.parse(Buffer.from(encoded, "base64url").toString("utf8"));
      if (payload.type !== expectedType || Date.now() > payload.exp) return null;
      return payload;
    } catch {
      return null;
    }
  }

  function issueTokens(user) {
    const now = Date.now();
    return {
      access: signToken({ sub: user.id, type: "access", exp: now + ACCESS_TTL_MS }),
      refresh: signToken({ sub: user.id, type: "refresh", exp: now + REFRESH_TTL_MS }),
    };
  }

  function publicUser(user) {
    return {
      id: user.id,
      username: user.username,
      email: user.email,
      first_name: user.first_name,
      last_name: user.last_name,
      date_joined: user.date_joined,
    };
  }

  function createUser({ username, email, password, first_name = "", last_name = "" }) {
    const user = {
      id: nextUserId++,
      username,
      email: email.toLowerCase(),
      passwordHash: hashPassword(password),
      first_name,
      last_name,
      date_joined: new Date().toISOString(),
    };
    usersById.set(user.id, user);
    usersByUsername.set(user.username, user);
    usersByEmail.set(user.email, user);
    return user;
  }

  // Seed default preview account so users can sign in immediately or register a new one
  createUser({
    username: "demo",
    email: "demo@causaltwin.local",
    password: "password123",
    first_name: "Demo",
    last_name: "Operator",
  });

  function requireAuth(req, res, next) {
    const header = req.headers.authorization || "";
    const match = header.match(/^Bearer\s+(.+)$/i);
    if (!match) {
      return res.status(401).json({ detail: "Authentication credentials were not provided." });
    }
    const payload = verifyToken(match[1], "access");
    if (!payload) {
      return res.status(401).json({ detail: "Given token not valid for any token type." });
    }
    const user = usersById.get(payload.sub);
    if (!user) {
      return res.status(401).json({ detail: "User not found." });
    }
    req.user = user;
    return next();
  }

  function generateSnapshot(seedOffset = 0) {
    const totalPoints = 120;
    const now = Date.now();
    const series = [];

    for (let i = 0; i < totalPoints; i++) {
      const t = i + seedOffset * 7;
      const wave = Math.sin(t / 7) * 14 + Math.cos(t / 13) * 6;
      const spike = i % 29 === 18 ? 22 : i % 17 === 11 ? 11 : 0;
      const load = Math.min(98, Math.max(18, Number((54 + wave + spike).toFixed(1))));
      const latency = Number(Math.max(24, 62 + load * 1.45 + (spike ? 48 : 0)).toFixed(1));
      const drift = Number(Math.min(0.95, Math.max(0.04, 0.14 + (load - 40) / 140)).toFixed(3));
      const rps = Number(Math.max(45, 210 + Math.sin(t / 5) * 42 - spike * 1.8).toFixed(1));

      let status = "healthy";
      if (load >= 82 || latency >= 210 || drift >= 0.45) {
        status = "degraded";
      } else if (load >= 68 || latency >= 165 || drift >= 0.3) {
        status = "warning";
      }

      series.push({
        timestamp: new Date(now - (totalPoints - 1 - i) * 30_000).toISOString(),
        twin_load_pct: load,
        latency_ms: latency,
        causal_drift_score: drift,
        throughput_rps: rps,
        status,
      });
    }

    const avg = (arr) => arr.reduce((a, b) => a + b, 0) / (arr.length || 1);
    const sortedLat = [...series.map((p) => p.latency_ms)].sort((a, b) => a - b);
    const p95Latency = sortedLat[Math.min(sortedLat.length - 1, Math.floor(sortedLat.length * 0.95))];
    const anomalyCount = series.filter((p) => p.status !== "healthy").length;
    const degradedCount = series.filter((p) => p.status === "degraded").length;
    const healthScore = Number(Math.max(55, 100 - anomalyCount * 0.85).toFixed(1));
    const overallStatus =
      degradedCount >= 6 ? "degraded" : anomalyCount >= 14 ? "warning" : "healthy";

    const ingestMs = Number((4.2 + (seedOffset % 3) * 0.6).toFixed(2));
    const preprocessMs = Number((6.8 + (seedOffset % 4) * 0.5).toFixed(2));
    const cacheMs = Number((1.1 + (seedOffset % 2) * 0.3).toFixed(2));

    return {
      summary: {
        health_score: healthScore,
        avg_load_pct: Number(avg(series.map((p) => p.twin_load_pct)).toFixed(1)),
        p95_latency_ms: Number(p95Latency.toFixed(1)),
        avg_causal_drift: Number(avg(series.map((p) => p.causal_drift_score)).toFixed(3)),
        avg_throughput_rps: Number(avg(series.map((p) => p.throughput_rps)).toFixed(1)),
        anomaly_count: anomalyCount,
        active_nodes: 6,
        overall_status: overallStatus,
      },
      series,
      pipeline: {
        run_id: `mock-${crypto.randomBytes(4).toString("hex")}`,
        status: "ready",
        last_run_at: new Date(now).toISOString(),
        cache_hit: false,
        total_points: totalPoints,
        chunk_size: 30,
        total_ms: Number((ingestMs + preprocessMs + cacheMs).toFixed(2)),
        step_timings_ms: {
          ingest_ms: ingestMs,
          preprocess_ms: preprocessMs,
          cache_ms: cacheMs,
        },
      },
      _version: seedOffset,
    };
  }

  function getOrRunSnapshot(userId, forceRefresh = false) {
    const existing = snapshotsByUser.get(userId);
    if (existing && !forceRefresh) {
      return {
        ...existing,
        pipeline: { ...existing.pipeline, cache_hit: true },
      };
    }
    const nextVersion = existing ? existing._version + 1 : 0;
    const fresh = generateSnapshot(nextVersion);
    snapshotsByUser.set(userId, fresh);
    return fresh;
  }

  function buildMockPipelineResult(prompt) {
    const lower = prompt.toLowerCase();
    const affectedServices = [];
    if (lower.includes("payment")) affectedServices.push("payment-service");
    if (lower.includes("checkout")) affectedServices.push("checkout-service");
    if (lower.includes("gateway") || lower.includes("api")) affectedServices.push("api-gateway");
    if (lower.includes("worker") || lower.includes("queue")) affectedServices.push("worker-service");
    if (lower.includes("db") || lower.includes("database") || lower.includes("pool")) {
      affectedServices.push("postgres-primary");
    }
    if (affectedServices.length === 0) {
      affectedServices.push("api-gateway", "worker-service");
    }

    const isLatencyOrLoad = /latency|slow|cpu|load|spike|timeout|queue|rps/.test(lower);
    const recommendedAction = isLatencyOrLoad
      ? "scale_replicas(replicas=4, pool_size=20)"
      : "increase_connection_pool(pool_size=24)";

    const summaryText = [
      `[Preview Mock] Analyzed incident across ${affectedServices.join(", ")} using the 5-layer CausalTwin workflow.`,
      "",
      `Predicted Outcomes: Recommended intervention ${recommendedAction} is projected to reduce P95 latency by ~34% and stabilize queue depth under current load.`,
      "Post-Execution: Dry-run validation only (connect API_TARGET to your Django backend for live causal inference and Chronos/NNR checkpoints).",
      "Next Steps: Verify live Prometheus telemetry and approve scaling policy if SLA budget allows.",
    ].join("\n");

    const pipelineResult = {
      pre_filtered_count: 6,
      feasible_scored_count: 4,
      layer2_causal_contract: {
        allowed_conditioning_covariates: ["rps", "cpu", "queue_depth", "replicas"],
      },
      layer3_4_decision: {
        status: "RECOMMENDATION_READY",
        selected_action: recommendedAction,
      },
      layer3_4_explanation: {
        explanation_status: "mock_preview",
        execution_status: "dry_run_preview",
        human_view: {
          execution_status: "Dry-Run Preview",
          affected_services: affectedServices,
          beneficial_action_exists: true,
          selected_decision: {
            action: recommendedAction,
          },
          missing_evidence: [
            "live_django_backend (set API_TARGET to proxy to your real Django server)",
          ],
          rejected_alternatives: [
            { action: "throttle_ingress(rate_limit_frac=0.6)", reasons: ["Drops >20% healthy traffic"] },
            { action: "noop", reasons: ["Leaves P95 latency above SLA threshold"] },
          ],
          diagnostic_details: {
            highest_ranked_diagnostic: {
              label: "Top Ranked Intervention",
              action_id: recommendedAction,
              utility_score: 0.842,
            },
          },
        },
        technical_view: {
          explanation_status: "mock_preview",
          execution_status: "dry_run_preview",
        },
      },
      layer5_validation: {
        feedback: {
          realized_utility: 0.815,
        },
        docker_experiment: {
          mode: "dry_run",
        },
      },
    };

    return { summaryText, pipelineResult };
  }

  /* ---- Health ---- */
  api.get("/health", (_req, res) => {
    res.json({ status: "ok", service: "causaltwin-mock-api", mode: "mock" });
  });

  /* ---- Auth ---- */
  api.post("/auth/register", (req, res) => {
    const username = String(req.body?.username || "").trim();
    const email = String(req.body?.email || "").trim().toLowerCase();
    const password = String(req.body?.password || "");
    const first_name = String(req.body?.first_name || "").trim();
    const last_name = String(req.body?.last_name || "").trim();

    const errors = [];
    if (username.length < 3 || !/^[a-zA-Z0-9_.-]+$/.test(username)) {
      errors.push({ loc: ["username"], msg: "Must be 3+ chars (letters, numbers, _, ., -)." });
    }
    if (!email.includes("@") || !email.split("@").pop().includes(".")) {
      errors.push({ loc: ["email"], msg: "Invalid email address format." });
    }
    if (password.length < 8) {
      errors.push({ loc: ["password"], msg: "Password must be at least 8 characters." });
    }
    if (errors.length > 0) {
      return res.status(400).json({ detail: "Validation failed.", errors });
    }
    if (usersByUsername.has(username)) {
      return res.status(409).json({ detail: "Username is already taken." });
    }
    if (usersByEmail.has(email)) {
      return res.status(409).json({ detail: "Email is already registered." });
    }

    const user = createUser({ username, email, password, first_name, last_name });
    const tokens = issueTokens(user);
    return res.status(201).json({ ...tokens, user: publicUser(user) });
  });

  api.post("/auth/login", (req, res) => {
    const username = String(req.body?.username || "").trim();
    const password = String(req.body?.password || "");
    if (!username || !password) {
      return res.status(400).json({ detail: "Username and password are required." });
    }
    const user = usersByUsername.get(username);
    if (!user || !verifyPassword(password, user.passwordHash)) {
      return res.status(401).json({
        detail: "Invalid credentials. Create an account or sign in with demo / password123.",
      });
    }
    const tokens = issueTokens(user);
    return res.json({ ...tokens, user: publicUser(user) });
  });

  api.post("/auth/refresh", (req, res) => {
    const refresh = String(req.body?.refresh || "");
    const payload = verifyToken(refresh, "refresh");
    if (!payload) {
      return res.status(401).json({ detail: "Invalid or expired refresh token." });
    }
    const user = usersById.get(payload.sub);
    if (!user) {
      return res.status(401).json({ detail: "Invalid or expired refresh token." });
    }
    const access = signToken({ sub: user.id, type: "access", exp: Date.now() + ACCESS_TTL_MS });
    return res.json({ access });
  });

  api.get("/auth/me", requireAuth, (req, res) => {
    return res.json(publicUser(req.user));
  });

  /* ---- Dashboard ---- */
  api.get("/dashboard/summary", requireAuth, (req, res) => {
    const snapshot = getOrRunSnapshot(req.user.id, false);
    return res.json({
      summary: snapshot.summary,
      pipeline: snapshot.pipeline,
    });
  });

  api.get("/dashboard/metrics", requireAuth, (req, res) => {
    const rawLimit = Number(req.query.limit ?? 60);
    const limit = Number.isFinite(rawLimit) ? Math.min(500, Math.max(1, Math.floor(rawLimit))) : 60;
    const statusFilter = String(req.query.status || "all");
    if (!["all", "healthy", "warning", "degraded"].includes(statusFilter)) {
      return res.status(400).json({ detail: "Invalid status filter." });
    }

    const snapshot = getOrRunSnapshot(req.user.id, false);
    let points = snapshot.series;
    if (statusFilter !== "all") {
      points = points.filter((pt) => pt.status === statusFilter);
    }
    points = points.slice(-limit);

    return res.json({
      count: points.length,
      series: points,
      pipeline: snapshot.pipeline,
    });
  });

  api.post("/dashboard/pipeline/refresh", requireAuth, (req, res) => {
    const force = req.body?.force !== false;
    const snapshot = getOrRunSnapshot(req.user.id, force);
    return res.json({
      summary: snapshot.summary,
      pipeline: snapshot.pipeline,
    });
  });

  /* ---- Chat ---- */
  api.get("/chat/health", requireAuth, (_req, res) => {
    return res.json({
      status: "ready",
      ready: true,
      storage: "in-memory-mock",
      pipeline: "5-layer-workflow-preview",
      message: "CausalTwin 5-Layer Pipeline active (preview mock mode).",
    });
  });

  api.get("/chat/sessions", requireAuth, (req, res) => {
    const sessions = [...sessionsById.values()]
      .filter((s) => s.userId === req.user.id)
      .sort((a, b) => new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime())
      .map(({ id, title, created_at, updated_at }) => ({ id, title, created_at, updated_at }));
    return res.json({ sessions });
  });

  api.post("/chat/sessions", requireAuth, (req, res) => {
    const title = String(req.body?.title || "New Chat").trim().slice(0, 120) || "New Chat";
    const now = new Date().toISOString();
    const session = {
      id: nextSessionId++,
      userId: req.user.id,
      title,
      created_at: now,
      updated_at: now,
      messages: [],
    };
    sessionsById.set(session.id, session);
    return res.status(201).json({
      id: session.id,
      title: session.title,
      created_at: session.created_at,
      updated_at: session.updated_at,
    });
  });

  api.get("/chat/sessions/:sessionId", requireAuth, (req, res) => {
    const session = sessionsById.get(Number(req.params.sessionId));
    if (!session || session.userId !== req.user.id) {
      return res.status(404).json({ detail: "Not found." });
    }
    return res.json({
      session: {
        id: session.id,
        title: session.title,
        created_at: session.created_at,
        updated_at: session.updated_at,
      },
      messages: session.messages,
    });
  });

  api.delete("/chat/sessions/:sessionId", requireAuth, (req, res) => {
    const id = Number(req.params.sessionId);
    const session = sessionsById.get(id);
    if (!session || session.userId !== req.user.id) {
      return res.status(404).json({ detail: "Not found." });
    }
    sessionsById.delete(id);
    return res.status(204).end();
  });

  api.post("/chat/query", requireAuth, (req, res) => {
    const prompt = String(req.body?.prompt || "").trim();
    if (!prompt) {
      return res.status(400).json({ detail: "Prompt is required." });
    }

    let session = null;
    if (req.body?.session_id != null) {
      session = sessionsById.get(Number(req.body.session_id));
      if (!session || session.userId !== req.user.id) {
        return res.status(404).json({ detail: "Session not found." });
      }
    } else {
      const now = new Date().toISOString();
      const title = prompt.length > 52 ? `${prompt.slice(0, 52).trim()}…` : prompt;
      session = {
        id: nextSessionId++,
        userId: req.user.id,
        title: title || "New Chat",
        created_at: now,
        updated_at: now,
        messages: [],
      };
      sessionsById.set(session.id, session);
    }

    if (session.title === "New Chat" && session.messages.length === 0) {
      session.title = prompt.length > 52 ? `${prompt.slice(0, 52).trim()}…` : prompt;
    }

    const now = new Date().toISOString();
    const userMessage = {
      id: nextMessageId++,
      role: "user",
      content: prompt,
      created_at: now,
    };
    const { summaryText, pipelineResult } = buildMockPipelineResult(prompt);
    const assistantMessage = {
      id: nextMessageId++,
      role: "assistant",
      content: summaryText,
      created_at: new Date().toISOString(),
    };

    session.messages.push(userMessage, assistantMessage);
    session.updated_at = assistantMessage.created_at;

    return res.json({
      status: "ok",
      session: {
        id: session.id,
        title: session.title,
        created_at: session.created_at,
        updated_at: session.updated_at,
      },
      user_message: userMessage,
      assistant_message: assistantMessage,
      pipeline_result: pipelineResult,
    });
  });

  api.use((_req, res) => {
    res.status(404).json({ detail: "Mock API endpoint not found." });
  });

  expressApp.use("/api", api);
}
