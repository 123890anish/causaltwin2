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

  const PROVISIONAL_MCDA_WEIGHTS = {
    latency_improvement: 0.22,
    cpu_utilization_improvement: 0.14,
    memory_impact: 0.10,
    error_rate_impact: 0.16,
    throughput_improvement: 0.10,
    resource_consumption: 0.08,
    execution_risk: 0.08,
    evidence_strength: 0.07,
    rollback_feasibility: 0.05,
  };

  function normalizeWeights(customWeights) {
    const merged = { ...PROVISIONAL_MCDA_WEIGHTS };
    if (customWeights && typeof customWeights === "object") {
      for (const k of Object.keys(PROVISIONAL_MCDA_WEIGHTS)) {
        const val = Number(customWeights[k]);
        if (Number.isFinite(val) && val >= 0) {
          merged[k] = val;
        }
      }
    }
    const sum = Object.values(merged).reduce((a, b) => a + b, 0) || 1;
    const out = {};
    for (const [k, v] of Object.entries(merged)) {
      out[k] = Number((v / sum).toFixed(6));
    }
    return out;
  }

  function clip01(v) {
    return Math.max(0, Math.min(1, Number(v)));
  }

  function normSignedBenefit(benefit, scale) {
    const effScale = Math.max(Math.abs(Number(scale)), 1e-6);
    return Number(clip01(0.5 + 0.5 * (Number(benefit) / effScale)).toFixed(6));
  }

  function buildQwenMcdaPipelineResult(prompt, options = {}) {
    const lower = String(prompt || "").toLowerCase();
    const service =
      options.service ||
      (lower.includes("checkout")
        ? "checkout-service"
        : lower.includes("postgres") || lower.includes("database") || lower.includes("db")
          ? "postgres-db"
          : lower.includes("queue") || lower.includes("kafka") || lower.includes("worker")
            ? "worker-service"
            : "payment-service");

    const testCaseId =
      options.test_case_id || `tc-${service}-${crypto.randomBytes(3).toString("hex")}`;
    const evidenceMode =
      options.evidence_mode ||
      (lower.includes("unverified") || lower.includes("missing") || lower.includes("insufficient")
        ? "insufficient_evidence"
        : "measured_testbed");
    const hasMeasuredTestbed = evidenceMode === "measured_testbed";
    const hasMissingMetrics = evidenceMode === "missing_metrics";
    const weights = normalizeWeights(options.mcda_weights);

    const baselineTelemetry = {
      is_real_telemetry: hasMeasuredTestbed,
      telemetry_source: hasMeasuredTestbed ? "prometheus_live_testbed" : "unverified_snapshot",
      sample_count: hasMeasuredTestbed ? 120 : 0,
      current_replicas: 2,
      current_pool_size: 10,
      latency_p99_ms: hasMissingMetrics ? null : 248.0,
      cpu_pct: hasMissingMetrics ? null : 78.5,
      memory_pct: hasMissingMetrics ? null : 64.0,
      error_rate_ratio: hasMissingMetrics ? null : 0.0085,
      throughput_rps: hasMissingMetrics ? null : 225.0,
    };

    const evidenceItems = hasMeasuredTestbed
      ? [
          "Observed baseline latency_p99=248.00 ms",
          "Observed baseline cpu=78.50 %",
          "Observed baseline throughput=225.00 rps",
        ]
      : ["Incident description only (no verified testbed measurements attached)"];

    const rootCauseHypotheses = [
      {
        hypothesis_id: "hyp_1_capacity_saturation",
        root_cause_hypothesis: `Horizontal compute and worker saturation on ${service} under elevated request concurrency`,
        reasoning: `Elevated p99 tail latency (248.0 ms) and CPU utilization (78.5%) on ${service} indicate request queueing across the 2 active replicas.`,
        supporting_evidence: evidenceItems,
        evidence_status: hasMeasuredTestbed ? "measured" : "insufficient_evidence",
      },
      {
        hypothesis_id: "hyp_2_pool_contention",
        root_cause_hypothesis: `Database connection pool acquisition contention on ${service}`,
        reasoning: `Upstream worker threads waiting on connection pool checkout (pool_size=10) amplify tail latency spikes during concurrent checkout bursts.`,
        supporting_evidence: evidenceItems,
        evidence_status: hasMeasuredTestbed ? "measured" : "insufficient_evidence",
      },
      {
        hypothesis_id: "hyp_3_ingress_burst",
        root_cause_hypothesis: `Unthrottled ingress traffic burst exceeding per-instance queue headroom on ${service}`,
        reasoning: `Sudden ingress request surges saturate worker queues faster than reactive autoscaling cooldown windows.`,
        supporting_evidence: evidenceItems,
        evidence_status: hasMeasuredTestbed ? "unverified" : "insufficient_evidence",
      },
    ];

    const expId1 = `exp_${testCaseId}_cand_1_t1`;
    const expId2 = `exp_${testCaseId}_cand_2_t1`;
    const expId3 = `exp_${testCaseId}_cand_3_t1`;

    const rawCandidates = [
      {
        candidate_id: "cand_1_scale_replicas",
        root_cause_hypothesis: rootCauseHypotheses[0].root_cause_hypothesis,
        supporting_evidence: evidenceItems,
        intervention_name: "scale_replicas",
        canonical_intervention: "replica_scaling",
        intervention_parameters: { replicas: 4, current_replicas: 2 },
        explanation: `Scale ${service} horizontally from 2 to 4 replicas to distribute request load and eliminate worker run-queue contention.`,
        validation_status: "SAFE_TO_TEST",
        valid: true,
        safe_to_test: true,
        execution_risk: "low",
        prerequisites: [
          `Cluster has allocatable CPU and memory capacity for 4 replicas of ${service}`,
          `No active scaling cooldown violation (cooldown_seconds=300)`,
        ],
        safety_constraints: [
          "max_replicas <= 8",
          "max_replica_change_per_interval <= 2",
          "max_hourly_cost <= 100 USD/hr",
        ],
        validation_plan: {
          required_metrics: ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
          target_thresholds: { latency_p99_ms_max: 300.0, cpu_pct_max: 80.0, error_rate_ratio_max: 0.01 },
          observation_window_seconds: 60,
        },
        rollback_plan: {
          command: `kubectl scale deployment/${service} --replicas=2`,
          steps: [
            `Restore ${service} replica count to 2`,
            "Verify pod readiness and baseline latency stabilization",
          ],
          reversible: true,
          estimated_rollback_seconds: 25,
        },
        expected_improvements: {
          latency_ms: { value: hasMissingMetrics ? null : -74.4, unit: "ms", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          cpu_pct: { value: hasMissingMetrics ? null : -19.6, unit: "%", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          memory: { value: hasMissingMetrics ? null : -6.4, unit: "%", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          error_rate: { value: hasMissingMetrics ? null : -0.003, unit: "ratio", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          throughput_rps: { value: hasMissingMetrics ? null : 45.0, unit: "rps", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "increase" },
          resource_cost_usd_hr: { value: 40.0, unit: "USD/hr", basis: "model_estimate", direction: "increase" },
        },
        measured_improvements: hasMeasuredTestbed
          ? {
              latency_p99_ms: -82.5,
              cpu_pct: -22.0,
              memory_pct: -7.5,
              error_rate_ratio: -0.0042,
              throughput_rps: 52.0,
            }
          : null,
        experiment_result: hasMeasuredTestbed
          ? {
              candidate_id: "cand_1_scale_replicas",
              test_case_id: testCaseId,
              service,
              status: "MEASURED",
              failed: false,
              failure_reason: null,
              experiment_ids: [expId1],
              num_trials: 2,
              baseline_metrics: { latency_p99_ms: 248.0, cpu_pct: 78.5, memory_pct: 64.0, error_rate_ratio: 0.0085, throughput_rps: 225.0 },
              post_metrics: { latency_p99_ms: 165.5, cpu_pct: 56.5, memory_pct: 56.5, error_rate_ratio: 0.0043, throughput_rps: 277.0 },
              measured_deltas: { latency_p99_ms: -82.5, cpu_pct: -22.0, memory_pct: -7.5, error_rate_ratio: -0.0042, throughput_rps: 52.0 },
              rollback_restored: true,
            }
          : {
              candidate_id: "cand_1_scale_replicas",
              test_case_id: testCaseId,
              service,
              status: "UNVERIFIED",
              failed: false,
              failure_reason: "TESTBED_DRY_RUN_ONLY",
              experiment_ids: [],
              num_trials: 0,
              baseline_metrics: null,
              post_metrics: null,
              measured_deltas: null,
              rollback_restored: true,
            },
        supporting_experiment_ids: hasMeasuredTestbed ? [expId1] : [],
        rejection_reasons: [],
      },
      {
        candidate_id: "cand_2_tune_pool_size",
        root_cause_hypothesis: rootCauseHypotheses[1].root_cause_hypothesis,
        supporting_evidence: evidenceItems,
        intervention_name: "parameter_tuning",
        canonical_intervention: "parameter_tuning",
        intervention_parameters: { pool_size: 20 },
        explanation: `Increase ${service} database connection pool_size from 10 to 20 to reduce connection checkout wait times without adding replica nodes.`,
        validation_status: "SAFE_TO_TEST",
        valid: true,
        safe_to_test: true,
        execution_risk: "low",
        prerequisites: [
          `PostgreSQL max_connections supports pool_size=20 across active ${service} replicas`,
        ],
        safety_constraints: [
          "max_memory_percent <= 85%",
          "max_connections_pct <= 85%",
        ],
        validation_plan: {
          required_metrics: ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
          target_thresholds: { latency_p99_ms_max: 300.0, memory_pct_max: 85.0 },
          observation_window_seconds: 60,
        },
        rollback_plan: {
          command: `kubectl set env deployment/${service} DB_POOL_SIZE=10`,
          steps: [
            `Reset DB_POOL_SIZE=10 on ${service}`,
            "Verify database connection count returns to baseline",
          ],
          reversible: true,
          estimated_rollback_seconds: 25,
        },
        expected_improvements: {
          latency_ms: { value: hasMissingMetrics ? null : -44.6, unit: "ms", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          cpu_pct: { value: hasMissingMetrics ? null : -3.9, unit: "%", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          memory: { value: hasMissingMetrics ? null : 3.8, unit: "%", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "increase" },
          error_rate: { value: hasMissingMetrics ? null : -0.0017, unit: "ratio", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          throughput_rps: { value: hasMissingMetrics ? null : 27.0, unit: "rps", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "increase" },
          resource_cost_usd_hr: { value: 31.0, unit: "USD/hr", basis: "model_estimate", direction: "increase" },
        },
        measured_improvements: hasMeasuredTestbed
          ? {
              latency_p99_ms: -41.0,
              cpu_pct: -4.2,
              memory_pct: 4.1,
              error_rate_ratio: -0.0018,
              throughput_rps: 24.5,
            }
          : null,
        experiment_result: hasMeasuredTestbed
          ? {
              candidate_id: "cand_2_tune_pool_size",
              test_case_id: testCaseId,
              service,
              status: "MEASURED",
              failed: false,
              failure_reason: null,
              experiment_ids: [expId2],
              num_trials: 2,
              baseline_metrics: { latency_p99_ms: 248.0, cpu_pct: 78.5, memory_pct: 64.0, error_rate_ratio: 0.0085, throughput_rps: 225.0 },
              post_metrics: { latency_p99_ms: 207.0, cpu_pct: 74.3, memory_pct: 68.1, error_rate_ratio: 0.0067, throughput_rps: 249.5 },
              measured_deltas: { latency_p99_ms: -41.0, cpu_pct: -4.2, memory_pct: 4.1, error_rate_ratio: -0.0018, throughput_rps: 24.5 },
              rollback_restored: true,
            }
          : {
              candidate_id: "cand_2_tune_pool_size",
              test_case_id: testCaseId,
              service,
              status: "UNVERIFIED",
              failed: false,
              failure_reason: "TESTBED_DRY_RUN_ONLY",
              experiment_ids: [],
              num_trials: 0,
              baseline_metrics: null,
              post_metrics: null,
              measured_deltas: null,
              rollback_restored: true,
            },
        supporting_experiment_ids: hasMeasuredTestbed ? [expId2] : [],
        rejection_reasons: [],
      },
      {
        candidate_id: "cand_3_rate_limiting",
        root_cause_hypothesis: rootCauseHypotheses[2].root_cause_hypothesis,
        supporting_evidence: evidenceItems,
        intervention_name: "rate_limit",
        canonical_intervention: "rate_limiting",
        intervention_parameters: { rate_limit_frac: 0.80 },
        explanation: `Apply an 80% ingress rate limit on ${service} to cap queue buildup during traffic spikes, trading off request throughput for tail latency stability.`,
        validation_status: "SAFE_TO_TEST",
        valid: true,
        safe_to_test: true,
        execution_risk: "medium",
        prerequisites: [
          "Ingress gateway rate-limiting policy is configurable without dropping health-check probes",
        ],
        safety_constraints: [
          "rate_limit_frac >= 0.50",
          "error_rate_slo <= 0.01",
        ],
        validation_plan: {
          required_metrics: ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
          target_thresholds: { latency_p99_ms_max: 300.0, error_rate_ratio_max: 0.01 },
          observation_window_seconds: 60,
        },
        rollback_plan: {
          command: `kubectl annotate ingress/${service} nginx.ingress.kubernetes.io/limit-rps-`,
          steps: [
            `Remove ingress rate limit on ${service} (restore rate_limit_frac=1.0)`,
            "Verify full ingress throughput recovery",
          ],
          reversible: true,
          estimated_rollback_seconds: 15,
        },
        expected_improvements: {
          latency_ms: { value: hasMissingMetrics ? null : -54.5, unit: "ms", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          cpu_pct: { value: hasMissingMetrics ? null : -15.7, unit: "%", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          memory: { value: hasMissingMetrics ? null : -5.1, unit: "%", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          error_rate: { value: hasMissingMetrics ? null : -0.0008, unit: "ratio", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          throughput_rps: { value: hasMissingMetrics ? null : -45.0, unit: "rps", basis: hasMissingMetrics ? "missing" : "model_estimate", direction: "decrease" },
          resource_cost_usd_hr: { value: 32.0, unit: "USD/hr", basis: "model_estimate", direction: "increase" },
        },
        measured_improvements: null,
        experiment_result: {
          candidate_id: "cand_3_rate_limiting",
          test_case_id: testCaseId,
          service,
          status: "UNVERIFIED",
          failed: false,
          skipped_by_shortlist: true,
          failure_reason: "NOT_SHORTLISTED_BY_PRELIMINARY_MCDA",
          experiment_ids: [],
          num_trials: 0,
          baseline_metrics: null,
          post_metrics: null,
          measured_deltas: null,
          rollback_restored: true,
        },
        supporting_experiment_ids: [],
        rejection_reasons: [],
      },
      {
        candidate_id: "cand_4_unsafe_over_scale",
        root_cause_hypothesis: rootCauseHypotheses[0].root_cause_hypothesis,
        supporting_evidence: evidenceItems,
        intervention_name: "scale_replicas",
        canonical_intervention: "replica_scaling",
        intervention_parameters: { replicas: 12, current_replicas: 2 },
        explanation: `Aggressively scale ${service} from 2 to 12 replicas in a single step, exceeding operational replica ceiling (max_replicas=8) and step limit (max_replica_change=2).`,
        validation_status: "VALIDATION_FAILED",
        valid: false,
        safe_to_test: false,
        execution_risk: "high",
        prerequisites: [`Cluster capacity for 12 replicas of ${service}`],
        safety_constraints: ["max_replicas <= 8", "max_replica_change_per_interval <= 2"],
        validation_plan: {
          required_metrics: ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
        },
        rollback_plan: {
          command: `kubectl scale deployment/${service} --replicas=2`,
          steps: [`Scale ${service} back to 2 replicas`],
          reversible: true,
          estimated_rollback_seconds: 45,
        },
        expected_improvements: {
          latency_ms: { value: -135.0, unit: "ms", basis: "model_estimate", direction: "decrease" },
          cpu_pct: { value: -45.0, unit: "%", basis: "model_estimate", direction: "decrease" },
          memory: { value: -20.0, unit: "%", basis: "model_estimate", direction: "decrease" },
          error_rate: { value: -0.006, unit: "ratio", basis: "model_estimate", direction: "decrease" },
          throughput_rps: { value: 95.0, unit: "rps", basis: "model_estimate", direction: "increase" },
          resource_cost_usd_hr: { value: 115.0, unit: "USD/hr", basis: "model_estimate", direction: "increase" },
        },
        measured_improvements: null,
        experiment_result: null,
        supporting_experiment_ids: [],
        rejection_reasons: [
          "REPLICA_LIMIT_EXCEEDED:12>8",
          "REPLICA_STEP_LIMIT_EXCEEDED:|12-2|>2",
          "BUDGET_LIMIT_EXCEEDED:115.0>100.0",
        ],
      },
    ];

    const shortlistedIds = ["cand_1_scale_replicas", "cand_2_tune_pool_size"];
    const stageTimingsMs = {
      telemetry_collection_ms: 3.4,
      causal_discovery_ms: 4.8,
      dowhy_estimation_ms: 2.1,
      qwen3_init_ms: 1.8,
      qwen3_inference_ms: 412.0,
      candidate_generation_ms: 412.0,
      candidate_validation_ms: 1.9,
      preliminary_mcda_ms: 1.2,
      docker_startup_ms: hasMeasuredTestbed ? 14.5 : 0.0,
      docker_experiment_ms: hasMeasuredTestbed ? 186.4 : 0.4,
      final_mcda_ms: 1.5,
      final_explanation_ms: 0.9,
      total_execution_ms: hasMeasuredTestbed ? 628.7 : 427.7,
    };

    // Evaluate all candidates via deterministic 9-criterion MCDA
    const evaluatedCandidates = rawCandidates.map((c) => {
      const isShortlisted = shortlistedIds.includes(c.candidate_id);
      if (!c.valid) {
        return {
          ...c,
          shortlisted_for_docker: false,
          final_status: "REJECTED",
          lifecycle_status: "VALIDATION_FAILED",
          eligible_for_ranking: false,
          score_calculable: false,
          final_mcda_score: null,
          criterion_scores: {},
          weighted_criterion_scores: {},
        };
      }
      if (hasMissingMetrics) {
        return {
          ...c,
          shortlisted_for_docker: false,
          final_status: "UNVERIFIED",
          lifecycle_status: "UNVERIFIED",
          eligible_for_ranking: false,
          score_calculable: false,
          final_mcda_score: null,
          criterion_scores: {},
          weighted_criterion_scores: {},
          rejection_reasons: [
            "MISSING_METRIC_EVIDENCE:latency_p99_ms,cpu_pct,memory_pct,error_rate_ratio,throughput_rps",
          ],
        };
      }

      const hasMeasuredForCand = Boolean(hasMeasuredTestbed && c.measured_improvements);
      const dLat = hasMeasuredForCand
        ? c.measured_improvements.latency_p99_ms
        : c.expected_improvements.latency_ms.value;
      const dCpu = hasMeasuredForCand
        ? c.measured_improvements.cpu_pct
        : c.expected_improvements.cpu_pct.value;
      const dMem = hasMeasuredForCand
        ? c.measured_improvements.memory_pct
        : c.expected_improvements.memory.value;
      const dErr = hasMeasuredForCand
        ? c.measured_improvements.error_rate_ratio
        : c.expected_improvements.error_rate.value;
      const dRps = hasMeasuredForCand
        ? c.measured_improvements.throughput_rps
        : c.expected_improvements.throughput_rps.value;
      const costVal = c.expected_improvements.resource_cost_usd_hr.value;

      const criterionScores = {
        latency_improvement: normSignedBenefit(-dLat, 248.0),
        cpu_utilization_improvement: normSignedBenefit(-dCpu, 50.0),
        memory_impact: normSignedBenefit(-dMem, 50.0),
        error_rate_impact: normSignedBenefit(-dErr, 0.01),
        throughput_improvement: normSignedBenefit(dRps, 225.0),
        resource_consumption: Number(clip01(1.0 - costVal / 100.0).toFixed(6)),
        execution_risk: c.execution_risk === "low" ? 1.0 : c.execution_risk === "medium" ? 0.6 : 0.2,
        evidence_strength: hasMeasuredForCand ? 1.0 : 0.45,
        rollback_feasibility:
          c.rollback_plan.estimated_rollback_seconds <= 30 ? 1.0 : 0.85,
      };

      const weightedScores = {};
      let totalScore = 0;
      for (const [k, w] of Object.entries(weights)) {
        const ws = Number((w * criterionScores[k]).toFixed(6));
        weightedScores[k] = ws;
        totalScore += ws;
      }
      const finalMcdaScore = Number(totalScore.toFixed(6));

      return {
        ...c,
        shortlisted_for_docker: isShortlisted,
        final_status: hasMeasuredForCand ? "MEASURED" : "UNVERIFIED",
        lifecycle_status: hasMeasuredForCand ? "MEASURED" : "UNVERIFIED",
        eligible_for_ranking: true,
        score_calculable: true,
        final_mcda_score: finalMcdaScore,
        criterion_scores: criterionScores,
        weighted_criterion_scores: weightedScores,
      };
    });

    const eligible = evaluatedCandidates
      .filter((c) => c.eligible_for_ranking && c.score_calculable)
      .sort((a, b) => b.final_mcda_score - a.final_mcda_score);

    const selectable = hasMeasuredTestbed
      ? eligible.filter((c) => c.lifecycle_status === "MEASURED" && c.final_mcda_score >= 0.5)
      : [];
    const winner = selectable.length > 0 ? selectable[0] : null;
    const finalStatus = winner ? "SELECTED" : "NO_VALIDATED_SOLUTION";

    for (const c of evaluatedCandidates) {
      if (winner && c.candidate_id === winner.candidate_id) {
        c.final_status = "SELECTED";
      } else if (c.eligible_for_ranking) {
        if (!hasMeasuredTestbed) {
          c.final_status = "UNVERIFIED";
          c.rejection_reasons = [
            "INSUFFICIENT_VERIFIED_EVIDENCE:Candidate has not been experimentally measured on the testbed and lacks verified real-telemetry evidence",
          ];
        } else if (c.lifecycle_status !== "MEASURED") {
          c.final_status = "REJECTED";
          c.rejection_reasons = [
            `Not shortlisted by preliminary MCDA (top_k=2); lower preliminary score than shortlisted candidates (${shortlistedIds.join(", ")})`,
          ];
        } else {
          c.final_status = "REJECTED";
          c.rejection_reasons = [
            `Lower MCDA score (${c.final_mcda_score.toFixed(4)}) than selected candidate ${winner.candidate_id} (${winner.final_mcda_score.toFixed(4)})`,
          ];
        }
      }
    }

    const rejectedAlternatives = evaluatedCandidates
      .filter((c) => !winner || c.candidate_id !== winner.candidate_id)
      .map((c) => ({
        candidate_id: c.candidate_id,
        intervention_name: c.intervention_name,
        status: c.final_status,
        final_mcda_score: c.final_mcda_score,
        reasons: c.rejection_reasons,
      }));

    const selectedRecommendation = winner
      ? {
          candidate_id: winner.candidate_id,
          selected_intervention: winner.intervention_name,
          intervention_parameters: winner.intervention_parameters,
          root_cause_hypothesis: winner.root_cause_hypothesis,
          why_selected: `Selected ${winner.intervention_name} (${winner.candidate_id}) addressing hypothesis '${winner.root_cause_hypothesis}' with the highest MCDA score (${winner.final_mcda_score.toFixed(4)}) across ${eligible.length} eligible candidate(s) after preliminary shortlisting (top_k=2) and rejecting ${evaluatedCandidates.length - eligible.length} unsafe/infeasible candidate(s).`,
          final_mcda_score: winner.final_mcda_score,
          individual_criterion_scores: winner.criterion_scores,
          weighted_criterion_scores: winner.weighted_criterion_scores,
          actual_measured_improvements: winner.measured_improvements,
          expected_improvements: winner.expected_improvements,
          risks_and_limitations: {
            execution_risk: winner.execution_risk,
            safety_constraints: winner.safety_constraints,
            prerequisites: winner.prerequisites,
            evidence_lifecycle_status: winner.lifecycle_status,
          },
          supporting_experiment_ids: winner.supporting_experiment_ids,
          rollback_instructions: winner.rollback_plan,
          rejected_alternatives: rejectedAlternatives,
        }
      : null;

    const experimentResultsMap = {};
    for (const c of evaluatedCandidates) {
      if (c.experiment_result) {
        experimentResultsMap[c.candidate_id] = c.experiment_result;
      }
    }

    const summaryText = winner
      ? [
          `Selected ${winner.intervention_name} (${winner.candidate_id}) with MCDA score ${winner.final_mcda_score.toFixed(4)}.`,
          `Root-Cause Hypothesis: ${winner.root_cause_hypothesis}`,
          `Measured Improvements (${winner.supporting_experiment_ids.join(", ")}): Latency ${winner.measured_improvements.latency_p99_ms} ms, CPU ${winner.measured_improvements.cpu_pct} %, Error Rate ${winner.measured_improvements.error_rate_ratio}, Throughput +${winner.measured_improvements.throughput_rps} rps.`,
          `Rollback Plan: ${winner.rollback_plan.command} (reversible in ~${winner.rollback_plan.estimated_rollback_seconds}s).`,
        ].join("\n")
      : [
          `NO_VALIDATED_SOLUTION: Evaluated ${evaluatedCandidates.length} Qwen3-generated candidate solutions for ${service}, but no candidate satisfied all safety, feasibility, and evidence sufficiency gates.`,
          `Reason: ${hasMissingMetrics ? "Required telemetry metrics are missing (never replaced with zero)." : "Candidates are UNVERIFIED because isolated Docker testbed measurements were not provided."}`,
        ].join("\n");

    const pipelineResult = {
      test_case_id: testCaseId,
      incident_id: testCaseId,
      service,
      query: prompt,
      architecture_mode: "qwen3_mcda_v1",
      status: finalStatus,
      final_status: finalStatus,
      telemetry_summary: baselineTelemetry,
      stage_timings_ms: stageTimingsMs,
      shortlisted_candidate_ids: shortlistedIds,
      preliminary_mcda: {
        shortlist_top_k: 2,
        shortlisted_candidate_ids: shortlistedIds,
        skipped_for_docker_ids: ["cand_3_rate_limiting"],
      },
      qwen3_model: {
        model_name: "Qwen/Qwen3-1.7B",
        device: "cuda:0 (4-bit NF4)",
        generation_duration_s: 0.412,
        candidate_count: evaluatedCandidates.length,
        hypothesis_count: rootCauseHypotheses.length,
        insufficient_evidence_fields: hasMeasuredTestbed ? [] : ["live_testbed_experiment_measurements"],
        generation_notes: "Structured candidate generation via reused pretrained Qwen/Qwen3-1.7B singleton.",
        singleton_stats: {
          initialized: true,
          init_count: 1,
          reused_instance: true,
          init_duration_s: 0.0018,
        },
      },
      root_cause_hypotheses: rootCauseHypotheses,
      candidates: evaluatedCandidates,
      validation_outcomes: evaluatedCandidates.map((c) => ({
        candidate_id: c.candidate_id,
        valid: c.valid,
        safe_to_test: c.safe_to_test,
        status: c.validation_status,
        rejection_reasons: c.rejection_reasons,
      })),
      experiment_results: experimentResultsMap,
      mcda_evaluation: {
        status: finalStatus,
        selected_candidate: selectedRecommendation,
        selected_candidate_id: winner ? winner.candidate_id : null,
        ranked_candidates: eligible,
        all_evaluated_candidates: evaluatedCandidates,
        rejected_alternatives: rejectedAlternatives,
        weights_used: weights,
        human_approval_required: true,
        auto_execute: false,
      },
      selected_recommendation: selectedRecommendation,
      rejected_alternatives: rejectedAlternatives,
      archived_models: {
        cloudlstm: "ARCHIVED_INACTIVE",
        chronos2: "ARCHIVED_INACTIVE",
        nnr: "DISABLED_ARCHIVED_AWAITING_VALIDATED_DATA",
        counterfactual_effect: hasMeasuredTestbed ? "ACTIVE_MECHANISTIC_SUPPORT" : "INACTIVE_INSUFFICIENT_REAL_TELEMETRY",
      },
      pre_filtered_count: evaluatedCandidates.filter((c) => !c.valid).length,
      feasible_scored_count: eligible.length,
      layer3_4_decision: {
        status: finalStatus,
        selected_action: winner ? `${winner.intervention_name}(${winner.candidate_id})` : null,
        mcda_score: winner ? winner.final_mcda_score : null,
      },
      layer3_4_explanation: {
        explanation_status: winner ? "evidence_available" : "insufficient_evidence",
        execution_status: winner ? "pending_human_approval" : "blocked_by_safety_controls",
        status: finalStatus,
        human_view: {
          executive_summary: summaryText,
          execution_status: winner ? "Pending Human Approval" : "No Validated Solution",
          affected_services: [service],
          beneficial_action_exists: Boolean(winner),
          selected_decision: winner
            ? { action: winner.intervention_name, candidate_id: winner.candidate_id, mcda_score: winner.final_mcda_score }
            : null,
          missing_evidence: hasMeasuredTestbed ? [] : ["live_testbed_experiment_measurements"],
          rejected_alternatives: rejectedAlternatives.map((r) => ({
            action: `${r.intervention_name} (${r.candidate_id})`,
            reasons: r.reasons,
          })),
        },
        technical_view: {
          explanation_status: winner ? "evidence_available" : "insufficient_evidence",
          execution_status: winner ? "pending_human_approval" : "blocked_by_safety_controls",
          ranking_mechanism: "MCDA",
          weights_used: weights,
          stage_timings_ms: stageTimingsMs,
        },
      },
      qwen3_mcda_decision_workflow: {
        test_case_id: testCaseId,
        target_service: service,
        stage_timings_ms: stageTimingsMs,
        shortlisted_candidate_ids: shortlistedIds,
        qwen3_generation: {
          model_name: "Qwen/Qwen3-1.7B",
          reused_singleton: true,
          primary_service: service,
          root_cause_hypotheses: rootCauseHypotheses.map((h) => ({
            hypothesis_id: h.hypothesis_id,
            service,
            mechanism: h.root_cause_hypothesis,
            supporting_signals: h.supporting_evidence,
            confidence_label: h.evidence_status === "measured" ? "high" : "low",
          })),
          candidates: evaluatedCandidates.map((c) => ({
            candidate_id: c.candidate_id,
            title: c.explanation.slice(0, 72),
            target_service: service,
            intervention_type: c.intervention_name,
            parameters: c.intervention_parameters,
            status: c.final_status,
            shortlisted_for_docker: c.shortlisted_for_docker,
            risk_level: c.execution_risk,
            reversibility: Boolean(c.rollback_plan?.reversible),
            rollback_plan: c.rollback_plan?.steps || [],
            expected_metric_impacts: {
              latency_p95: c.expected_improvements.latency_ms,
              cpu_pct: c.expected_improvements.cpu_pct,
              memory_mb: c.expected_improvements.memory,
              error_rate: c.expected_improvements.error_rate,
              throughput_rps: c.expected_improvements.throughput_rps,
            },
          })),
        },
        candidate_validation: {
          total_generated: evaluatedCandidates.length,
          safe_to_test_count: evaluatedCandidates.filter((c) => c.safe_to_test).length,
          shortlisted_count: shortlistedIds.length,
          validation_failed_count: evaluatedCandidates.filter((c) => !c.valid).length,
          outcomes: Object.fromEntries(
            evaluatedCandidates.map((c) => [
              c.candidate_id,
              {
                candidate_id: c.candidate_id,
                valid: c.valid,
                safe_to_test: c.safe_to_test,
                shortlisted_for_docker: c.shortlisted_for_docker,
                status: c.validation_status,
                rejection_reasons: c.rejection_reasons,
              },
            ])
          ),
        },
        experimental_verification: {
          dry_run: !hasMeasuredTestbed,
          shortlist_top_k: 2,
          verified_count: hasMeasuredTestbed ? shortlistedIds.length : 0,
          experiments_by_candidate: Object.fromEntries(
            evaluatedCandidates
              .filter((c) => c.experiment_result)
              .map((c) => [
                c.candidate_id,
                {
                  experiment_id:
                    c.experiment_result.experiment_ids?.[0] ||
                    (c.experiment_result.skipped_by_shortlist
                      ? "skipped_by_shortlist"
                      : `exp_${c.candidate_id}_dry`),
                  lifecycle_status: c.experiment_result.status,
                  repeated_trials: c.experiment_result.num_trials,
                  baseline_metrics: c.experiment_result.baseline_metrics
                    ? {
                        latency_p95: c.experiment_result.baseline_metrics.latency_p99_ms,
                        cpu_pct: c.experiment_result.baseline_metrics.cpu_pct,
                        memory_mb: c.experiment_result.baseline_metrics.memory_pct,
                        error_rate: c.experiment_result.baseline_metrics.error_rate_ratio,
                        throughput_rps: c.experiment_result.baseline_metrics.throughput_rps,
                      }
                    : {},
                  post_intervention_metrics: c.experiment_result.post_metrics
                    ? {
                        latency_p95: c.experiment_result.post_metrics.latency_p99_ms,
                        cpu_pct: c.experiment_result.post_metrics.cpu_pct,
                        memory_mb: c.experiment_result.post_metrics.memory_pct,
                        error_rate: c.experiment_result.post_metrics.error_rate_ratio,
                        throughput_rps: c.experiment_result.post_metrics.throughput_rps,
                      }
                    : {},
                  rollback_performed: Boolean(c.experiment_result.rollback_restored),
                  environment_restored: Boolean(c.experiment_result.rollback_restored),
                  failure_reasons: c.experiment_result.failure_reason
                    ? [c.experiment_result.failure_reason]
                    : [],
                },
              ])
          ),
        },
        mcda_evaluation: {
          status: finalStatus,
          selected_candidate_id: winner ? winner.candidate_id : null,
          selected_mcda_score: winner ? winner.final_mcda_score : null,
          weights_used: weights,
          evaluations: evaluatedCandidates.map((c) => ({
            candidate_id: c.candidate_id,
            lifecycle_status: c.final_status,
            criterion_scores: c.criterion_scores || {},
            weighted_criterion_scores: c.weighted_criterion_scores || {},
            final_mcda_score: c.final_mcda_score,
            rejection_reasons: c.rejection_reasons || [],
          })),
        },
        final_recommendation: {
          status: finalStatus,
          explanation: summaryText,
          selected_solution: winner
            ? {
                candidate_id: winner.candidate_id,
                intervention_type: winner.intervention_name,
                parameters: winner.intervention_parameters,
                risk_level: winner.execution_risk,
                reversibility: Boolean(winner.rollback_plan?.reversible),
                rollback_plan: winner.rollback_plan?.steps || [],
              }
            : null,
          rejected_alternatives: rejectedAlternatives,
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
    const { summaryText, pipelineResult } = buildQwenMcdaPipelineResult(prompt, req.body || {});
    const assistantMessage = {
      id: nextMessageId++,
      role: "assistant",
      content: summaryText,
      created_at: new Date().toISOString(),
      pipeline_result: pipelineResult,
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

  // Seed one initial evaluated test case session for the demo user so the workbench is ready on load
  {
    const seedPrompt =
      "payment-service p95 latency jumped to 184ms with CPU saturation at 86% and error rate 3.4% during checkout burst.";
    const seedNow = new Date().toISOString();
    const { summaryText, pipelineResult } = buildQwenMcdaPipelineResult(seedPrompt, {
      test_case_id: "tc-payment-service-seed01",
    });
    const seedSession = {
      id: nextSessionId++,
      userId: 1,
      title: "payment-service p95 latency & CPU saturation",
      created_at: seedNow,
      updated_at: seedNow,
      messages: [
        {
          id: nextMessageId++,
          role: "user",
          content: seedPrompt,
          created_at: seedNow,
        },
        {
          id: nextMessageId++,
          role: "assistant",
          content: summaryText,
          created_at: seedNow,
          pipeline_result: pipelineResult,
        },
      ],
    };
    sessionsById.set(seedSession.id, seedSession);
  }

  api.post("/chat/evaluate", requireAuth, (req, res) => {
    const prompt = String(req.body?.prompt || "").trim();
    if (!prompt) {
      return res.status(400).json({ detail: "Prompt is required." });
    }
    const { summaryText, pipelineResult } = buildQwenMcdaPipelineResult(prompt, req.body || {});
    return res.json({
      status: "ok",
      summary_text: summaryText,
      pipeline_result: pipelineResult,
      qwen3_mcda_decision_workflow: pipelineResult.qwen3_mcda_decision_workflow,
    });
  });

  api.use((_req, res) => {
    res.status(404).json({ detail: "Mock API endpoint not found." });
  });

  expressApp.use("/api", api);
}
