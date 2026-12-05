import { useCallback, useEffect, useState } from "react";
import { dashboardApi } from "../api/client";
import { ComingSoonPanel } from "../components/ComingSoonPanel";
import { KpiCards } from "../components/KpiCards";
import { Layout } from "../components/Layout";
import { PipelineStatus } from "../components/PipelineStatus";
import { TelemetryChart } from "../components/TelemetryChart";

export function DashboardPage() {
  const [activeTab, setActiveTab] = useState("overview");
  const [summary, setSummary] = useState(null);
  const [pipeline, setPipeline] = useState(null);
  const [series, setSeries] = useState([]);
  const [chatHealth, setChatHealth] = useState(null);
  const [statusFilter, setStatusFilter] = useState("all");
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const loadDashboard = useCallback(async (filter = statusFilter) => {
    setError("");
    try {
      const [summaryRes, metricsRes, chatRes] = await Promise.all([
        dashboardApi.getSummary(),
        dashboardApi.getMetrics(60, filter),
        dashboardApi.getChatHealth(),
      ]);
      setSummary(summaryRes.summary);
      setPipeline(metricsRes.pipeline || summaryRes.pipeline);
      setSeries(metricsRes.series || []);
      setChatHealth(chatRes);
    } catch (err) {
      setError(err.message || "Failed to load dashboard data.");
    } finally {
      setLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    loadDashboard(statusFilter);
  }, [loadDashboard, statusFilter]);

  const handleRefreshPipeline = async () => {
    setRefreshing(true);
    setError("");
    try {
      await dashboardApi.refreshPipeline();
      await loadDashboard(statusFilter);
    } catch (err) {
      setError(err.message || "Failed to refresh pipeline.");
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <Layout activeTab={activeTab} onTabChange={setActiveTab}>
      {error && <div className="error-banner">{error}</div>}

      {loading ? (
        <div className="card">Loading telemetry snapshot…</div>
      ) : (
        <>
          {(activeTab === "overview" || activeTab === "telemetry") && (
            <>
              {activeTab === "overview" && <KpiCards summary={summary} />}
              <PipelineStatus
                pipeline={pipeline}
                refreshing={refreshing}
                onRefresh={handleRefreshPipeline}
              />
              <TelemetryChart
                series={series}
                statusFilter={statusFilter}
                onStatusFilterChange={setStatusFilter}
              />
            </>
          )}

          {(activeTab === "overview" || activeTab === "causal-chat") && (
            <ComingSoonPanel chatHealth={chatHealth} />
          )}
        </>
      )}
    </Layout>
  );
}
