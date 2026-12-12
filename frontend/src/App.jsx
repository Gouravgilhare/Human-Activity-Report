import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  BrainCircuit,
  Camera,
  ChartNoAxesCombined,
  Database,
  History,
  LayoutDashboard,
  Play,
  RefreshCw,
  Square,
  Target,
  Video,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const initialStats = {
  total_samples: 0,
  total_sessions: 0,
  activities: { sitting: 0, standing: 0, walking: 0 },
};

const navigation = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Live Detection", icon: Video },
  { label: "Dataset", icon: Database },
  { label: "Model Metrics", icon: ChartNoAxesCombined },
  { label: "History", icon: History },
];

function parseMetricsReport(metrics) {
  const reportText = metrics?.report || "";
  const classes = ["sitting", "standing", "walking"];

  // 1. Parse Precision, Recall, F1-Score per class from scikit-learn classification_report
  const classMetrics = [];
  for (const cls of classes) {
    const regex = new RegExp(
      `^\\s*${cls}\\s+([0-9.]+)\\s+([0-9.]+)\\s+([0-9.]+)\\s+(\\d+)`,
      "im"
    );
    const match = reportText.match(regex);
    if (match) {
      classMetrics.push({
        activity: cls.charAt(0).toUpperCase() + cls.slice(1),
        precision: Math.round(parseFloat(match[1]) * 1000) / 10,
        recall: Math.round(parseFloat(match[2]) * 1000) / 10,
        f1: Math.round(parseFloat(match[3]) * 1000) / 10,
        support: parseInt(match[4], 10),
      });
    }
  }

  // 2. Parse Confusion Matrix rows (e.g. [[45  2  0] [ 1 50  1] [ 0  3 48]])
  let matrix = Array.isArray(metrics?.confusion_matrix)
    ? metrics.confusion_matrix
    : null;

  if (!matrix && reportText) {
    const cmSection = reportText.split(/confusion\s*matrix/i)[1] || reportText;
    const rowMatches = [...cmSection.matchAll(/\[\s*(\d+(?:\s+\d+)+)\s*\]/g)];
    if (rowMatches.length >= 2) {
      matrix = rowMatches.map((m) =>
        m[1].trim().split(/\s+/).map((n) => parseInt(n, 10))
      );
    }
  }

  return { classMetrics, matrix };
}

function StatCard({ icon: Icon, label, value, detail }) {
  return (
    <div className="rounded border border-[#3e3e42] bg-[#252526] p-4 shadow-sm">
      <div className="flex items-center justify-between gap-3 text-xs font-medium text-[#a0a0a0]">
        <span>{label}</span>
        <Icon size={17} className="text-[#378ef0]" />
      </div>
      <div className="mt-3 break-words text-2xl font-semibold tracking-tight text-[#f0f0f0]">
        {value}
      </div>
      <p className="mt-1.5 text-[11px] text-[#7a7a7a]">{detail}</p>
    </div>
  );
}

function Panel({ children, className = "" }) {
  return (
    <section
      className={`min-w-0 rounded border border-[#3e3e42] bg-[#252526] p-5 shadow-sm ${className}`}
    >
      {children}
    </section>
  );
}

function Detail({ label, value }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-[#363639] py-2.5 text-xs last:border-b-0">
      <span className="text-[#9e9e9e]">{label}</span>
      <strong className="break-words text-right font-medium text-[#e6e6e6]">
        {value}
      </strong>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState("Overview");
  const [online, setOnline] = useState(false);
  const [cameraRunning, setCameraRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("Connecting to Python backend...");
  const [stats, setStats] = useState(initialStats);
  const [metrics, setMetrics] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [history, setHistory] = useState([]);
  const [lastUpdated, setLastUpdated] = useState(null);

  const loadDashboard = useCallback(async (showConnectionMessage = false) => {
    try {
      const healthResponse = await fetch(`${API}/api/health`);
      if (!healthResponse.ok) {
        throw new Error(`Backend returned HTTP ${healthResponse.status}`);
      }
      const health = await healthResponse.json();
      setOnline(health.status === "online");
      setCameraRunning(Boolean(health.camera_running));
      if (showConnectionMessage) {
        setMessage("Python backend connected successfully.");
      }

      const endpointResults = await Promise.allSettled([
        fetch(`${API}/api/stats`),
        fetch(`${API}/api/metrics`),
        fetch(`${API}/api/history`),
        fetch(`${API}/api/prediction`),
      ]);

      const [statsResult, metricsResult, historyResult, predictionResult] =
        endpointResults;

      if (statsResult.status === "fulfilled" && statsResult.value.ok) {
        const result = await statsResult.value.json();
        setStats({
          ...initialStats,
          ...result,
          activities: result.activities ?? initialStats.activities,
        });
      }

      if (metricsResult.status === "fulfilled" && metricsResult.value.ok) {
        setMetrics(await metricsResult.value.json());
      }

      if (historyResult.status === "fulfilled" && historyResult.value.ok) {
        const result = await historyResult.value.json();
        setHistory(Array.isArray(result) ? result : result.items ?? []);
      }

      if (predictionResult.status === "fulfilled" && predictionResult.value.ok) {
        const result = await predictionResult.value.json();
        setPrediction(result?.activity ? result : null);
        if (result?.camera_running !== undefined) {
          setCameraRunning(Boolean(result.camera_running));
        }
      }

      setLastUpdated(new Date());
    } catch (error) {
      setOnline(false);
      setCameraRunning(false);
      setMessage(
        error?.message
          ? `Python backend unavailable: ${error.message}`
          : "Python backend is offline. Start the API to load live data."
      );
    }
  }, []);

  async function controlDetection(action) {
    setBusy(true);
    setMessage(`${action === "start" ? "Starting" : "Stopping"} detection...`);
    try {
      const response = await fetch(`${API}/api/detection/${action}`, {
        method: "POST",
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok || result.status === "error") {
        throw new Error(
          result.message || result.detail || "Detection request failed."
        );
      }
      setMessage(result.message || "Detection request accepted.");
      if (action === "start") setCameraRunning(true);
      if (action === "stop") setCameraRunning(false);
      await loadDashboard();
    } catch (error) {
      setMessage(error.message || "Could not contact the Python backend.");
    } finally {
      setBusy(false);
    }
  }

  // Standard 3s background sync for stats, metrics, and health
  useEffect(() => {
    loadDashboard(true);
    const interval = window.setInterval(() => loadDashboard(), 3000);
    return () => window.clearInterval(interval);
  }, [loadDashboard]);

  // Fast 400ms polling for real-time prediction label when camera is active
  useEffect(() => {
    if (!online || !cameraRunning) return;
    const fastPoll = window.setInterval(async () => {
      try {
        const res = await fetch(`${API}/api/prediction`);
        if (res.ok) {
          const data = await res.json();
          setPrediction(data?.activity ? data : null);
        }
      } catch {
        // Handled by main health poll
      }
    }, 400);
    return () => window.clearInterval(fastPoll);
  }, [online, cameraRunning]);

  const activities = useMemo(
    () =>
      Object.entries(stats.activities || {}).map(([activity, samples]) => ({
        activity: activity.charAt(0).toUpperCase() + activity.slice(1),
        samples: Number(samples) || 0,
      })),
    [stats.activities]
  );

  const accuracy =
    typeof metrics?.accuracy === "number"
      ? `${(metrics.accuracy * 100).toFixed(1)}%`
      : "—";

  const confidence =
    typeof prediction?.confidence === "number"
      ? `${(prediction.confidence * 100).toFixed(1)}%`
      : "—";

  const { classMetrics, matrix } = useMemo(
    () => parseMetricsReport(metrics),
    [metrics]
  );

  const matrixMax = useMemo(() => {
    if (!matrix) return 1;
    return Math.max(1, ...matrix.flat());
  }, [matrix]);

  return (
    <div className="min-h-screen bg-[#1e1e1e] text-[#e1e1e1] antialiased md:flex">
      {/* Photoshop-style Tool & Workspace Sidebar */}
      <aside className="flex w-full shrink-0 flex-col border-b border-[#383838] bg-[#262626] p-3.5 md:min-h-screen md:w-60 md:border-r md:border-b-0 md:p-4">
        <div className="flex items-center gap-3 border-b border-[#363639] px-1.5 pb-4 pt-1">
          <div className="grid size-10 place-items-center rounded bg-[#1473e6] text-white shadow-inner">
            <BrainCircuit size={22} />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight text-white">
              HAR Studio
            </h1>
            <p className="mt-0.5 text-[11px] text-[#9a9a9a]">
              Activity Workspace
            </p>
          </div>
        </div>

        <p className="mb-2 mt-5 px-2 text-[10px] font-semibold uppercase tracking-[0.16em] text-[#7c7c7c]">
          Panels
        </p>

        <nav className="grid grid-cols-2 gap-1 md:grid-cols-1">
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              onClick={() => setPage(label)}
              className={`flex items-center gap-2.5 rounded px-3 py-2 text-left text-xs font-medium transition ${
                page === label
                  ? "bg-[#383838] text-white shadow-[inset_2px_0_0_#1473e6]"
                  : "text-[#b3b3b3] hover:bg-[#2f2f31] hover:text-white"
              }`}
            >
              <Icon
                size={16}
                className={page === label ? "text-[#378ef0]" : "text-[#8e8e8e]"}
              />
              {label}
            </button>
          ))}
        </nav>

        <div className="mt-5 rounded border border-[#3a3a3d] bg-[#1f1f20] p-3 md:mt-auto">
          <div className="flex items-center gap-2 text-xs font-medium text-[#e1e1e1]">
            {online ? (
              <Wifi size={14} className="text-[#378ef0]" />
            ) : (
              <WifiOff size={14} className="text-[#e38b29]" />
            )}
            {online ? "API Connected" : "API Disconnected"}
          </div>
          <p className="mt-1.5 text-[11px] text-[#8a8a8a]">
            {online ? "FastAPI service active" : "Start backend on :8000"}
          </p>
        </div>

        <p className="mt-3 px-1 text-[10px] text-[#6b6b6b]">
          HAR Studio v1.0 · Localhost
        </p>
      </aside>

      {/* Main Canvas Area */}
      <main className="mx-auto w-full max-w-[1600px] min-w-0 flex-1 p-4 sm:p-6 lg:p-8">
        <header className="mb-5 flex items-center justify-between gap-4 border-b border-[#333336] pb-4">
          <div>
            <p className="text-[11px] text-[#8e8e8e]">Workspace / {page}</p>
            <h2 className="mt-1 text-xl font-semibold tracking-tight text-white">
              {page}
            </h2>
            <p className="mt-1 text-[11px] text-[#787878]">
              {lastUpdated
                ? `Synced at ${lastUpdated.toLocaleTimeString()}`
                : "Waiting for first API response"}
            </p>
          </div>
          <button
            onClick={() => loadDashboard(true)}
            className="flex items-center gap-2 rounded border border-[#454549] bg-[#2d2d30] px-3 py-1.5 text-xs font-medium text-[#e1e1e1] transition hover:border-[#5a5a5f] hover:bg-[#37373b]"
          >
            <RefreshCw size={14} />
            Refresh
          </button>
        </header>

        {/* Status Bar */}
        <div
          className={`mb-5 flex items-center gap-2.5 rounded border px-3.5 py-2.5 text-xs ${
            online
              ? "border-[#2b4c73] bg-[#1d2b3a] text-[#9ecbff]"
              : "border-[#5c4326] bg-[#2d2318] text-[#f2b872]"
          }`}
        >
          <span
            className={`size-2 shrink-0 rounded-full ${
              online ? "bg-[#378ef0]" : "bg-[#e38b29]"
            }`}
          />
          <span>{message}</span>
        </div>

        {page === "Overview" && (
          <>
            <section className="mb-5 flex items-center justify-between gap-5 rounded border border-[#3e3e42] bg-gradient-to-r from-[#28282b] to-[#232325] p-6">
              <div>
                <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#378ef0]">
                  HUMAN ACTIVITY RECOGNITION
                </p>
                <h3 className="mt-2 max-w-xl text-2xl font-semibold tracking-tight text-white">
                  Understand movement in real time.
                </h3>
                <p className="mt-2 max-w-xl text-xs leading-5 text-[#9e9e9e]">
                  Monitor live webcam pose predictions, inspect dataset balance,
                  and evaluate your trained Random Forest classifier.
                </p>
              </div>
              <div className="hidden size-14 shrink-0 place-items-center rounded border border-[#3e3e42] bg-[#1e1e1e] text-[#378ef0] sm:grid">
                <Activity size={28} />
              </div>
            </section>

            <section className="mb-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
              <StatCard
                icon={Database}
                label="Dataset Samples"
                value={(stats.total_samples ?? 0).toLocaleString()}
                detail="Recorded pose frames"
              />
              <StatCard
                icon={LayoutDashboard}
                label="Sessions"
                value={(stats.total_sessions ?? 0).toLocaleString()}
                detail="Unique recording sessions"
              />
              <StatCard
                icon={Target}
                label="Test Accuracy"
                value={accuracy}
                detail="Saved model evaluation"
              />
              <StatCard
                icon={Activity}
                label="Current Activity"
                value={prediction?.activity || "Waiting"}
                detail={`Confidence: ${confidence}`}
              />
            </section>

            <section className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <Panel>
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      Live Detection
                    </h3>
                    <p className="mt-1 text-xs text-[#969696]">
                      Control the webcam activity recognizer
                    </p>
                  </div>
                  <span className="flex items-center gap-2 rounded border border-[#3a3a3e] bg-[#1d1d1f] px-2.5 py-1 text-[10px] font-semibold tracking-wider text-[#cccccc]">
                    <span
                      className={`size-2 rounded-full ${
                        cameraRunning ? "bg-[#378ef0]" : "bg-[#6e6e73]"
                      }`}
                    />
                    {cameraRunning ? "RUNNING" : online ? "READY" : "OFFLINE"}
                  </span>
                </div>

                {/* Dark Canvas Viewport */}
                <div className="relative mt-4 flex min-h-56 items-center justify-center overflow-hidden rounded border border-[#38383c] bg-[#141414]">
                  {cameraRunning ? (
                    <img
                      key="har-live-video"
                      src={`${API}/api/video`}
                      alt="Live webcam with pose detection"
                      className="absolute inset-0 h-full w-full object-contain"
                    />
                  ) : (
                    <div className="flex flex-col items-center p-6 text-center">
                      <Camera size={32} className="mb-2.5 text-[#378ef0]" />
                      <strong className="text-xs font-semibold text-[#e1e1e1]">
                        Camera is not running
                      </strong>
                      <p className="mt-1.5 max-w-xs text-[11px] leading-5 text-[#8c8c8c]">
                        Start detection to open your webcam and view real-time
                        pose classification.
                      </p>
                    </div>
                  )}
                  {cameraRunning && prediction && (
                    <div className="absolute bottom-3 left-3 rounded border border-[#3e3e42] bg-[#1e1e1e]/95 px-3 py-1.5 text-xs font-medium text-white shadow">
                      {prediction.activity} ·{" "}
                      <span className="text-[#378ef0]">{confidence}</span>
                    </div>
                  )}
                </div>

                <div className="mt-4 flex flex-wrap gap-2">
                  <button
                    disabled={!online || busy || cameraRunning}
                    onClick={() => controlDetection("start")}
                    className="flex items-center gap-2 rounded bg-[#1473e6] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#0d66d0] disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Play size={14} />{" "}
                    {busy ? "Please wait..." : "Start Detection"}
                  </button>
                  <button
                    disabled={!online || busy || !cameraRunning}
                    onClick={() => controlDetection("stop")}
                    className="flex items-center gap-2 rounded border border-[#454549] bg-[#2d2d30] px-4 py-2 text-xs font-medium text-[#e1e1e1] transition hover:bg-[#38383c] disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Square size={13} /> Stop
                  </button>
                </div>
              </Panel>

              <Panel>
                <div className="flex items-start justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      Dataset Distribution
                    </h3>
                    <p className="mt-1 text-xs text-[#969696]">
                      Number of recorded samples by activity
                    </p>
                  </div>
                  <Database size={17} className="text-[#8e8e8e]" />
                </div>

                <div className="mt-4 h-72 w-full">
                  {activities.length > 0 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={activities}
                        margin={{ top: 12, right: 8, left: -18, bottom: 0 }}
                      >
                        <CartesianGrid
                          stroke="#333337"
                          strokeDasharray="3 3"
                          vertical={false}
                        />
                        <XAxis
                          dataKey="activity"
                          tick={{ fill: "#a3a3a3", fontSize: 12 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <YAxis
                          tick={{ fill: "#a3a3a3", fontSize: 11 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <Tooltip
                          cursor={{ fill: "#2d2d30" }}
                          contentStyle={{
                            background: "#1e1e1e",
                            border: "1px solid #454549",
                            borderRadius: 4,
                            color: "#f0f0f0",
                            fontSize: 12,
                          }}
                        />
                        <Bar
                          dataKey="samples"
                          fill="#378ef0"
                          radius={[3, 3, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="grid h-full place-items-center text-xs text-[#7a7a7a]">
                      Dataset data will appear when the API is connected.
                    </div>
                  )}
                </div>
              </Panel>
            </section>
          </>
        )}

        {page === "Live Detection" && (
          <Panel>
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Live Activity Detection
                </h3>
                <p className="mt-1 text-xs text-[#969696]">
                  The Python backend controls the webcam and runs pose inference.
                </p>
              </div>
              <span className="rounded border border-[#3e3e42] bg-[#1e1e1e] px-3 py-1 text-xs font-medium text-[#d4d4d4]">
                {cameraRunning ? "Camera Running" : "Camera Stopped"}
              </span>
            </div>

            <div className="relative mt-4 flex aspect-video min-h-[480px] max-h-[78vh] w-full items-center justify-center overflow-hidden rounded border border-[#38383c] bg-[#121212] lg:min-h-[600px]">
              {cameraRunning ? (
                <img
                  src={`${API}/api/video`}
                  alt="Live webcam with pose detection"
                  className="absolute inset-0 h-full w-full object-contain"
                />
              ) : (
                <div className="p-6 text-center">
                  <Camera size={34} className="mx-auto mb-3 text-[#378ef0]" />
                  <p className="text-xs text-[#b0b0b0]">
                    Start detection to activate the webcam.
                  </p>
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              <button
                disabled={!online || busy || cameraRunning}
                onClick={() => controlDetection("start")}
                className="flex items-center gap-2 rounded bg-[#1473e6] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#0d66d0] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Play size={14} /> Start Detection
              </button>
              <button
                disabled={!online || busy || !cameraRunning}
                onClick={() => controlDetection("stop")}
                className="flex items-center gap-2 rounded border border-[#454549] bg-[#2d2d30] px-4 py-2 text-xs font-medium text-[#e1e1e1] transition hover:bg-[#38383c] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Square size={13} /> Stop
              </button>
            </div>

            <div className="mt-5 grid gap-3 sm:grid-cols-2">
              <Detail
                label="Prediction"
                value={prediction?.activity || "Waiting for prediction"}
              />
              <Detail label="Confidence" value={confidence} />
            </div>
          </Panel>
        )}

        {page === "Dataset" && (
          <Panel>
            <h3 className="text-sm font-semibold text-white">
              Dataset Overview
            </h3>
            <p className="mt-1 text-xs text-[#969696]">
              Recorded pose samples from your CSV file.
            </p>
            <div className="mt-4">
              <Detail
                label="Total samples"
                value={(stats.total_samples ?? 0).toLocaleString()}
              />
              <Detail
                label="Recording sessions"
                value={(stats.total_sessions ?? 0).toLocaleString()}
              />
              {activities.map((item) => (
                <Detail
                  key={item.activity}
                  label={`${item.activity} samples`}
                  value={item.samples.toLocaleString()}
                />
              ))}
            </div>
            {stats.error && (
              <p className="mt-4 text-xs text-[#f2b872]">{stats.error}</p>
            )}
          </Panel>
        )}

        {page === "Model Metrics" && (
          <div className="space-y-4">
            <Panel>
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    Model Evaluation
                  </h3>
                  <p className="mt-1 text-xs text-[#969696]">
                    Metrics loaded from reports/metrics.txt
                  </p>
                </div>
                <span className="rounded border border-[#2b4c73] bg-[#1d2b3a] px-3 py-1 text-xs font-semibold text-[#9ecbff]">
                  Test Accuracy: {accuracy}
                </span>
              </div>
              <div className="mt-4">
                <Detail label="Test accuracy" value={accuracy} />
                <Detail
                  label="Evaluation method"
                  value="Session-based (as recorded in report)"
                />
              </div>
            </Panel>

            {/* Graphs Grid: Per-Class Metrics + Confusion Matrix */}
            <section className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              <Panel>
                <div className="flex items-start justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      Class Performance (%)
                    </h3>
                    <p className="mt-1 text-xs text-[#969696]">
                      Precision, Recall, and F1-Score by activity
                    </p>
                  </div>
                  <ChartNoAxesCombined size={17} className="text-[#8e8e8e]" />
                </div>

                <div className="mt-4 h-72 w-full">
                  {classMetrics.length > 0 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={classMetrics}
                        margin={{ top: 12, right: 8, left: -18, bottom: 0 }}
                      >
                        <CartesianGrid
                          stroke="#333337"
                          strokeDasharray="3 3"
                          vertical={false}
                        />
                        <XAxis
                          dataKey="activity"
                          tick={{ fill: "#a3a3a3", fontSize: 12 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <YAxis
                          domain={[0, 100]}
                          tick={{ fill: "#a3a3a3", fontSize: 11 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <Tooltip
                          cursor={{ fill: "#2d2d30" }}
                          contentStyle={{
                            background: "#1e1e1e",
                            border: "1px solid #454549",
                            borderRadius: 4,
                            color: "#f0f0f0",
                            fontSize: 12,
                          }}
                        />
                        <Legend
                          wrapperStyle={{ fontSize: 11, color: "#b3b3b3" }}
                        />
                        <Bar
                          name="Precision %"
                          dataKey="precision"
                          fill="#378ef0"
                          radius={[3, 3, 0, 0]}
                        />
                        <Bar
                          name="Recall %"
                          dataKey="recall"
                          fill="#2eb88a"
                          radius={[3, 3, 0, 0]}
                        />
                        <Bar
                          name="F1-Score %"
                          dataKey="f1"
                          fill="#9d7be8"
                          radius={[3, 3, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="grid h-full place-items-center text-center text-xs text-[#7a7a7a]">
                      Run training to populate Precision, Recall, and F1-Score
                      bars.
                    </div>
                  )}
                </div>
              </Panel>

              <Panel>
                <div className="flex items-start justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      Confusion Matrix
                    </h3>
                    <p className="mt-1 text-xs text-[#969696]">
                      Actual rows vs. predicted columns
                    </p>
                  </div>
                  <Target size={17} className="text-[#8e8e8e]" />
                </div>

                {matrix && matrix.length > 0 ? (
                  <div className="mt-5 overflow-x-auto">
                    <table className="w-full border-collapse text-center text-xs">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-[11px] font-medium text-[#8e8e8e]">
                            Actual \ Pred
                          </th>
                          {["Sitting", "Standing", "Walking"]
                            .slice(0, matrix[0].length)
                            .map((label) => (
                              <th
                                key={label}
                                className="p-2 font-medium text-[#b3b3b3]"
                              >
                                {label}
                              </th>
                            ))}
                        </tr>
                      </thead>
                      <tbody>
                        {matrix.map((row, rIdx) => {
                          const rowLabels = ["Sitting", "Standing", "Walking"];
                          return (
                            <tr key={rIdx}>
                              <td className="p-2 text-left font-medium text-[#b3b3b3]">
                                {rowLabels[rIdx] || `Class ${rIdx}`}
                              </td>
                              {row.map((val, cIdx) => {
                                const intensity = val / matrixMax;
                                const isDiagonal = rIdx === cIdx;
                                const bg = isDiagonal
                                  ? `rgba(20, 115, 230, ${0.18 + intensity * 0.65})`
                                  : val > 0
                                    ? `rgba(227, 139, 41, ${0.15 + intensity * 0.5})`
                                    : "#1b1b1d";
                                return (
                                  <td
                                    key={cIdx}
                                    style={{ backgroundColor: bg }}
                                    className="border border-[#363639] p-3 font-mono text-sm font-semibold text-white"
                                  >
                                    {val}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="grid h-64 place-items-center text-center text-xs text-[#7a7a7a]">
                    Confusion matrix will appear once reports/metrics.txt is
                    generated.
                  </div>
                )}
              </Panel>
            </section>

            <Panel>
              <h3 className="text-sm font-semibold text-white">
                Raw Evaluation Report
              </h3>
              <pre className="mt-3 max-h-[360px] overflow-auto whitespace-pre-wrap break-words rounded border border-[#363639] bg-[#18181a] p-4 font-mono text-xs leading-5 text-[#d4d4d4] [scrollbar-color:#454549_#18181a] [scrollbar-width:thin]">
                {metrics?.report ||
                  "No evaluation report found yet. Run your training script to generate reports/metrics.txt."}
              </pre>
            </Panel>
          </div>
        )}

        {page === "History" && (
          <Panel>
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Prediction History
                </h3>
                <p className="mt-1 text-xs text-[#969696]">
                  Recent predictions from the running Python process ({history.length}{" "}
                  entries).
                </p>
              </div>
              <History size={17} className="text-[#8e8e8e]" />
            </div>

            {history.length === 0 ? (
              <div className="flex items-center gap-3 py-10 text-xs text-[#8e8e8e]">
                <History size={20} />
                No prediction history yet. Start detection and predictions will
                appear here.
              </div>
            ) : (
              <div className="mt-4 max-h-[480px] overflow-x-auto overflow-y-auto rounded border border-[#363639] [scrollbar-color:#454549_#1e1e1e] [scrollbar-width:thin]">
                <table className="w-full min-w-[420px] text-left text-xs">
                  <thead className="sticky top-0 z-10 bg-[#1e1e1e] text-[#9e9e9e] shadow-[0_1px_0_#3a3a3d]">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">Time</th>
                      <th className="px-3 py-2.5 font-medium">Activity</th>
                      <th className="px-3 py-2.5 text-right font-medium">
                        Confidence
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...history].reverse().map((item, index) => (
                      <tr
                        key={`${item.timestamp ?? item.time ?? "entry"}-${index}`}
                        className="border-b border-[#323235] transition hover:bg-[#2d2d30] last:border-b-0"
                      >
                        <td className="px-3 py-2.5 text-[#9a9a9a]">
                          {item.time ||
                            (item.timestamp
                              ? new Date(
                                  item.timestamp * 1000
                                ).toLocaleTimeString()
                              : "—")}
                        </td>
                        <td className="px-3 py-2.5 font-medium text-[#e8e8e8]">
                          {item.activity || "—"}
                        </td>
                        <td className="px-3 py-2.5 text-right font-medium text-[#378ef0]">
                          {typeof item.confidence === "number"
                            ? `${(item.confidence * 100).toFixed(1)}%`
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        )}

        <footer className="mt-7 flex flex-wrap justify-between gap-3 border-t border-[#333336] pt-4 text-[11px] text-[#757575]">
          <span>HAR Studio · Human Activity Recognition</span>
          <span>Local Python API · {online ? "Connected" : "Disconnected"}</span>
        </footer>
      </main>
    </div>
  );
}