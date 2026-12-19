import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity, BarChart3, Brain, Boxes, Database, FlaskConical, Gauge,
  LayoutDashboard, RefreshCw, Settings2,
} from "lucide-react";
import {
  assetUrl, getModels, getDatasetOverview, getDatasetPreview, getDatasetStatistics,
  getComparison, startTraining, getTrainingJob, startTuning, getTuningJob,
  makePrediction, startClustering, getClusteringJob, getClusteringMetrics,
  getClusteringVisualizations, getClusterSummaries,
} from "./services/api";
import "./index.css";
import InstallButton from "./InstallButton";

const NAV = [
  ["overview", "Overview", LayoutDashboard], ["dataset", "Dataset", Database],
  ["models", "Models", Brain], ["comparison", "Comparison", BarChart3],
  ["tuning", "Hyperparameter tuning", Settings2], ["predictions", "Predictions", Gauge],
  ["clustering", "Clustering", Boxes],
];

const INITIAL_BOOKING = {
  LeadTime: 45, ArrivalDateYear: 2017, ArrivalDateWeekNumber: 28, ArrivalDateDayOfMonth: 12,
  StaysInWeekendNights: 1, StaysInWeekNights: 3, Adults: 2, Children: 0, Babies: 0,
  TotalOfSpecialRequests: 1, ArrivalDateMonth: 7, Meal: "BB", Country: "PRT",
  MarketSegment: "Online TA", DistributionChannel: "TA/TO", ReservedRoomType: "A",
  DepositType: "No Deposit", Agent: "9", CustomerType: "Transient", IsRepeatedGuest: 0,
  PreviousCancellations: 0, PreviousBookingsNotCanceled: 0, RequiredCarParkingSpaces: 0,
  BookingChanges: 0, DaysInWaitingList: 0, ADR: 100,
};
const NUMERIC_FIELDS = new Set(Object.keys(INITIAL_BOOKING).filter((key) => key !== "Meal" && key !== "Country" && key !== "MarketSegment" && key !== "DistributionChannel" && key !== "ReservedRoomType" && key !== "DepositType" && key !== "Agent" && key !== "CustomerType"));

function App() {
  const [page, setPage] = useState("overview");
  const [models, setModels] = useState([]);
  const [overview, setOverview] = useState(null);
  const [preview, setPreview] = useState(null);
  const [previewOffset, setPreviewOffset] = useState(0);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [statistics, setStatistics] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [clusterMetrics, setClusterMetrics] = useState(null);
  const [clusterImages, setClusterImages] = useState([]);
  const [clusterSummary, setClusterSummary] = useState(null);
  const [clusterAlgorithm, setClusterAlgorithm] = useState("kmeans");
  const [variant, setVariant] = useState("untuned");
  const [booking, setBooking] = useState(INITIAL_BOOKING);
  const [predictionTask, setPredictionTask] = useState("regression");
  const [selectedModel, setSelectedModel] = useState("linear_regression");
  const [prediction, setPrediction] = useState(null);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refreshModels = useCallback(async () => {
    const result = await getModels();
    setModels(result.models ?? []);
  }, []);

  const refreshDataset = useCallback(async () => {
    const [o, p, s] = await Promise.all([
      getDatasetOverview(),
      getDatasetPreview(25, 0),
      getDatasetStatistics(),
    ]);
    setOverview(o);
    setPreview(p);
    setPreviewOffset(0);
    setStatistics(s);
  }, []);

  async function loadDatasetPage(offset) {
    if (offset < 0 || (overview && offset >= overview.rows)) return;
    setPreviewLoading(true);
    setError("");
    try {
      const result = await getDatasetPreview(25, offset);
      setPreview(result);
      setPreviewOffset(offset);
    } catch (e) {
      setError(e.message);
    } finally {
      setPreviewLoading(false);
    }
  }

  const refreshComparison = useCallback(async () => setComparison(await getComparison()), []);

  const refreshClustering = useCallback(async (v = variant) => {
    const [m, images] = await Promise.all([getClusteringMetrics(v), getClusteringVisualizations(v)]);
    setClusterMetrics(m.metrics); setClusterImages(images.images ?? []);
    try { setClusterSummary(await getClusterSummaries(clusterAlgorithm, v)); } catch { setClusterSummary(null); }
  }, [variant, clusterAlgorithm]);

  const loadAll = useCallback(async () => {
    setError("");
    try { await Promise.all([refreshModels(), refreshDataset(), refreshComparison()]); }
    catch (e) { setError(e.message); }
  }, [refreshModels, refreshDataset, refreshComparison]);

  useEffect(() => { loadAll(); }, [loadAll]);
  useEffect(() => { if (page === "clustering") refreshClustering().catch((e) => setError(e.message)); }, [page, refreshClustering]);

  const availableModels = models.filter((m) => m.artifact_available ?? m.available);
  const taskCounts = useMemo(() => ({
    regression: models.filter((m) => m.task === "regression").length,
    classification: models.filter((m) => m.task === "classification").length,
    clustering: models.filter((m) => m.task === "clustering").length,
  }), [models]);
  const predictionModels = models.filter((m) => m.task === predictionTask && m.supports_prediction && m.artifact_available);

  useEffect(() => {
    if (predictionModels.length && !predictionModels.some((m) => m.id === selectedModel)) setSelectedModel(predictionModels[0].id);
  }, [predictionModels, selectedModel]);

  async function pollJob(id, kind) {
    const fetchStatus = kind === "training" ? getTrainingJob : kind === "tuning" ? getTuningJob : getClusteringJob;
    for (let i = 0; i < 2400; i += 1) {
      const current = await fetchStatus(id);
      setJob(current);
      if (["completed", "failed"].includes(current.status)) return current;
      await new Promise((resolve) => setTimeout(resolve, 1500));
    }
    throw new Error("The job is taking longer than expected. Check its status again later.");
  }

  async function runJob(kind, task) {
    setBusy(true); setError(""); setNotice(""); setJob(null);
    try {
      const started = kind === "training" ? await startTraining(task) : await startTuning(task);
      const finished = await pollJob(started.job_id, kind);
      if (finished.status === "failed") throw new Error(finished.error || "The job failed.");
      setNotice(`${kind === "training" ? "Training" : "Tuning"} completed successfully.`);
      await Promise.all([refreshModels(), refreshComparison()]);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function runPrediction(event) {
    event.preventDefault(); setBusy(true); setError(""); setPrediction(null);
    try {
      const result = await makePrediction({ model_id: selectedModel, records: [booking], include_probabilities: predictionTask === "classification" });
      setPrediction(result);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function runClustering() {
    setBusy(true); setError(""); setJob(null);
    try {
      const started = await startClustering(16000);
      const finished = await pollJob(started.job_id, "clustering");
      if (finished.status === "failed") throw new Error(finished.error || "Clustering failed.");
      setNotice("Clustering analysis completed.");
      await refreshClustering("untuned");
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function changeClusterAlgorithm(value) {
    setClusterAlgorithm(value);
    try { setClusterSummary(await getClusterSummaries(value, variant)); } catch { setClusterSummary(null); }
  }

  const title = NAV.find(([id]) => id === page)?.[1] ?? "Overview";
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div>
            <h4>CSE382 - Machine Learning</h4>
            <span>City Hotel Booking Demand</span>
          </div>
        </div>
        <nav>{NAV.map(([id, label, Icon]) => <button key={id} className={page === id ? "nav-item active" : "nav-item"} onClick={() => { setPage(id); setError(""); }}><Icon size={18} /><span>{label}</span></button>)}</nav>
        <InstallButton></InstallButton>
      </aside>
      <main className="main-content">
        <header className="topbar">
          <div>
            <h1>{title}</h1>
          </div>
          <button className="secondary-button" onClick={loadAll} disabled={busy}>
            <RefreshCw size={16} />
            Refresh data
          </button>
          </header>
        {error && <div className="alert error-alert">{error}</div>}
        {notice && <div className="alert success-alert">{notice}</div>}
        {job && <div className="job-strip">
          <div>
            <strong>{job.kind}</strong>
            <span>Job status: {job.status}</span>
          </div>{job.status === "failed" && 
            <small>{job.error}</small>}
            {job.status === "completed" && <span className="status-pill good">Completed</span>}
          </div>}

        {page === "overview" && <>
          <div className="stats-grid">
            <StatCard icon={<Brain />} label="Registered models" value={models.length} />
            <StatCard icon={<Activity />} label="Available artifacts" value={availableModels.length} />
            <StatCard icon={<Database />} label="Dataset rows" value={overview?.rows?.toLocaleString() ?? "—"} />
            <StatCard icon={<FlaskConical />} label="ML tasks" value={Object.values(taskCounts).filter(Boolean).length} />
          </div>
          <section className="panel">
            <div className="section-heading">
              <div>
                <h2>Available models</h2>
              </div>
              <button className="text-button" onClick={() => setPage("models")}>All →</button>
            </div>
            <ModelGrid models={models.slice(0, 6)} />
          </section>
        </>}

        {page === "dataset" && <>
          <div className="stats-grid compact-stats">
            <StatCard label="Rows" value={overview?.rows?.toLocaleString() ?? "—"} />
            <StatCard label="Columns" value={overview?.columns ?? "—"} />
            <StatCard label="Duplicate rows" value={overview?.duplicate_rows ?? "—"} />
            <StatCard label="Missing cells" value={overview?.missing_cells ?? "—"} />
          </div>
          <section className="panel">
            <div className="section-heading">
              <div>
                <p className="eyebrow">Source</p>
                <h2>{overview?.name ?? "Hotel booking dataset"}</h2>
              </div>
            </div>
            <p className="muted">Memory footprint: {overview?.memory_mb ?? "—"} MB</p>
            <div className="dataset-table-toolbar">
              <span className="muted">
                {overview?.rows
                  ? `Showing ${previewOffset + 1}–${Math.min(previewOffset + (preview?.count ?? 0), overview.rows)} of ${overview.rows.toLocaleString()} rows`
                  : "Loading dataset preview…"}
              </span>
              <div className="dataset-pagination">
                <button
                  className="secondary-button"
                  onClick={() => loadDatasetPage(previewOffset - 25)}
                  disabled={previewLoading || previewOffset === 0}
                >Previous</button>
                <button
                  className="secondary-button"
                  onClick={() => loadDatasetPage(previewOffset + 25)}
                  disabled={previewLoading || !overview || previewOffset + (preview?.count ?? 0) >= overview.rows}
                >Next</button>
              </div>
            </div>
            {previewLoading && <p className="muted">Loading rows…</p>}
            <DataTable rows={preview?.rows ?? []} columns={preview?.columns ?? []} />
          </section>
          <section className="panel">
            <h2>Numeric statistics</h2>
            <DataTable rows={statistics?.numeric ?? []} />
          </section>
          <section className="panel">
            <h2>Missing values</h2>{overview?.missing_by_column?.length ? <DataTable rows={overview.missing_by_column} /> : <p className="muted">No missing values were found in the source dataset.</p>}
          </section>
        </>}

        {page === "models" && <>
          <section className="panel">
            <div className="section-heading">
              <div>
                <h2>Train baseline models</h2>
                <p className="muted">Runs the existing project training classes and saves artifacts under artifacts/.</p>
              </div>
            </div>
            <div className="action-row">
              <button disabled={busy} onClick={() => runJob("training", "regression")}>Train regression</button>
              <button disabled={busy} onClick={() => runJob("training", "classification")}>Train classification</button>
            </div>
          </section>
          <section className="panel">
            <div className="section-heading">
              <div>
                <h2>Available models</h2>
              </div>
              <span className="muted">{availableModels.length} available</span>
            </div>
            <ModelGrid models={models} />
          </section>
        </>}

        {page === "comparison" && 
        <section className="panel">
          <div className="section-heading">
            <div>
              <h2>Model comparison results</h2>
              <p className="muted">Results are read from CSV reports generated by your training and tuning scripts.</p>
            </div>
            <button className="secondary-button" onClick={refreshComparison}>
              <RefreshCw size={15} />
              Reload
            </button>
          </div>{comparison ? Object.entries(comparison.results ?? {}).map(([task, reports]) => <div className="report-block" key={task}><h3>{task}</h3>{Object.entries(reports).map(([name, rows]) => <div key={name}><h4>{name}</h4><DataTable rows={rows} /></div>)}</div>) : <p className="muted">No comparison reports found yet. Train or tune models first.</p>}</section>
          }

        {page === "tuning" && <>
          <section className="panel">
            <p className="eyebrow">Hyperparameter Search</p>
            <h2>Run existing tuning workflows</h2>
            <p className="muted">These actions call your scripts in src/tuning. They can take several minutes depending on dataset size and search configuration.</p>
            <div className="action-row">
              <button disabled={busy} onClick={() => runJob("tuning", "regression")}>Tune regression</button>
              <button disabled={busy} onClick={() => runJob("tuning", "classification")}>Tune classification</button>
              <button disabled={busy} onClick={() => runJob("tuning", "clustering")}>Tune clustering</button>
            </div>
          </section>
          <section className="panel">
            <h2>Saved tuning reports</h2>{comparison ? Object.entries(comparison.results ?? {}).filter(([, reports]) => Object.keys(reports).some((n) => n.includes("tuning"))).map(([task, reports]) => <div className="report-block" key={task}><h3>{task}</h3>{Object.entries(reports).filter(([name]) => name.includes("tuning")).map(([name, rows]) => <div key={name}><h4>{name}</h4><DataTable rows={rows} /></div>)}</div>) : <p className="muted">No tuning reports found.</p>}</section>
        </>}

        {page === "predictions" && <>
          <section className="panel">
          <h2>Booking prediction</h2>
            <div className="form-toolbar">
              <label>Prediction task
                <select value={predictionTask} onChange={(e) => { setPredictionTask(e.target.value); setPrediction(null); }}>
                  <option value="regression">ADR regression</option>
                  <option value="classification">Cancellation classification</option>
                </select>
              </label>
              <label>Model
                <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>{predictionModels.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                </select>
              </label>
            </div>
            {!predictionModels.length && <div className="alert warning-alert">No available {predictionTask} model artifacts were found. Train the models or check the artifacts directory.</div>}
            <form onSubmit={runPrediction}>
              <div className="field-grid">{Object.entries(booking).map(([key, value]) => <label key={key}>{key}<input type={NUMERIC_FIELDS.has(key) ? "number" : "text"} step="any" value={value} onChange={(e) => setBooking((old) => ({ ...old, [key]: NUMERIC_FIELDS.has(key) ? (e.target.value === "" ? "" : Number(e.target.value)) : e.target.value }))} /></label>)}
              </div>
              <div className="action-row">
                <button type="submit" disabled={busy || !predictionModels.length}>Generate prediction</button>
              </div>
            </form>
          </section>
          {prediction && 
          <section className="panel result-panel">
            <p className="eyebrow">Result</p>
            <h2>{predictionTask === "regression" ? `Estimated ADR: ${Number(prediction.predictions?.[0]).toFixed(2)}` : `Cancellation: ${Number(prediction.predictions?.[0]) === 1 ? "Likely cancelled" : "Not cancelled"}`}</h2>
            {prediction.positive_class_probability && <p>Cancellation probability: {(prediction.positive_class_probability[0] * 100).toFixed(1)}%</p>}<pre>{JSON.stringify(prediction, null, 2)}</pre>
          </section>}
        </>}

        {page === "clustering" && <>
          <section className="panel">
            <div className="section-heading">
              <div>
                <p className="eyebrow">Unsupervised Learning</p>
                <h2>Clustering analysis</h2>
                <p className="muted">Run K-Means, DBSCAN, and sampled Agglomerative clustering using your existing implementation.</p>
              </div>
            </div>
            <div className="action-row">
              <button disabled={busy} onClick={runClustering}>Run clustering</button>
            </div>
            <div className="form-toolbar">
              <label>Results version
                <select value={variant} onChange={(e) => { setVariant(e.target.value); refreshClustering(e.target.value).catch((err) => setError(err.message)); }}>
                  <option value="untuned">Untuned</option>
                  <option value="tuned">Tuned</option>
                </select>
              </label>
              <label>Cluster summary
                <select value={clusterAlgorithm} onChange={(e) => changeClusterAlgorithm(e.target.value)}>
                  <option value="kmeans">K-Means</option>
                  <option value="dbscan">DBSCAN</option>
                  <option value="agglomerative">Agglomerative</option>
                </select>
              </label>
            </div>{clusterMetrics ? <DataTable rows={clusterMetrics} /> : <p className="muted">No clustering metrics are available yet.</p>}
          </section>
          <section className="panel">
            <h2>Cluster visualizations</h2>
            <div className="image-grid">{clusterImages.map((image) => <figure key={image.name}><img src={assetUrl(image.url)} alt={image.name} /><figcaption>{image.name.replaceAll("_", " ")}</figcaption></figure>)}</div>
            {!clusterImages.length && <p className="muted">No clustering plots found in outputs/clustering/{variant}/.</p>}
          </section>
          <section className="panel">
            <h2>{clusterAlgorithm} cluster summaries</h2>
            {clusterSummary?.numeric && <>
              <h3>Numeric medians</h3>
              <DataTable rows={clusterSummary.numeric} />
            </>}
            {clusterSummary?.categorical && <>
              <h3>Top categorical values</h3>
              <DataTable rows={clusterSummary.categorical} />
            </>}
            {!clusterSummary && 
              <p className="muted">Cluster summaries are not available yet.</p>}
          </section>
        </>}
      </main>
    </div>
  );
}

function StatCard({ icon, label, value }) { return <div className="stat-card">{icon && <div className="stat-icon">{icon}</div>}<div><p>{label}</p><strong>{value}</strong></div></div>; }
function ModelGrid({ models }) {
  if (!models.length) return <p className="muted">No models are registered.</p>;
  return <div className="model-grid">{models.map((model) => <article className="model-card" key={model.id}><div className="model-card-top"><h3>{model.name}</h3><span className={model.artifact_available ? "status-pill good" : "status-pill missing"}>{model.artifact_available ? "Artifact ready" : "Missing artifact"}</span></div><p>{model.algorithm}</p><div className="model-meta"><span>{model.task}</span><span>Transformer {model.transformer_available ? "ready" : "missing"}</span></div><small>{model.id}</small></article>)}</div>;
}
function DataTable({ rows, columns }) {
  if (!rows?.length) return <p className="muted">No rows to display.</p>;
  const keys = columns?.length ? columns : Object.keys(rows[0]);
  return <div className="table-wrap"><table><thead><tr>{keys.map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>{rows.map((row, i) => <tr key={i}>{keys.map((key) => <td key={key}>{typeof row[key] === "object" && row[key] !== null ? JSON.stringify(row[key]) : String(row[key] ?? "—")}</td>)}</tr>)}</tbody></table></div>;
}
export default App;
