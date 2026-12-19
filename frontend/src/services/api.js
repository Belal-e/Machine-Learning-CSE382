const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/backend_api";

export async function apiRequest(endpoint, options = {}) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    ...options,
    headers: { ...(options.body ? { "Content-Type": "application/json" } : {}), ...options.headers },
  });
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = typeof data === "object" && data !== null ? data.detail ?? JSON.stringify(data) : data;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

export const getModels = () => apiRequest("/models/");
export const getModel = (id) => apiRequest(`/models/${encodeURIComponent(id)}`);
export const getDatasetList = () => apiRequest("/data/");
export const getDatasetOverview = () => apiRequest("/data/overview");
export const getDatasetPreview = (limit = 25, offset = 0) => apiRequest(`/data/preview?limit=${limit}&offset=${offset}`);
export const getDatasetStatistics = () => apiRequest("/data/statistics");
export const getComparison = (task = "all") => apiRequest(`/comparison/?task=${task}`);
export const startTraining = (task) => apiRequest("/training/", { method: "POST", body: JSON.stringify({ task }) });
export const getTrainingJob = (id) => apiRequest(`/training/${id}`);
export const startTuning = (task, models = null) => apiRequest("/tuning/", { method: "POST", body: JSON.stringify({ task, models }) });
export const getTuningJob = (id) => apiRequest(`/tuning/${id}`);
export const makePrediction = (payload) => apiRequest("/predictions/", { method: "POST", body: JSON.stringify(payload) });
export const startClustering = (sample_size = 3000) => apiRequest("/clustering/run", { method: "POST", body: JSON.stringify({ sample_size }) });
export const getClusteringJob = (id) => apiRequest(`/clustering/jobs/${id}`);
export const getClusteringMetrics = (variant = "untuned") => apiRequest(`/clustering/metrics?variant=${variant}`);
export const getClusteringVisualizations = (variant = "untuned") => apiRequest(`/clustering/visualizations?variant=${variant}`);
export const getClusterSummaries = (algorithm, variant = "untuned") => apiRequest(`/clustering/summaries/${algorithm}?variant=${variant}`);
export const assetUrl = (path) => `${API_BASE_URL.replace(/\/backend_api$/, "")}${path}`;
