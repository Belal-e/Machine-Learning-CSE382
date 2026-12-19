from pathlib import Path
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from src.backend_api.services.common import OUTPUTS_DIR
from src.backend_api.services.jobs import submit_job, get_job
from src.backend_api.services.ml_service import run_clustering
from src.backend_api.services.common import json_safe

router = APIRouter()


class ClusteringRequest(BaseModel):
    dataset: str | None = None
    sample_size: int = Field(default=16000, ge=2, le=30000)


@router.post("/run")
def start_clustering(request: ClusteringRequest):
    job_id = submit_job("clustering:run", run_clustering, request.dataset, request.sample_size)
    return {"job_id": job_id, "status": "queued"}


@router.get("/jobs/{job_id}")
def clustering_status(job_id: str):
    job = get_job(job_id)
    if not job or job["kind"] != "clustering:run":
        raise HTTPException(404, "Clustering job not found.")
    return job


@router.get("/metrics")
def clustering_metrics(variant: str = Query("untuned", pattern="^(untuned|tuned)$")):
    base = OUTPUTS_DIR / "clustering" / variant
    filename = "clustering_metrics.csv" if variant == "untuned" else "tuning_results.csv"
    path = base / filename
    if not path.is_file():
        raise HTTPException(404, f"Clustering metrics are not available: {path.relative_to(OUTPUTS_DIR)}")
    return {"variant": variant, "metrics": json_safe(pd.read_csv(path).to_dict(orient="records"))}


@router.get("/summaries/{algorithm}")
def cluster_summaries(algorithm: str, variant: str = Query("untuned", pattern="^(untuned|tuned)$")):
    if algorithm not in {"kmeans", "dbscan", "agglomerative"}:
        raise HTTPException(404, "Unknown clustering algorithm.")
    base = OUTPUTS_DIR / "clustering" / variant
    response = {"algorithm": algorithm, "variant": variant}
    for kind in ("numeric", "categorical"):
        path = base / f"{algorithm}_{kind}_summary.csv"
        response[kind] = json_safe(pd.read_csv(path).to_dict(orient="records")) if path.is_file() else None
    if response["numeric"] is None and response["categorical"] is None:
        raise HTTPException(404, "Cluster summaries are not available for this algorithm and variant.")
    return response


@router.get("/visualizations")
def clustering_visualizations(variant: str = Query("untuned", pattern="^(untuned|tuned)$")):
    base = OUTPUTS_DIR / "clustering" / variant
    if not base.is_dir():
        return {"variant": variant, "images": []}
    images = sorted(p.name for p in base.glob("*.png"))
    return {"variant": variant, "images": [{"name": name, "url": f"/backend_api/clustering/visualizations/{name}?variant={variant}"} for name in images]}


@router.get("/visualizations/{filename}")
def get_clustering_visualization(filename: str, variant: str = Query("untuned", pattern="^(untuned|tuned)$")):
    if Path(filename).name != filename or not filename.lower().endswith(".png"):
        raise HTTPException(400, "Invalid visualization filename.")
    path = OUTPUTS_DIR / "clustering" / variant / filename
    if not path.is_file():
        raise HTTPException(404, "Visualization not found.")
    return FileResponse(path, media_type="image/png")
