from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from src.backend_api.services.jobs import submit_job, get_job
from src.backend_api.services.ml_service import train_task

router = APIRouter()


class TrainingRequest(BaseModel):
    task: str = Field(pattern="^(regression|classification|clustering)$")
    dataset: str | None = None


@router.post("/")
def start_training(request: TrainingRequest):
    if request.task == "clustering":
        raise HTTPException(400, "Use POST /clustering/run for clustering analysis.")
    job_id = submit_job(f"training:{request.task}", train_task, request.task, request.dataset)
    return {"job_id": job_id, "status": "queued", "message": f"{request.task.title()} training started."}


@router.get("/{job_id}")
def training_status(job_id: str):
    job = get_job(job_id)
    if not job or not job["kind"].startswith("training:"):
        raise HTTPException(404, "Training job not found.")
    return job
