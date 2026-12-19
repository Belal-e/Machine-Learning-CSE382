from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.backend_api.services.jobs import submit_job, get_job
from src.backend_api.services.ml_service import run_tuning

router = APIRouter()


class TuningRequest(BaseModel):
    task: str
    models: list[str] | None = None


@router.post("/")
def start_tuning(request: TuningRequest):
    if request.task not in {"regression", "classification", "clustering"}:
        raise HTTPException(422, "task must be regression, classification, or clustering.")
    job_id = submit_job(f"tuning:{request.task}", run_tuning, request.task, request.models)
    return {"job_id": job_id, "status": "queued", "message": f"{request.task.title()} tuning started."}


@router.get("/{job_id}")
def tuning_status(job_id: str):
    job = get_job(job_id)
    if not job or not job["kind"].startswith("tuning:"):
        raise HTTPException(404, "Tuning job not found.")
    return job
