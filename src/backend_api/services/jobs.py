from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4
import traceback

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ml-job")
_jobs: dict[str, dict] = {}
_lock = Lock()


def _run(job_id: str, fn, args, kwargs):
    with _lock:
        _jobs[job_id]["status"] = "running"
        _jobs[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
    try:
        result = fn(*args, **kwargs)
        with _lock:
            _jobs[job_id].update(status="completed", result=result)
    except Exception as exc:
        with _lock:
            _jobs[job_id].update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        with _lock:
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()


def submit_job(kind: str, fn, *args, **kwargs):
    job_id = uuid4().hex
    with _lock:
        _jobs[job_id] = {
            "job_id": job_id, "kind": kind, "status": "queued",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    _executor.submit(_run, job_id, fn, args, kwargs)
    return job_id


def get_job(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None
