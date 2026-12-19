from fastapi import APIRouter, HTTPException, Query
from pathlib import Path
import pandas as pd
from src.backend_api.services.common import OUTPUTS_DIR, json_safe

router = APIRouter()

FILES = {
    "regression": ["regression/training_metrics.csv", "regression/tuning_results.csv", "regression/val_results.csv"],
    "classification": ["classification/training_metrics.csv", "classification/tuning_results.csv"],
    "clustering": ["clustering/untuned/clustering_metrics.csv", "clustering/tuned/tuning_results.csv"],
}


@router.get("/")
def get_comparison(task: str = Query("all", pattern="^(all|regression|classification|clustering)$")):
    tasks = FILES if task == "all" else {task: FILES[task]}
    results = {}
    for name, paths in tasks.items():
        results[name] = {}
        for relative in paths:
            path = OUTPUTS_DIR / relative
            if path.is_file():
                frame = pd.read_csv(path)
                results[name][Path(relative).name] = json_safe(frame.to_dict(orient="records"))
    return {"task": task, "results": results}
