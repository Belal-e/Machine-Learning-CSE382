from pathlib import Path
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from src.backend_api.services.common import DATA_DIR, DEFAULT_DATASET, json_safe

router = APIRouter()


def _dataset_path(name: str | None = None) -> Path:
    path = (DATA_DIR / name).resolve() if name else DEFAULT_DATASET.resolve()
    if not path.is_relative_to(DATA_DIR.resolve()):
        raise HTTPException(400, "Dataset path must remain inside data/.")
    if not path.is_file():
        raise HTTPException(404, f"Dataset not found: {path.name}")
    return path


@router.get("/")
def get_datasets():
    if not DATA_DIR.is_dir():
        return {"datasets": [], "message": "The data directory is not present."}
    files = sorted(p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.rglob("*.csv") if p.is_file())
    return {"datasets": files, "default": "Raw_data/H2.csv" if DEFAULT_DATASET.is_file() else None}


@router.get("/overview")
def dataset_overview(dataset: str | None = None):
    path = _dataset_path(dataset)
    frame = pd.read_csv(path)
    missing = frame.isna().sum()
    return {
        "name": path.name, "rows": int(len(frame)), "columns": int(len(frame.columns)),
        "memory_mb": round(float(frame.memory_usage(deep=True).sum() / 1024**2), 2),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_cells": int(missing.sum()),
        "missing_by_column": [{"column": str(k), "missing": int(v)} for k, v in missing.items() if v],
        "column_names": frame.columns.tolist(),
        "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
    }


@router.get("/preview")
def dataset_preview(dataset: str | None = None, limit: int = Query(25, ge=1, le=200), offset: int = Query(0, ge=0)):
    path = _dataset_path(dataset)
    frame = pd.read_csv(path, skiprows=range(1, offset + 1), nrows=limit)
    return {
        "columns": frame.columns.tolist(),
        "rows": json_safe(frame.to_dict(orient="records")),
        "count": len(frame),
        "offset": offset,
        "limit": limit,
    }


@router.get("/statistics")
def dataset_statistics(dataset: str | None = None):
    frame = pd.read_csv(_dataset_path(dataset))
    numeric = frame.select_dtypes(include="number").describe().replace({float("nan"): None})
    categorical = []
    for column in frame.select_dtypes(exclude="number").columns:
        counts = frame[column].fillna("<missing>").astype(str).value_counts().head(10)
        categorical.append({"column": column, "unique": int(frame[column].nunique(dropna=True)), "top_values": [{"value": str(k), "count": int(v)} for k, v in counts.items()]})
    return {"numeric": json_safe(numeric.reset_index(names="statistic").to_dict(orient="records")), "categorical": categorical}


@router.get("/{dataset_name:path}")
def get_dataset(dataset_name: str, limit: int = Query(100, ge=1, le=500)):
    frame = pd.read_csv(_dataset_path(dataset_name), nrows=limit)
    return {"columns": frame.columns.tolist(), "data": json_safe(frame.to_dict(orient="records")), "rows": len(frame)}
