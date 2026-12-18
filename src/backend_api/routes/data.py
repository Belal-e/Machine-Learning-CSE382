from fastapi import APIRouter
import pandas as pd

router = APIRouter()


@router.get("/")
def get_datasets():
    # Replace with your existing data module.
    return {
        "datasets": ["dataset1.csv", "dataset2.csv"]
    }


@router.get("/{dataset_name}")
def get_dataset(dataset_name: str):
    df = pd.read_csv(f"data/{dataset_name}")

    return {
        "columns": df.columns.tolist(),
        "data": df.head(100).to_dict(orient="records"),
        "rows": len(df)
    }