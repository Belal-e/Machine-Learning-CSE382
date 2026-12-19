from typing import Any
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from src.backend_api.routes.models import (
    get_model_info,
    get_artifact_path,
    load_skops_model
)

from src.features.feature_engineering import (add_booking_features, get_regression_features, get_classification_features)

router = APIRouter()


class PredictionRequest(BaseModel):
    model_id: str = Field(
        ...,
        description="ID of the trained model"
    )

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1
    )

    include_probabilities: bool = False


def to_json(value):
    """Convert NumPy and pandas values to JSON-compatible values."""

    if isinstance(value, dict):
        return {
            str(key): to_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, np.ndarray)):
        return [to_json(item) for item in value]

    if isinstance(value, np.generic):
        return to_json(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if value is pd.NA or value is pd.NaT:
        return None

    return value


def load_model_and_transformer(config):
    """Load the selected model and its corresponding transformer."""

    model_path = get_artifact_path(config["model_path"])
    model = load_skops_model(model_path)

    if config.get("pipeline"):
        return model, None

    transformer_path = get_artifact_path(config["transformer_path"])
    transformer = load_skops_model(transformer_path)

    return model, transformer


def prepare_input(records, task):
    """Convert records into a DataFrame and remove target columns."""

    X = pd.DataFrame(records)

    if X.empty:
        raise HTTPException(
            status_code=400,
            detail="No input data provided"
        )

    if X.columns.has_duplicates:
        raise HTTPException(
            status_code=400,
            detail="Duplicate feature names are not allowed"
        )

    # Sparse predictor fields are optional in API input and represent a zero
    # count/flag when omitted.
    sparse_prediction_defaults = {
        "Babies": 0,
        "IsRepeatedGuest": 0,
        "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0,
        "RequiredCarParkingSpaces": 0,
    }
    for column, default in sparse_prediction_defaults.items():
        if column not in X.columns:
            X[column] = default

    # feature selection for regression and classification, still WIP
    if task == "regression":
        X = add_booking_features(X)

        # Untuned models are fitted with the sparse candidates.  Keep the same
        # feature contract for prediction so the transformer does not receive
        # a different column set than it saw during training.
        features = get_regression_features(include_sparse=True, include_engineered=True)

        missing = set(features) - set(X.columns)

        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required features: {missing}"
            )

        X = X[features]

    if task == "classification":
        X = add_booking_features(X)

        features = get_classification_features(include_sparse=False, include_engineered=True)

        missing = set(features) - set(X.columns)

        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required features: {missing}"
            )

        X = X[features]

    target = {
        "regression": "ADR",
        "classification": "IsCanceled"
    }.get(task)

    if target and target in X.columns:
        X = X.drop(columns=[target])

    return X


@router.post("/")
def generate_predictions(request: PredictionRequest):

    #Get model configuration
    config = get_model_info(request.model_id)

    #Check if model supports prediction and check classification for probability
    if not config["supports_prediction"]:
        raise HTTPException(
            status_code=409,
            detail=(
                f"{config['name']} does not support prediction "
                "on unseen records through the standard estimator API. "
                "Use the training-labels endpoint instead."
            )
        )
    if request.include_probabilities and config["task"] != "classification":
        raise HTTPException(
            status_code=400,
            detail="Probabilities are only available for classification."
        )

    X = prepare_input(request.records, config["task"])

    try:
        model, transformer = load_model_and_transformer(config)
        if config.get("pipeline"):
            # Tuned regression artifacts are complete sklearn pipelines:
            # feature engineering and preprocessing are performed internally.
            predictions = model.predict(pd.DataFrame(request.records))
            X_transformed = None
        else:
            X_transformed = transformer.transform(X)
            predictions = model.predict(X_transformed)

        response = {
            "model_id": request.model_id,
            "model_name": config["name"],
            "task": config["task"],
            "count": len(predictions),
            "predictions": to_json(predictions)
        }

        #Classification probabilities
        if request.include_probabilities:

            if not hasattr(model, "predict_proba"):
                raise HTTPException(
                    status_code=400,
                    detail="This model does not support predict_proba()."
                )

            probabilities = model.predict_proba(X_transformed)

            response["probabilities"] = to_json(probabilities)

            if hasattr(model, "classes_"):
                response["classes"] = to_json(model.classes_)

        #Clustering information
        if config["task"] == "clustering":
            unique_clusters = np.unique(predictions)

            response["cluster_count"] = len(unique_clusters)
            response["clusters"] = to_json(unique_clusters)

        return response

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid prediction input: {exc}"
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}"
        )


@router.get("/clustering/{model_id}/training-labels")
def get_training_labels(model_id: str):
    """
    Retrieve labels assigned to observations during clustering.

    KMeans, DBSCAN, and Agglomerative all expose labels_
    after fitting.
    """

    config = get_model_info(model_id)

    if config["task"] != "clustering":
        raise HTTPException(
            status_code=400,
            detail="This endpoint only supports clustering models."
        )

    try:
        model_path = get_artifact_path(config["model_path"])
        model = load_skops_model(model_path)

        if not hasattr(model, "labels_"):
            raise HTTPException(
                status_code=400,
                detail="The selected model has no fitted cluster labels."
            )

        labels = np.asarray(model.labels_)

        unique_clusters = np.unique(labels)

        cluster_sizes = {
            str(int(cluster)): int(np.count_nonzero(labels == cluster))
            for cluster in unique_clusters
        }

        return {
            "model_id": model_id,
            "model_name": config["name"],
            "count": len(labels),
            "labels": to_json(labels),
            "clusters": to_json(unique_clusters),
            "cluster_sizes": cluster_sizes,
            "noise_count": (
                int(np.count_nonzero(labels == -1))
                if config["algorithm"] == "DBSCAN"
                else 0
            )
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve clustering labels: {exc}"
        )
