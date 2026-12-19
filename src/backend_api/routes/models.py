from pathlib import Path
import skops.io as sio
from fastapi import APIRouter, HTTPException

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_REGISTRY = {
    # ---------------- REGRESSION ----------------

    "linear_regression": {
        "name": "Linear Regression",
        "task": "regression",
        "algorithm": "Linear Regression",
        "model_path": "untuned/regression/linear_regression_untuned.skops",
        "transformer_path": "transformers/regression_transformer.skops",
        "supports_prediction": True
    },

    "knn_regression": {
        "name": "KNN Regression",
        "task": "regression",
        "algorithm": "K-Nearest Neighbors",
        "model_path": "untuned/regression/knn_regressor_untuned.skops",
        "transformer_path": "transformers/regression_transformer.skops",
        "supports_prediction": True
    },

    "random_forest_regression": {
        "name": "Random Forest Regression",
        "task": "regression",
        "algorithm": "Random Forest Regressor",
        "model_path": "untuned/regression/random_forest_regressor_untuned.skops",
        "transformer_path": "transformers/regression_transformer.skops",
        "supports_prediction": True
    },

    # ---------------- CLASSIFICATION ----------------

    "logistic_regression": {
        "name": "Logistic Regression",
        "task": "classification",
        "algorithm": "Logistic Regression",
        "model_path": "untuned/classification/logisitic_regression_classifier_untuned.skops",
        "transformer_path": "transformers/classification_transformer.skops",
        "supports_prediction": True
    },

    "knn_classification": {
        "name": "KNN Classification",
        "task": "classification",
        "algorithm": "K-Nearest Neighbors",
        "model_path": "untuned/classification/KNN_classifier_untuned.skops",
        "transformer_path": "transformers/classification_transformer.skops",
        "supports_prediction": True
    },

    "decision_tree_classification": {
        "name": "Decision Tree Classification",
        "task": "classification",
        "algorithm": "Decision Tree",
        "model_path": "untuned/classification/decision_tree_classifier_untuned.skops",
        "transformer_path": "transformers/classification_transformer.skops",
        "supports_prediction": True
    },

    # ---------------- CLUSTERING ----------------

    "kmeans": {
        "name": "K-Means",
        "task": "clustering",
        "algorithm": "K-Means",
        "model_path": "untuned/clustering/kmeans.skops",
        "transformer_path": "transformers/clustering_transformer.skops",
        "supports_prediction": False
    },

    "dbscan": {
        "name": "DBSCAN",
        "task": "clustering",
        "algorithm": "DBSCAN",
        "model_path": "untuned/clustering/dbscan.skops",
        "transformer_path": "transformers/clustering_transformer.skops",
        "supports_prediction": False
    },

    "agglomerative": {
        "name": "Agglomerative Clustering",
        "task": "clustering",
        "algorithm": "Agglomerative Clustering",
        "model_path": "untuned/clustering/agglomerative_sampled.skops",
        "transformer_path": "transformers/clustering_transformer.skops",
        "indices_path": "untuned/clustering/agglomerative_sample_indices.npy",
        "supports_prediction": False
    },

    # ---------------- TUNED REGRESSION PIPELINES ----------------
    "tuned_ridge_regression": {"name": "Tuned Ridge Regression", "task": "regression", "algorithm": "Ridge Regression", "model_path": "tuned/regression/ridge_tuned.skops", "transformer_path": None, "pipeline": True, "supports_prediction": True},
    "tuned_knn_regression": {"name": "Tuned KNN Regression", "task": "regression", "algorithm": "K-Nearest Neighbors", "model_path": "tuned/regression/knn_tuned.skops", "transformer_path": None, "pipeline": True, "supports_prediction": True},
    "tuned_random_forest_regression": {"name": "Tuned Random Forest Regression", "task": "regression", "algorithm": "Random Forest", "model_path": "tuned/regression/random_forest_tuned.skops", "transformer_path": None, "pipeline": True, "supports_prediction": True},
    "tuned_hist_gradient_boosting": {"name": "Tuned Hist Gradient Boosting", "task": "regression", "algorithm": "Histogram Gradient Boosting", "model_path": "tuned/regression/hist_gradient_boosting_tuned.skops", "transformer_path": None, "pipeline": True, "supports_prediction": True},

    # ---------------- TUNED CLASSIFICATION ----------------
    "tuned_logistic_regression": {"name": "Tuned Logistic Regression", "task": "classification", "algorithm": "Logistic Regression", "model_path": "tuned/classification/logistic_regression.skops", "transformer_path": "transformers/classification_transformer.skops", "supports_prediction": True},
    "tuned_knn_classification": {"name": "Tuned KNN Classification", "task": "classification", "algorithm": "K-Nearest Neighbors", "model_path": "tuned/classification/knn.skops", "transformer_path": "transformers/classification_transformer.skops", "supports_prediction": True},
    "tuned_decision_tree_classification": {"name": "Tuned Decision Tree Classification", "task": "classification", "algorithm": "Decision Tree", "model_path": "tuned/classification/decision_tree.skops", "transformer_path": "transformers/classification_transformer.skops", "supports_prediction": True},
    "tuned_random_forest_classification": {"name": "Tuned Random Forest Classification", "task": "classification", "algorithm": "Random Forest", "model_path": "tuned/classification/random_forest.skops", "transformer_path": "transformers/classification_transformer.skops", "supports_prediction": True},

    # ---------------- TUNED CLUSTERING ----------------
    "tuned_kmeans": {"name": "Tuned K-Means", "task": "clustering", "algorithm": "K-Means", "model_path": "tuned/clustering/kmeans.skops", "transformer_path": None, "supports_prediction": False},
    "tuned_dbscan": {"name": "Tuned DBSCAN", "task": "clustering", "algorithm": "DBSCAN", "model_path": "tuned/clustering/dbscan.skops", "transformer_path": None, "supports_prediction": False},
    "tuned_agglomerative": {"name": "Tuned Agglomerative Clustering", "task": "clustering", "algorithm": "Agglomerative Clustering", "model_path": "tuned/clustering/agglomerative_sampled.skops", "transformer_path": None, "indices_path": "tuned/clustering/agglomerative_sample_indices.npy", "supports_prediction": False},

}


def get_model_info(model_id: str) -> dict:
    """Retrieve model configuration."""

    if model_id not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model: {model_id}"
        )

    return MODEL_REGISTRY[model_id]


def get_artifact_path(relative_path: str) -> Path:
    """Resolve an artifact path safely within artifacts/."""

    root = ARTIFACTS_DIR.resolve()
    path = (root / relative_path).resolve()

    if not path.is_relative_to(root):
        raise HTTPException(
            status_code=400,
            detail="Invalid artifact path"
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Artifact not found: {relative_path}"
        )

    return path


def load_skops_model(path: Path):
    """
    Load a project-generated skops artifact.

    Only use this for artifacts whose origin you trust.
    """

    try:
        untrusted_types = sio.get_untrusted_types(file=path)

        return sio.load(
            path,
            trusted=untrusted_types
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load artifact {path.name}: {exc}"
        )


@router.get("/")
def list_models():
    """List all registered models and their availability."""

    models = []

    for model_id, config in MODEL_REGISTRY.items():

        model_path = ARTIFACTS_DIR / config["model_path"]
        transformer_path = ARTIFACTS_DIR / config["transformer_path"] if config.get("transformer_path") else None

        models.append({
            "id": model_id,
            "name": config["name"],
            "task": config["task"],
            "algorithm": config["algorithm"],
            "artifact_available": model_path.is_file(),
            "transformer_available": transformer_path.is_file() if transformer_path else bool(config.get("pipeline")),
            "supports_prediction": config["supports_prediction"]
        })

    return {
        "count": len(models),
        "models": models
    }


@router.get("/{model_id}")
def get_model(model_id: str):
    """Retrieve detailed information about a model."""

    config = get_model_info(model_id)

    model_path = ARTIFACTS_DIR / config["model_path"]
    transformer_path = ARTIFACTS_DIR / config["transformer_path"] if config.get("transformer_path") else None

    return {
        "id": model_id,
        "name": config["name"],
        "task": config["task"],
        "algorithm": config["algorithm"],
        "artifact_available": model_path.is_file(),
        "transformer_available": transformer_path.is_file() if transformer_path else bool(config.get("pipeline")),
        "supports_prediction": config["supports_prediction"],
        "model_file": config["model_path"],
        "transformer_file": config.get("transformer_path"),
        "pipeline": bool(config.get("pipeline", False))
    }
