from pathlib import Path
import json
import pandas as pd
import numpy as np
import skops.io as sio
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from src.backend_api.services.common import PROJECT_ROOT, DATA_DIR, ARTIFACTS_DIR, OUTPUTS_DIR, DEFAULT_DATASET, json_safe
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data, filter_train_outliers
from src.features.feature_engineering import add_booking_features, get_regression_features, get_classification_features, get_clustering_features


def dataset_path(dataset_name: str | None = None) -> Path:
    candidate = (DATA_DIR / dataset_name).resolve() if dataset_name else DEFAULT_DATASET.resolve()
    root = DATA_DIR.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Dataset path must remain inside the data directory.")
    if not candidate.is_file():
        raise FileNotFoundError(f"Dataset not found: {candidate.relative_to(PROJECT_ROOT)}")
    return candidate


def train_task(task: str, dataset_name: str | None = None):
    path = dataset_path(dataset_name)
    data, columns = clean(str(path))
    target = {"regression": "ADR", "classification": "IsCanceled"}[task]
    x_train, x_val, y_train, y_val = split_data(data, target, test_size=0.2, random_state=42)
    if task == "regression":
        x_train, y_train = filter_train_outliers(x_train, y_train, target_column=target, quantile=0.99)
        features = get_regression_features(include_sparse=True, include_engineered=True)
        from src.regression.regression import Regression
        fitted = Regression(x_train, y_train, columns, features=features, save=True)
        x_val_t = fitted.transformer.transform(add_booking_features(x_val)[features])
        rows = []
        for key, model in [
            ("linear_regression", fitted.linear_regression_model),
            ("knn_regression", fitted.KNN_regression_model),
            ("random_forest_regression", fitted.RandomForestRegressor_model),
        ]:
            pred = model.predict(x_val_t)
            mse = mean_squared_error(y_val, pred)
            rows.append({"model": key, "MAE": mean_absolute_error(y_val, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_val, pred)})
        output_dir = OUTPUTS_DIR / "regression"
    else:
        features = get_classification_features(include_sparse=False, include_engineered=True)
        from src.classification.classification import Classification
        fitted = Classification(x_train, y_train, columns, features=features, save=True)
        x_val_t = fitted.transformer.transform(add_booking_features(x_val)[features])
        rows = []
        models = [
            ("logistic_regression", fitted.logisitic_regression_model),
            ("knn_classification", fitted.KNN_classification_model),
            ("decision_tree_classification", fitted.DecisionTreeClassifier_model),
        ]
        for key, model in models:
            pred = model.predict(x_val_t)
            classes = list(model.classes_)
            positive_index = classes.index(1) if 1 in classes else min(1, len(classes)-1)
            prob = model.predict_proba(x_val_t)[:, positive_index]
            rows.append({"model": key, "Accuracy": accuracy_score(y_val, pred), "Precision": precision_score(y_val, pred, zero_division=0), "Recall": recall_score(y_val, pred, zero_division=0), "F1": f1_score(y_val, pred, zero_division=0), "ROC_AUC": roc_auc_score(y_val, prob) if y_val.nunique() > 1 else None})
        output_dir = OUTPUTS_DIR / "classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "training_metrics.csv", index=False)
    return {"task": task, "training_rows": len(x_train), "validation_rows": len(x_val), "features": features, "metrics": json_safe(results.to_dict(orient="records")), "artifacts_directory": str(ARTIFACTS_DIR.relative_to(PROJECT_ROOT))}


def run_tuning(task: str, names: list[str] | None = None):
    if task == "regression":
        from src.tuning import regression_tuning as module
        results, trials, models, x_val, y_val = module.tune_models(names)
        module.plot_results(results, trials)
        validation = module.evaluate_on_validation(models, results, x_val, y_val)
        return {"task": task, "results": json_safe(results.to_dict(orient="records")), "validation": json_safe(validation.to_dict(orient="records"))}
    if task == "classification":
        from src.tuning import classification_tuning as module
        results, trials, matrices = module.tune_models(names)
        # The existing plotter calls plt.show(); do not invoke it in a server process.
        return {"task": task, "results": json_safe(results.to_dict(orient="records")), "models_tuned": list(trials.keys())}
    if task == "clustering":
        from src.tuning import clustering_tuning as module
        results, trials, models = module.tune_models(names)
        module.plot_results(results, trials)
        return {"task": task, "results": json_safe(results.to_dict(orient="records")), "models_tuned": list(models.keys())}
    raise ValueError(f"Unsupported task: {task}")


def run_clustering(dataset_name: str | None = None, sample_size: int = 16000):
    path = dataset_path(dataset_name)
    data, columns = clean(str(path))
    data = add_booking_features(data)
    data, _ = filter_train_outliers(data, data["ADR"])
    features = get_clustering_features(include_engineered=True)
    from src.clustering.clustering import Clustering
    model = Clustering(data, columns, features, sample_size=sample_size)
    model.fit(kmeans=True, dbscan=True, agglomerative=True)
    model.savemodels(kmeans=True, dbscan=True, agglomerative=True)
    model.dbscan_k_distance_plot()
    model.agglomerative_dendrogram()
    model.pca_cluster_plot()
    model.wcss_elbow_plot()
    model.export_cluster_summaries("kmeans", model.kmeans_model.labels_)
    model.export_cluster_summaries("dbscan", model.dbscan_model.labels_)
    model.export_cluster_summaries("agglomerative", model.agglomerative_model.labels_, model.sample_indices)
    metrics = model.clustering_metrics()
    out = OUTPUTS_DIR / "clustering" / "untuned"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "clustering_metrics.csv", index=False)
    np.save(ARTIFACTS_DIR / "untuned" / "clustering" / "agglomerative_sample_indices.npy", model.sample_indices)
    return {"rows": len(data), "sampled_rows": len(model.sample_indices), "features": features, "metrics": json_safe(metrics.to_dict(orient="records"))}
