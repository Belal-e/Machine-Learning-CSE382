import os
import sys
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skops.io as skops

from scipy.stats import randint, uniform

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import ParameterSampler

from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import filter_train_outliers
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import add_booking_features, get_clustering_features
from src.clustering.clustering import Clustering

SEED = 42
N_ITER = 15

MODELS = {
    "kmeans": (
        KMeans(n_clusters=8, random_state=SEED, n_init=10),
        {
            "n_clusters": randint(3, 13),
            "init": ["k-means++", "random"],
            "n_init": randint(10, 31),
        },
    ),
    "dbscan": (
        DBSCAN(eps=1.8, min_samples=130),
        {
            "eps": uniform(0.5, 2.5),
            "min_samples": randint(20, 201),
        },
    ),
    "agglomerative": (
        AgglomerativeClustering(
            n_clusters=8,
            compute_distances=True,
            distance_threshold=None,
        ),
        {
            "n_clusters": randint(3, 13),
            "linkage": ["ward", "complete", "average"],
            "metric": ["euclidean"],
        },
    ),
}


def plain(value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def build_model(name, params=None):
    params = params or {}
    if name == "kmeans":
        return KMeans(random_state=SEED, **params)
    if name == "dbscan":
        return DBSCAN(**params)
    if name == "agglomerative":
        return AgglomerativeClustering(compute_distances=True, **params)
    raise ValueError(f"Unknown model: {name}")


def model_metrics(model, dataset_rows, name):
    labels = model.fit_predict(dataset_rows)
    labels = np.asarray(labels)

    if name == "dbscan":
        mask = labels != -1
        labels = labels[mask]
        dataset_rows = dataset_rows[mask]

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return None

    try:
        sil = silhouette_score(dataset_rows, labels)
        db = davies_bouldin_score(dataset_rows, labels)
    except ValueError:
        return None

    return {"silhouette": float(sil), "davies_bouldin": float(db), "clusters": int(len(unique_labels))}


def tune_models(names=None):
    names = names or list(MODELS)
    os.makedirs("artifacts/tuned/clustering", exist_ok=True)
    os.makedirs("outputs/clustering", exist_ok=True)

    cleaned_data, columns = clean(os.path.join("data", "Raw_data", "H2.csv"))
    cleaned_data = add_booking_features(cleaned_data)
    cleaned_data, _ = filter_train_outliers(cleaned_data, cleaned_data["ADR"])

    clustering_feature_names = get_clustering_features(include_engineered=True)
    transformer = Transformer(columns, clustering_feature_names)
    transformed = transformer.fit_transform(cleaned_data)
    #skops.dump(transformer, "artifacts/transformers/clustering_transformer.skops")

    if hasattr(transformed, "toarray"):
        all_dataset_rows = transformed.toarray()
    else:
        all_dataset_rows = np.asarray(transformed)

    agglomerative_sample_size = min(30000, len(all_dataset_rows))
    agglomerative_row_indices = np.random.default_rng(SEED).choice(
        len(all_dataset_rows),
        size=agglomerative_sample_size,
        replace=False,
    )
    agglomerative_sample_rows = all_dataset_rows[agglomerative_row_indices]

    rows = []
    best_params = {}
    all_results = {}
    best_models = {}

    for name in names:
        if name not in MODELS:
            raise ValueError(f"Model '{name}' is not defined in MODELS. Available models: {list(MODELS)}")

        baseline, search_space = MODELS[name]
        current_dataset_rows = (
            agglomerative_sample_rows
            if name == "agglomerative"
            else all_dataset_rows
        )

        print(f"\n=== {name} ===", flush=True)

        start = time.time()
        baseline_metrics = model_metrics(baseline, current_dataset_rows, name)
        baseline_time = time.time() - start

        if baseline_metrics is None:
            raise ValueError(f"The baseline {name} model did not produce at least two valid clusters.")

        trials = list(ParameterSampler(search_space, n_iter=N_ITER, random_state=SEED))
        trial_rows = []

        start = time.time()
        for rank, params in enumerate(trials, start=1):
            candidate = build_model(name, params)
            scores = model_metrics(candidate, current_dataset_rows, name)
            if scores is None:
                continue
            trial_rows.append({
                "rank": rank,
                "mean_test_score": scores["silhouette"],
                "std_test_score": 0.0,
                "params": {key: plain(value) for key, value in params.items()},
                "davies_bouldin": scores["davies_bouldin"],
                "clusters": scores["clusters"],
            })
        tune_time = time.time() - start

        if not trial_rows:
            raise ValueError(f"No valid hyperparameter combinations found for {name}.")

        trial_table = pd.DataFrame(trial_rows).sort_values(
            ["mean_test_score", "davies_bouldin"],
            ascending=[False, True],
        )
        trial_table["rank_test_score"] = range(1, len(trial_table) + 1)
        all_results[name] = trial_table

        best_row = trial_table.iloc[0]
        best = build_model(name, best_row["params"])
        best_metrics = model_metrics(best, current_dataset_rows, name)

        best_params[name] = best_row["params"]
        best_models[name] = best
        filename = "agglomerative_sampled.skops" if name == "agglomerative" else f"{name}.skops"
        skops.dump(best, f"artifacts/tuned/clustering/{filename}")

        rows.append({
            "model": name,
            "version": "baseline",
            "silhouette": baseline_metrics["silhouette"],
            "davies_bouldin": baseline_metrics["davies_bouldin"],
            "clusters": baseline_metrics["clusters"],
            "train_seconds": baseline_time,
        })
        rows.append({
            "model": name,
            "version": "tuned",
            "silhouette": best_metrics["silhouette"],
            "davies_bouldin": best_metrics["davies_bouldin"],
            "clusters": best_metrics["clusters"],
            "train_seconds": tune_time,
        })

        print(
            f"Silhouette: baseline {baseline_metrics['silhouette']:.4f}"
            f" -> tuned {best_metrics['silhouette']:.4f}"
        )
        print("Best params:", best_params[name])
        print("Top 5 combinations:\n", trial_table.head(5).to_string(index=False), flush=True)

    results = pd.DataFrame(rows).round(4)
    print("\n", results.to_string(index=False), flush=True)

    results.to_csv("outputs/clustering/tuned/tuning_results.csv", index=False)
    with open("outputs/clustering/tuned/best_params.json", "w") as file:
        json.dump(best_params, file, indent=2)

    profiling = Clustering(
        cleaned_data,
        columns,
        clustering_feature_names,
        sample_size=agglomerative_sample_size,
        random_state=SEED,
    )
    profiling.loadmodels(
        kmeans="kmeans" in best_models,
        dbscan="dbscan" in best_models,
        agglomerative="agglomerative" in best_models,
        best=True,
    )

    if "kmeans" in best_models:
        profiling.export_cluster_summaries(
            "kmeans",
            profiling.kmeans_model.labels_,
            output_dir="outputs/clustering/tuned",
        )

    if "dbscan" in best_models:
        profiling.export_cluster_summaries(
            "dbscan",
            profiling.dbscan_model.labels_,
            output_dir="outputs/clustering/tuned",
        )
        profiling.dbscan_k_distance_plot(best=True)

    if "agglomerative" in best_models:
        profiling.export_cluster_summaries(
            "agglomerative",
            profiling.agglomerative_model.labels_,
            profiling.sample_indices,
            output_dir="outputs/clustering/tuned",
        )
        profiling.agglomerative_dendrogram(best=True)

    profiling.pca_cluster_plot(best=True)

    return results, all_results, best_models


def plot_results(results, all_results):
    table = results.pivot(
        index="model",
        columns="version",
        values="silhouette",
    )[["baseline", "tuned"]]
    table.plot(kind="bar", rot=0)
    plt.ylabel("Silhouette score")
    plt.title("Baseline vs tuned (clustering)")
    plt.tight_layout()
    plt.savefig("outputs/clustering/tuned/baseline_vs_tuned_silhouette.png", dpi=150)
    plt.close()

    for name, tries in all_results.items():
        baseline = results[
            (results["model"] == name) & (results["version"] == "baseline")
        ]["silhouette"].iloc[0]
        scores = tries["mean_test_score"]

        plt.figure()
        plt.bar(range(1, len(tries) + 1), scores)
        plt.axhline(baseline, color="red", linestyle="--", label="baseline")
        plt.ylim(min(scores.min(), baseline) - 0.02, max(scores.max(), baseline) + 0.02)
        plt.xlabel("Combination (1 = best)")
        plt.ylabel("Silhouette score")
        plt.title(f"{name}: all {len(tries)} combinations tried")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"outputs/clustering/tuned/{name}_tuning_trials.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    selected_models = sys.argv[1:] or None
    tuning_results, tuning_trials, tuned_models = tune_models(selected_models)
    plot_results(tuning_results, tuning_trials)