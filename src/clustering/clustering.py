from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import os
import pandas as pd
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import filter_train_outliers
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import add_booking_features, get_clustering_features
import skops.io as sio
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram
from scipy.sparse import issparse

K = 8

class Clustering:
    filtered_features = []

    def __init__(self, x_train: pd.DataFrame, columns, features = None, sample_size: int = 20000, random_state: int = 42):
        if len(x_train) < 2:
            raise ValueError("At least two rows are required for agglomerative clustering.")
        if sample_size < 2:
            raise ValueError("sample_size must be at least 2.")
        self.x_train = x_train
        self.features = list(x_train.columns) if features is None else list(features)
        self.transformer = Transformer(columns, features)
        self.x_train_transformed = self.transformer.fit_transform(x_train)
        sio.dump(self.transformer, "artifacts/transformers/clustering_transformer.skops")

        sample_size = min(sample_size, len(x_train))
        self.sample_indices = np.random.default_rng(random_state).choice(
            len(x_train), size=sample_size, replace=False
        )

        self.kmeans_model = KMeans(n_clusters=K, random_state=random_state)
        self.dbscan_model = DBSCAN(eps=1.8, min_samples=130)
        self.agglomerative_model = AgglomerativeClustering(n_clusters=K, compute_distances=True, distance_threshold = None)

    def fit(self, kmeans: bool = False, dbscan: bool = False, agglomerative: bool = False):
        if kmeans:
            self.kmeans_model.fit(self.x_train_transformed)
        if dbscan:
            self.dbscan_model.fit(self.x_train_transformed)
        if agglomerative:    
            self.agglomerative_model.fit(self.x_train_transformed[self.sample_indices])
        

    def savemodels(self, kmeans: bool = False, dbscan: bool = False, agglomerative: bool = False):
        if kmeans:
            sio.dump(self.kmeans_model, "artifacts/untuned/clustering/dbscan.skops")
        if dbscan:
            sio.dump(self.dbscan_model, "artifacts/untuned/clustering/kmeans.skops")
        if agglomerative:   
            sio.dump(self.agglomerative_model, "artifacts/untuned/clustering/agglomerative_sampled.skops")
        

    def loadmodels(self, kmeans: bool = False, dbscan: bool = False, agglomerative: bool = False, best: bool = False):
        modelfolder = "tuned" if best else "untuned"
        if kmeans:
            filename = "kmeans.skops"
            path = os.path.join("artifacts", modelfolder, "clustering", filename)
            self.kmeans_model = sio.load(
                path,
                trusted=sio.get_untrusted_types(file=path),
            )
        if dbscan:
            filename = "dbscan.skops"
            path = os.path.join("artifacts", modelfolder, "clustering", filename)
            self.dbscan_model = sio.load(
                path,
                trusted=sio.get_untrusted_types(file=path),
            )
        if agglomerative:   
            filename = "agglomerative_sampled.skops"
            path = os.path.join("artifacts", modelfolder, "clustering", filename)
            self.agglomerative_model = sio.load(
                path,
                trusted=sio.get_untrusted_types(file=path),
            )
    
    def agglomerative_dendrogram(self, best: bool = False):
        counts = np.zeros(self.agglomerative_model.children_.shape[0])
        n_samples = len(self.agglomerative_model.labels_)
        
        for i, merge in enumerate(self.agglomerative_model.children_):
            current_count = 0
            for child_idx in merge:
                if child_idx < n_samples:
                    current_count += 1  # Leaf node (original sample)
                else:
                    current_count += counts[child_idx - n_samples]  # Previously merged cluster
            counts[i] = current_count

        linkage_matrix = np.column_stack(
            [self.agglomerative_model.children_, self.agglomerative_model.distances_, counts]
        ).astype(float)

        cluster_count = getattr(self.agglomerative_model, "n_clusters", K)
        threshold = 0.5 * (
            linkage_matrix[-(cluster_count - 1), 2]
            + linkage_matrix[-cluster_count, 2]
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        dendrogram(linkage_matrix, truncate_mode="level", p=5, ax=ax, color_threshold=threshold)
        ax.axhline(y=threshold, color="black", linestyle="--", linewidth=1.5)
        
        ax.set_title(f"Agglomerative Dendrogram ({n_samples} sampled rows)")
        ax.set_xlabel("Number of sampled rows in node")
        ax.set_ylabel("Distance")
        plt.tight_layout()
        output_dir = "outputs/clustering/tuned" if best else "outputs/clustering/untuned"
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, "dendrogram.png"), dpi=400, bbox_inches="tight")
        plt.close()
        #plt.show()

    def dbscan_k_distance_plot(self, best: bool = False):
        query_count = self.x_train_transformed.shape[0]
        neighbor_count = self.dbscan_model.min_samples
        if self.x_train_transformed.shape[0] < neighbor_count:
            raise ValueError(
                "The dataset must contain at least DBSCAN min_samples rows "
                "to calculate k-distances."
            )

        neighbors = NearestNeighbors(n_neighbors=neighbor_count)
        neighbors.fit(self.x_train_transformed)
        distances, _ = neighbors.kneighbors(self.x_train_transformed)
        sorted_k_distances = np.sort(distances[:, -1])

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(np.arange(1, len(sorted_k_distances) + 1), sorted_k_distances)
        ax.axhline(
            y=self.dbscan_model.eps,
            color="red",
            linestyle="--",
            label=f"Current DBSCAN eps={self.dbscan_model.eps}",
        )
        ax.set_title(f"DBSCAN k-distance plot ({query_count} rows)")
        ax.set_xlabel("Rows ordered by k-distance")
        ax.set_ylabel(f"Distance to {neighbor_count}th nearest row")
        ax.legend()
        plt.tight_layout()
        output_dir = "outputs/clustering/tuned" if best else "outputs/clustering/untuned"
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(
            os.path.join(output_dir, "dbscan_k_distance.png"),
            dpi=400,
            bbox_inches="tight",
        )
        plt.close()
        #plt.show()

    def pca_cluster_plot(self, best: bool = False):
        features = (
            self.x_train_transformed.toarray()
            if issparse(self.x_train_transformed)
            else np.asarray(self.x_train_transformed)
        )

        pca = PCA(n_components=2, random_state=42)
        coordinates = pca.fit_transform(features)
        all_coordinates = coordinates
        agglomerative_coordinates = coordinates[self.sample_indices]

        available_plots = []
        if hasattr(self.kmeans_model, "labels_"):
            available_plots.append(
                ("K-means", self.kmeans_model.labels_, all_coordinates)
            )
        if hasattr(self.dbscan_model, "labels_"):
            available_plots.append(
                ("DBSCAN", self.dbscan_model.labels_, all_coordinates)
            )
        if hasattr(self.agglomerative_model, "labels_"):
            available_plots.append(
                ("Agglomerative", self.agglomerative_model.labels_, agglomerative_coordinates)
            )

        fig, axes = plt.subplots(
            1,
            len(available_plots),
            figsize=(6 * len(available_plots), 5),
            squeeze=False,
        )
        axes = axes[0]
        plots = [
            (title, axes[index], labels, plot_coordinates)
            for index, (title, labels, plot_coordinates) in enumerate(available_plots)
        ]

        for title, ax, labels, plot_coordinates in plots:
            labels = np.asarray(labels)
            if title == "DBSCAN":
                noise = labels == -1
                ax.scatter(
                    plot_coordinates[noise, 0],
                    plot_coordinates[noise, 1],
                    c="lightgray",
                    s=8,
                    alpha=0.25,
                    label="Noise",
                )
                cluster_labels = labels[~noise]
                cluster_coordinates = plot_coordinates[~noise]
            elif title == "Agglomerative":
                cluster_labels = labels
                cluster_coordinates = plot_coordinates
            else:
                cluster_labels = labels
                cluster_coordinates = plot_coordinates

            for cluster in np.unique(cluster_labels):
                mask = cluster_labels == cluster
                ax.scatter(
                    cluster_coordinates[mask, 0],
                    cluster_coordinates[mask, 1],
                    s=8,
                    alpha=0.45,
                    label=f"Cluster {cluster}",
                )

            ax.set_title(title)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(True, alpha=0.2)
            ax.legend(markerscale=2, fontsize=8, frameon=True)

        explained = pca.explained_variance_ratio_ * 100
        fig.suptitle(
            f"PCA Cluster Structure (PC1 {explained[0]:.1f}% | PC2 {explained[1]:.1f}%)",
            fontsize=14,
        )
        plt.tight_layout()
        output_dir = "outputs/clustering/tuned" if best else "outputs/clustering/untuned"
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(
            os.path.join(output_dir, "pca_cluster_structure.png"),
            dpi=400,
            bbox_inches="tight",
        )
        plt.close()

    def wcss_elbow_plot(self, k_values=range(1, 15)):
        wcss = []

        for k in k_values:
            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10,
            )
            model.fit(self.x_train_transformed)
            wcss.append(model.inertia_)

        k_values = list(k_values)
        pd.DataFrame({
            "k": k_values,
            "wcss": wcss,
        }).to_csv("outputs/clustering/untuned/kmeans_wcss.csv", index=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(k_values, wcss, marker="o", linewidth=2)
        ax.set_title("K-means Elbow Chart: WCSS vs. K")
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel("Within-cluster sum of squares (WCSS) (Inertia)")
        ax.set_xticks(k_values)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            "outputs/clustering/untuned/kmeans_wcss_elbow.png",
            dpi=400,
            bbox_inches="tight",
        )

    def clustering_metrics(self):
        dbscan_labels = np.asarray(self.dbscan_model.labels_)
        dbscan_included = dbscan_labels != -1

        kmeans_included = np.ones(len(self.x_train_transformed), dtype=bool)
        agglomerative_features = self.x_train_transformed[self.sample_indices]
        agglomerative_included = np.ones(len(self.sample_indices), dtype=bool)

        model_labels = {
            "kmeans": (
                self.kmeans_model.labels_,
                self.x_train_transformed,
                kmeans_included,
            ),
            "dbscan": (
                dbscan_labels,
                self.x_train_transformed,
                dbscan_included,
            ),
            "agglomerative": (
                self.agglomerative_model.labels_,
                agglomerative_features,
                agglomerative_included,
            ),
        }

        records = []
        for algorithm, (labels, x_metric, included) in model_labels.items():
            labels = np.asarray(labels)
            if len(labels) != len(x_metric):
                raise ValueError(
                    f"The number of {algorithm} labels must match its metric rows."
                )
            if algorithm == "dbscan":
                noise_count = int(np.count_nonzero(labels == -1))
            else:
                noise_count = int(np.count_nonzero(~included))
            included = labels != -1 if algorithm == "dbscan" else included
            scored_labels = labels[included]
            scored_features = x_metric[included]
            cluster_count = len(np.unique(scored_labels))

            record = {
                "algorithm": algorithm,
                "rows_scored": len(labels),
                "noise_rows_excluded": noise_count,
                "clusters_scored": cluster_count,
                "silhouette_score": None,
                "davies_bouldin_score": None,
                "status": "ok",
            }
            if cluster_count < 2:
                record["status"] = "Not computed: fewer than two clusters after excluding noise."
            elif cluster_count >= len(scored_labels):
                record["status"] = "Not computed: every scored row is its own cluster."
            else:
                record["silhouette_score"] = silhouette_score(scored_features, scored_labels)
                if issparse(scored_features):
                    scored_features = scored_features.toarray()
                record["davies_bouldin_score"] = davies_bouldin_score(scored_features, scored_labels)
            records.append(record)

        return pd.DataFrame(records)

    def export_cluster_summaries(self, algorithm, labels, row_indices=None, output_dir="outputs/clustering/untuned"):
        #Save numeric medians and categorical modes/frequencies per cluster.
        if algorithm not in {"kmeans", "dbscan", "agglomerative"}:
            raise ValueError(f"Unsupported clustering algorithm: {algorithm}")

        os.makedirs(output_dir, exist_ok=True)

        rows = self.x_train if row_indices is None else self.x_train.iloc[row_indices]
        labels = np.asarray(labels)
        if len(rows) != len(labels):
            raise ValueError("The number of labels must match the rows being summarized.")

        summary_data = rows.reset_index(drop=True)
        summary_data.insert(0, "cluster", labels)
        grouped = summary_data.groupby("cluster", sort=True, dropna=False)

        categorical_features = set(self.transformer.columns[0] if self.transformer.columns else [])
        if len(self.transformer.columns) > 4:
            categorical_features.update(self.transformer.columns[4])
        categorical_features.update(
            summary_data.select_dtypes(
                include=["str", "object", "category", "bool", "datetime"]
            ).columns
        )
        categorical_columns = [
            feature
            for feature in summary_data.columns
            if feature != "cluster"
            and (
                feature in categorical_features
                or not pd.api.types.is_numeric_dtype(summary_data[feature])
            )
        ]
        numeric_columns = [
            feature
            for feature in summary_data.columns
            if feature != "cluster"
            and feature not in categorical_columns
            and pd.api.types.is_numeric_dtype(summary_data[feature])
        ]
        numeric_summary = grouped[numeric_columns].median()
        numeric_summary.to_csv(
            os.path.join(output_dir, f"{algorithm}_numeric_summary.csv")
        )

        categorical_records = []
        for cluster, cluster_rows in grouped:
            for feature in categorical_columns:
                counts = cluster_rows[feature].value_counts(dropna=False)
                categorical_records.append({
                    "cluster": cluster,
                    "feature": feature,
                    "top_category": counts.index[0],
                    "top_category_count": int(counts.iloc[0]),
                    "cluster_rows": len(cluster_rows),
                    "top_category_share": counts.iloc[0] / len(cluster_rows),
                })

        pd.DataFrame(categorical_records).to_csv(
            os.path.join(output_dir, f"{algorithm}_categorical_summary.csv"),
            index=False,
        )

if __name__ == "__main__":
    datapath = r'data\Raw_data\H2.csv'

    cleaned_data, columns = clean(datapath)
    cleaned_data = add_booking_features(cleaned_data)
    cleaned_data, _ = filter_train_outliers(cleaned_data, cleaned_data["ADR"])

    profiling_features = cleaned_data.columns.to_list()
    filtered_features = get_clustering_features(include_engineered=True)

    print(len(filtered_features))
    print(filtered_features)

    cl = Clustering(cleaned_data, columns, filtered_features, 16000)
    cl.fit(True, True, True)
    cl.savemodels(True, True, True)
    #cl.loadmodels(True, True, True, False)
    cl.dbscan_k_distance_plot()
    cl.agglomerative_dendrogram()
    cl.pca_cluster_plot()
    cl.wcss_elbow_plot()

    cl.export_cluster_summaries(
        "kmeans",
        cl.kmeans_model.labels_,
    )
    cl.export_cluster_summaries("dbscan", cl.dbscan_model.labels_)
    cl.export_cluster_summaries(
        "agglomerative",
        cl.agglomerative_model.labels_,
        cl.sample_indices,
    )

    metrics = cl.clustering_metrics()
    metrics.to_csv("outputs/clustering/untuned/clustering_metrics.csv", index=False)