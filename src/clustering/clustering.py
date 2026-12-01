from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
import pandas as pd
from src.preprocessing.cleaner import clean
from src.preprocessing.transformer import Transformer
import skops.io as sio
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram

class Clustering:
    filtered_features = []

    def __init__(self, x_train: pd.DataFrame, columns, features = None):
        self.transformer = Transformer(columns, features)
        x_train_transformed = self.transformer.fit_transform(x_train)
        sio.dump(self.transformer, "artifacts/transformers/clustering_transformer.skops")

        self.kmeans_model = KMeans()
        self.kmeans_model.fit(x_train_transformed)
        sio.dump(self.kmeans_model, "artifacts/untuned/clustering/kmeans_untuned.skops")

        self.dbscan_model = DBSCAN()
        self.dbscan_model.fit(x_train_transformed)
        sio.dump(self.dbscan_model, "artifacts/untuned/clustering/dbscan_untuned.skops")

        self.agglomerative_model = AgglomerativeClustering(n_clusters = None, compute_distances=True, distance_threshold = 0)
        self.agglomerative_model.fit(x_train_transformed)
        sio.dump(self.agglomerative_model, "artifacts/untuned/clustering/agglomerative_untuned.skops")


    def fit():
        pass
        
    def agglomerative_dendrogram(self):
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

        fig, ax = plt.subplots(figsize=(10, 5))
        dendrogram(linkage_matrix, truncate_mode="level", p=5, ax=ax)
        ax.set_title("Hierarchical Clustering Dendrogram")
        ax.set_xlabel("Number of points in node")
        ax.set_ylabel("Distance")
        plt.tight_layout()
        plt.savefig("outputs/clustering/dendrogram.png", dpi=400, bbox_inches="tight")
        plt.show()

    def clustering_metrics(self):
        pass

if __name__ == "__main__":
    datapath = r'data\Raw_data\H2.csv'

    cleaned_data, columns = clean(datapath)

    filtered_features = ['IsCanceled', 'BookingChanges', 'ReservationStatus', 'ReservationStatusDay', 'ReservationStatusYear', 'ReservationStatusMonth']

    cl = Clustering(cleaned_data, columns, filtered_features)
    cl.agglomerative_dendrogram()