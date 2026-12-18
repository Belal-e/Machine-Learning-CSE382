import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import skops.io as skops

from scipy import sparse
from sklearn.base import clone

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import get_classification_features, add_booking_features

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category= ConvergenceWarning)
warnings.filterwarnings('ignore', message= 'Variables are collinear')

MODEL_DIR = "artifacts/classification_pca_lda"
TRANSFORMER_PATH = "artifacts/transformers/classification_transformer.skops"
OUTPUT_DIR = "outputs/classification"

SEED = 42
CV_FOLDS = 3 # Splitting training data into 3 folds for cross validation
VARIANCE_TARGET = 0.95 # PCA keeps enough columns to hold 95% of the information

MODELS = {"logistic_regression": LogisticRegression(max_iter= 200, random_state= SEED),
          "knn": KNeighborsClassifier(n_neighbors= 5),
          "decision_tree": DecisionTreeClassifier(max_depth=25, class_weight="balanced", random_state= SEED),
          "random_forest": RandomForestClassifier(n_estimators= 100, random_state= SEED, n_jobs= -1)}


def metrics(y_true, y_pred, y_prob):
    return {"Accuracy": accuracy_score(y_true= y_true, y_pred= y_pred),
            "Precision": precision_score(y_true= y_true, y_pred= y_pred, zero_division= 0),
            "Recall": recall_score(y_true= y_true, y_pred= y_pred, zero_division= 0),
            "F1": f1_score(y_true= y_true, y_pred= y_pred, zero_division= 0),
            "ROC_AUC": roc_auc_score(y_true, y_prob)}

# Dense Table: Keeps zeros
# Sparse Tables: Excludes zeros
# PCA and LDA can't work with sparse tables
def to_dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)

def choose_components(x_train_transformed, target= VARIANCE_TARGET):
    pca = PCA(random_state= SEED).fit(x_train_transformed)
    cumulative = np.cumsum(pca.explained_variance_ratio_)  # running total of information: 12%, 21%, 29%...
    k = int(np.argmax(cumulative >= target) + 1) # first position where the total reaches 95%
    levels = [0.80, 0.90, 0.95, 0.99] # four information levels to report
    table = pd.DataFrame({"variance_kept": levels, "components_needed": [int(np.argmax(cumulative >= v) + 1) for v in levels]})

    # cumulative          = [0.40,  0.70,  0.90,  0.96, 0.99, 1.00]
    # cumulative >= 0.95  = [False, False, False, True, True, True]
    # np.argmax() returns the position of the first true. since the array is 0-indexed then add one to get k
    # the table:
    # levels = [0.80, 0.90, 0.95, 0.99]
    # variance kept      components_needed
    #     0.80                    15
    #     0.90                    26 
    #     0.95                    37
    #     0.99                    82

    return k, cumulative, table


def run_experiment(names = None):
    names = names or list(MODELS)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(TRANSFORMER_PATH), exist_ok=True)

    cleaned_data, columns = clean(os.path.join("data", "Raw_data", "H2.csv"))
    features = get_classification_features(include_sparse=False, include_engineered=True)

    x_train, x_val, y_train, y_val = split_data(df= cleaned_data, target_column='IsCanceled', test_size= 0.2)

    # Add engineered features
    x_train = add_booking_features(x_train)
    x_val = add_booking_features(x_val)

    transformer = Transformer(columns= columns, features= features)

    x_train_transformed = to_dense(transformer.fit_transform(x_train))
    x_val_transformed = to_dense(transformer.transform(x_val))

    print("Columns after preprocessing:", x_train_transformed.shape[1])    # 79: show how many columns the models start with

    # Save preprocessing transformer
    skops.dump(transformer, TRANSFORMER_PATH)

    # ----- Step 1: How many pca components -----
    k, cumulative, table = choose_components(x_train_transformed= x_train_transformed)
    
    print("\nVariance kept vs components needed:\n", table.to_string(index= False))
    table.to_csv(os.path.join(OUTPUT_DIR, "pca_component_selection.csv"), index=False)
    print(f"We kept {k} components (95% of the variance)")

    # Does applying the features with pca and lda help the models or hurt them or make no difference
    # 3 versions of the code: 
    #                       1) Original 
    #                       2) PCA
    #                       3) LDA
    # PCA: which direction shows the most spread in data
    # LDA: which direction best separates canceled from not canceled    
    
    representations = {
        "original": "passthrough",   # passthrough = do nothing and pass the data through unchanged
        f"PCA({k})": PCA(n_components= k, random_state= SEED),
        "LDA(1)": LDA(n_components= 1)
    }

    cv = StratifiedKFold(n_splits= CV_FOLDS, shuffle= True, random_state= SEED)

    # recording how many columns each version gives the model
    sizes = {"original": x_train_transformed.shape[1], f"PCA({k})": k, "LDA(1)": 1}

    rows = [] # results per experiment
    fitted_reducers = {}     # the fitted PCA / LDA of the last model that ran (identical for every model)
    confusion_matrices = {}  # Confusion Matrices

    for name in names:
        for rep_name, reducer in representations.items():   # rep_name: representation name, reducer: original/ PCA/ LDA
            print(f"{name} | {rep_name}", flush=True)

            reduce_step = reducer if isinstance(reducer, str) else clone(reducer)

            # PCA/LDA sit inside the pipeline, so they are refitted on the training part of every fold
            pipe = Pipeline([("reduce", reduce_step), ("model", clone(MODELS[name]))]) 

            cv_score = cross_val_score(pipe, x_train_transformed, y_train, cv= cv, scoring= "roc_auc").mean()

            start = time.time()
            pipe.fit(x_train_transformed, y_train)   # fit pipeline on training data
            fit_seconds = time.time() - start

            fitted_reducers[rep_name] = pipe.named_steps["reduce"]                   # the fitted PCA / LDA inside this pipeline


            # Validation metrics 

            val_pred = pipe.predict(x_val_transformed)

            val_prob = pipe.predict_proba(x_val_transformed)[:, 1]

            val_metrics = metrics(y_val, val_pred, val_prob)

            # Training ROC-AUC
            train_prob = pipe.predict_proba(x_train_transformed)[:, 1]

            train_auc = roc_auc_score(y_train, train_prob)

             # Validation confusion matrix.
            confusion_matrices[(name, rep_name)] = confusion_matrix(y_val, val_pred)

            # Save the complete fitted pipeline
            # This includes the model and its PCA/LDA reducer
            model_path = os.path.join(MODEL_DIR, f"{name}_{rep_name.replace('(', '_').replace(')', '')}.skops")

            skops.dump(pipe, model_path)

            # saving Results
            rows.append({
                "model": name,
                "features": rep_name,
                "n_features": sizes[rep_name],
                "cv_roc_auc": cv_score,
                "train_roc_auc": train_auc,
                **val_metrics,
                "fit_seconds": fit_seconds
            })
            
            print(f"CV ROC-AUC: {cv_score:.4f} | Validation ROC-AUC: {val_metrics['ROC_AUC']:.4f}")
            
    # Final Results

    results = pd.DataFrame(rows).round(4)

    print("\nFinal results:\n")
    print(results.to_string(index=False))

    # Save results
    results_path = os.path.join(OUTPUT_DIR, "pca_lda_results.csv")

    results.to_csv(results_path, index=False)

    # The PCA and LDA objects fitted on the complete training data.
    pca = fitted_reducers[f"PCA({k})"]
    lda = fitted_reducers["LDA(1)"]

    extras = {
        "cumulative": cumulative,
        "k": k,
        "table": table,
        "lda_val": lda.transform(x_val_transformed).ravel(),
        "y_val": np.asarray(y_val),
        "pca_total_variance": pca.explained_variance_ratio_.sum()
    }

    plot_confusion_matrices(
        confusion_matrices,
        names,
        list(representations)
    )

    return results, extras


# Load a saved model pipeline and preprocessing transformer
def load_model(name, representation):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")

    if representation not in ["original", "PCA", "LDA"]:
        raise ValueError(
            "Representation must be 'original', 'PCA', or 'LDA'"
        )

    modelfiles = [
        file for file in os.listdir(MODEL_DIR)
        if file.startswith(f"{name}_")
    ] if os.path.exists(MODEL_DIR) else []

    if representation == "original":
        filename = f"{name}_original.skops"

    elif representation == "PCA":
        filename = next(
            (file for file in modelfiles if file.startswith(f"{name}_PCA_")),
            None
        )

    else:
        filename = f"{name}_LDA_1.skops"

    if filename is None:
        raise FileNotFoundError(
            f"No saved {representation} model found for {name}"
        )

    model_path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    if not os.path.exists(TRANSFORMER_PATH):
        raise FileNotFoundError(
            f"Transformer not found: {TRANSFORMER_PATH}"
        )

    model = skops.load(
        model_path,
        trusted=skops.get_untrusted_types(file=model_path)
    )

    transformer = skops.load(
        TRANSFORMER_PATH,
        trusted=skops.get_untrusted_types(file=TRANSFORMER_PATH)
    )

    return model, transformer


def plot_results(results, extras):
    # Plot 1: How much variance the first n components keep
    cumulative = extras["cumulative"]
    k = extras["k"]

    plt.figure()

    plt.plot(
        range(1, len(cumulative) + 1),
        cumulative
    )

    plt.axhline(
        VARIANCE_TARGET,
        color="red",
        linestyle="--",
        label=f"{int(VARIANCE_TARGET * 100)}% of the variance"
    )

    plt.axvline(
        k,
        color="green",
        linestyle="--",
        label=f"{k} components"
    )

    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA: explained variance")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "pca_explained_variance.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # Plot 2: CV ROC-AUC of each model with original, PCA and LDA
    order = list(results["features"].unique())

    table = results.pivot(
        index="model",
        columns="features",
        values="cv_roc_auc"
    )[order]

    table.plot(kind="bar", rot=0)

    plt.ylabel("ROC-AUC")
    plt.title("Original vs PCA vs LDA features")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "pca_lda_model_comparison.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # Plot 3: The single LDA component for each class
    plt.figure()

    lda_val = extras["lda_val"]
    y_val = extras["y_val"]

    plt.hist(
        lda_val[y_val == 0],
        bins=40,
        alpha=0.6,
        density=True,
        label="not canceled"
    )

    plt.hist(
        lda_val[y_val == 1],
        bins=40,
        alpha=0.6,
        density=True,
        label="canceled"
    )

    plt.xlabel("LDA component")
    plt.ylabel("Density")
    plt.title("LDA: the one component, by class (validation)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "lda_class_separation.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()




def plot_confusion_matrices(matrices, names, representations):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for name in names:
        for rep_name in representations:
            cm = matrices[(name, rep_name)]

            fig, ax = plt.subplots(figsize=(6, 5))

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["not canceled", "canceled"]
            )

            display.plot(
                ax=ax,
                cmap="Blues",
                colorbar=False
            )

            ax.set_title(f"{name} | {rep_name} | validation")

            fig.tight_layout()

            # Create a filename for this model and representation
            filename = f"{name}_{rep_name}_confusion_matrix.png"
            filename = filename.replace(" ", "_").replace("/", "_")
            filename = filename.replace("(", "_").replace(")", "")

            fig.savefig(
                os.path.join(OUTPUT_DIR, filename),
                dpi=300,
                bbox_inches="tight"
            )

            plt.show()
            plt.close(fig)


if __name__ == "__main__":
    # python -m src.features.pca_lda_experiment
    # python -m src.features.pca_lda_experiment logistic_regression random_forest

    names = sys.argv[1:] or None

    results, extras = run_experiment(names)

    plot_results(results, extras)
