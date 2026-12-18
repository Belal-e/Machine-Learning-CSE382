import os
import sys
import json
import time

import pandas as pd
import matplotlib.pyplot as plt

import skops.io as skops

from scipy.stats import loguniform, randint

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import get_classification_features, add_booking_features

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

MODEL_DIR = "artifacts/tuned/classification"
BASELINE_DIR = "artifacts/untuned/classification"
TRANSFORMER_PATH = "artifacts/transformers/classification_transformer.skops"
OUTPUT_DIR = "outputs/classification"

SEED = 42
CV_FOLDS = 3       # Folds used inside training set
N_ITER = 15        # How many random combinations to try per model
METRIC = "roc_auc" # the metric the search tries to maximize

# For each model {model_name: (baseline model with its settings, search space)}
MODELS = {"logistic_regression": (
            LogisticRegression(max_iter= 200, random_state= SEED), 
            {"C": loguniform(1e-3, 1e2), 
             "class_weight": [None, "balanced"],
             "max_iter": [1000]},
        ),
        "knn": (
            KNeighborsClassifier(n_neighbors= 5), 
            {"n_neighbors": list(range(3, 32, 2)), # Taking only odd numbers
             "weights": ["uniform", "distance"],   # uniform or nearest neighbors have higher weights
             "p": [1, 2]},   # 1 -> Manhattan Distance, 2 -> Euclidean Distance
        ),
        "decision_tree": (
            DecisionTreeClassifier(max_depth=25, class_weight= "balanced", random_state= SEED), 
            {"max_depth": [5, 8, 10, 15, 20, 25, 30, None], 
             "min_samples_leaf": randint(1, 30),
             "min_samples_split": randint(2, 40),
             "class_weight": [None, "balanced"],
             "criterion": ["gini", "entropy"]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1), 
            {"n_estimators": randint(100, 400),
             "max_depth": [10, 20, 30, None],
             "min_samples_leaf": randint(1, 10),
             "max_features": ["sqrt", "log2", 0.3],
             "class_weight": [None, "balanced"]},
        ),
}


def metrics(y_true, y_pred, y_prob):
    return{"Accuracy": accuracy_score(y_true, y_pred),
           "Precision": precision_score(y_true, y_pred, zero_division=0),
           "Recall": recall_score(y_true, y_pred, zero_division=0),
           "F1": f1_score(y_true, y_pred, zero_division=0),
           "ROC_AUC": roc_auc_score(y_true, y_prob)}


# turns numpy numbers into normal Python values so they print and save cleanly
def plain(v):
    if v is None or isinstance(v, str):
        return v
    if hasattr(v, "item"):
        return v.item()
    return v

def tune_models(names= None):  # names = None -> Tune all models, names = model's name -> Train this model only
    names = names or list(MODELS)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(BASELINE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(TRANSFORMER_PATH), exist_ok=True)

    # same data, features and split as baseline model
    cleaned_data, columns = clean(os.path.join("data", "Raw_data", "H2.csv"))
    features = get_classification_features(include_sparse=False, include_engineered=True)

    x_train, x_val, y_train, y_val = split_data(df= cleaned_data, target_column= 'IsCanceled', test_size= 0.2)

    # Add engineered features
    x_train = add_booking_features(x_train)
    x_val = add_booking_features(x_val)


    transformer = Transformer(columns= columns, features= features)
    x_train_transformed = transformer.fit_transform(x_train)
    x_val_transformed = transformer.transform(x_val)

    # Save Transformer
    skops.dump(transformer, "artifacts/transformers/classification_transformer.skops")

    cv = StratifiedKFold(n_splits= CV_FOLDS, shuffle= True, random_state= SEED)

    rows, best_params, all_results = [], {}, {}
    confusion_matrices = {}

    # The loop
    for name in names:
        baseline, space = MODELS[name]
        print(f"\n=== {name} ===", flush=True)

        # The untuned model
        cv_score = cross_val_score(baseline, x_train_transformed, y_train, cv=cv, scoring=METRIC).mean()

        start = time.time()
        baseline.fit(x_train_transformed, y_train)
        base_time = time.time() - start

        base_pred = baseline.predict(x_val_transformed)

        base_val = metrics(y_val, base_pred, baseline.predict_proba(x_val_transformed)[:, 1])

        confusion_matrices[(name, "baseline_val")] = confusion_matrix(y_val, base_pred)

        # The tuned model
        tune = RandomizedSearchCV(baseline, space, n_iter= N_ITER, scoring= METRIC, cv= cv, 
                                  random_state= SEED, n_jobs=2, refit=True)

      
        start = time.time()
        tune.fit(x_train_transformed, y_train)
        tune_time = time.time() - start

        # every combination the search tried, best first
        all_results[name] = pd.DataFrame(tune.cv_results_)[["params", "mean_test_score",
                            "std_test_score", "rank_test_score"]].sort_values("rank_test_score")

        best = tune.best_estimator_ 

        tuned_pred = best.predict(x_val_transformed)

        tuned_val = metrics(y_val, tuned_pred, best.predict_proba(x_val_transformed)[:, 1])

        confusion_matrices[(name, "tuned_val")] = confusion_matrix(y_val, tuned_pred)

        best_params[name] = {k: plain(v) for k, v in tune.best_params_.items()}

        # Save tuned model
        skops.dump(best, os.path.join(MODEL_DIR, f"{name}.skops"))

        rows.append({"model": name, "version": "baseline", "cv_" + METRIC: cv_score, **base_val, "train_seconds": base_time})
        rows.append({"model": name, "version": "tuned", "cv_" + METRIC: tune.best_score_, **tuned_val, "train_seconds": tune_time})
        
        print(f"CV {METRIC}: baseline {cv_score:.4f} -> tuned {tune.best_score_:.4f}")
        print("best params:", best_params[name])
        print("top 5 combinations:\n", all_results[name].head(5).to_string(index=False), flush=True)

        
    results = pd.DataFrame(rows).round(4)
    results_path = os.path.join(OUTPUT_DIR, "tuning_results.csv")
    params_path = os.path.join(OUTPUT_DIR, "best_params.json")
    
    results.to_csv(results_path, index=False)

    with open(params_path, "w") as file:
        json.dump(best_params, file, indent=4)

    print("\nFinal results:\n")
    print(results.to_string(index=False))

    return results, all_results, confusion_matrices


def plot_results(results, all_results):
    cv_col = "cv_" + METRIC

    # Plot 1: baseline vs tuned for every model
    table = results.pivot(
        index="model",
        columns="version",
        values=cv_col
    )[["baseline", "tuned"]]

    table.plot(kind="bar", rot=0)
    plt.ylabel(METRIC)
    plt.title("Baseline vs tuned (cross-validation on train)")
    plt.tight_layout()
    plt.show()

    # Plot 2: every combination tried for each model, baseline as a red line
    for name, tries in all_results.items():
        base = results[
            (results["model"] == name) &
            (results["version"] == "baseline")
        ][cv_col].iloc[0]

        scores = tries["mean_test_score"]

        plt.figure()
        plt.bar(range(1, len(tries) + 1), scores)  # sorted best -> worst
        plt.axhline(base, color="red", linestyle="--", label="baseline")
        plt.ylim(min(scores.min(), base) - 0.02, scores.max() + 0.02)
        plt.xlabel("Combination (1 = best)")
        plt.ylabel(METRIC)
        plt.title(f"{name}: all {len(tries)} combinations tried")
        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_confusion_matrices(matrices, names, versions):
    # Validation confusion matrices only
    for name in names:
        for version in versions:
            fig, ax = plt.subplots(figsize=(5, 4))

            ConfusionMatrixDisplay(
                confusion_matrix=matrices[(name, version)],
                display_labels=["not canceled", "canceled"]
            ).plot(ax=ax, colorbar=False)

            ax.set_title(f"{name} | {version}")

            plt.tight_layout()
            plt.show()
            plt.close(fig)

# Load saved classification models and transformer
def load_model(name, best=True):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")

    modelfolder = "tuned" if best else "untuned"

    model_path = os.path.join(
        "artifacts",
        modelfolder,
        "classification",
        f"{name}.skops"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not os.path.exists(TRANSFORMER_PATH):
        raise FileNotFoundError(f"Transformer not found: {TRANSFORMER_PATH}")

    model = skops.load(
        model_path,
        trusted=skops.get_untrusted_types(file=model_path)
    )

    transformer = skops.load(
        TRANSFORMER_PATH,
        trusted=skops.get_untrusted_types(file=TRANSFORMER_PATH)
    )

    return model, transformer

if __name__ == "__main__":
    # python -m src.tuning.classification_tuning            -> all models
    # python -m src.tuning.classification_tuning knn        -> one model
    names = sys.argv[1:] or list(MODELS)

    results, all_results, confusion_matrices = tune_models(names)

    plot_results(results, all_results)

    plot_confusion_matrices(confusion_matrices, names, ["baseline_val", "tuned_val"])