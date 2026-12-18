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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import (
    add_booking_features,
    get_classification_features,
)

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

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
    return float(v) if isinstance(v, float) else int(v)


def tune_models(names= None):  # names = None -> Tune all models, names = model's name -> Train this model only
    names = names or list(MODELS)

    # os.makedirs("artifacts/tuned/classification", exist_ok=True) # create folder for tuned models if missing
    # os.makedirs("outputs/classification", exist_ok=True)  # create folder for results if missing

    # same data, features and split as baseline model
    cleaned_data, columns = clean(os.path.join("data", "Raw_data", "H2.csv"))
    features = get_classification_features(
        include_sparse=False,
        include_engineered=True,
    )

    x_train, x_val, y_train, y_val = split_data(df= cleaned_data, target_column= 'IsCanceled', test_size= 0.2)

    transformer = Transformer(columns= columns, features= features)
    x_train_transformed = transformer.fit_transform(add_booking_features(x_train))
    x_val_transformed = transformer.transform(add_booking_features(x_val))

    # skops.dump(transformer, "artifacts/transformers/classification_transformer.skops")

    cv = StratifiedKFold(n_splits= CV_FOLDS, shuffle= True, random_state= True)

    rows, best_params, all_results = [], {}, {}

    # The loop
    for name in names:
        baseline, space = MODELS[name]
        print(f"\n=== {name} ===", flush=True)

        # The untuned model
        start = time.time()
        baseline.fit(x_train_transformed, y_train)
        base_time = time.time() - start

        base_cv = cross_val_score(baseline, x_train_transformed, y_train, cv=cv, scoring= METRIC).mean()
        base_val = metrics(y_val, baseline.predict(x_val_transformed), baseline.predict_proba(x_val_transformed)[:, 1])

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
        tuned_val = metrics(y_val, best.predict(x_val_transformed), best.predict_proba(x_val_transformed)[:, 1])

        best_params[name] = {k: plain(v) for k, v in tune.best_params_.items()}
        # skops.dump(best, f"artifacts/tuned/classification/{name}_tuned.skops")

        rows.append({"model": name, "version": "baseline", "cv_" + METRIC: base_cv, **base_val, "train_seconds": base_time})
        rows.append({"model": name, "version": "tuned", "cv_" + METRIC: tune.best_score_,**tuned_val, "train_seconds": tune_time})
        
        print(f"CV {METRIC}: baseline {base_cv:.4f} -> tuned {tune.best_score_:.4f}")
        print("best params:", best_params[name])
        print("top 5 combinations:\n", all_results[name].head(5).to_string(index=False), flush=True)

        # results_path, params_path = "outputs/classification/tuning_results.csv", "outputs/classification/best_params.json"

    results = pd.DataFrame(rows).round(4)
    print("\n", results.to_string(index=False))
    return results, all_results


def plot_results(results, all_results):
    output_dir = os.path.join("outputs", "classification")
    os.makedirs(output_dir, exist_ok=True)

    cv_col = "cv_" + METRIC
    # plot 1: baseline vs tuned for every model
    table = results.pivot(index="model", columns="version", values=cv_col)[["baseline", "tuned"]]
    table.plot(kind="bar", rot=0)
    plt.ylabel(METRIC)
    plt.title("Baseline vs tuned (cross-validation on train)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "baseline_vs_tuned.png"), dpi=300, bbox_inches="tight")
    #plt.show()

    # plot 2: every combination tried for each model, baseline as a red line
    for name, tries in all_results.items():
        base = results[(results["model"] == name) & (results["version"] == "baseline")][cv_col].iloc[0]
        scores = tries["mean_test_score"]
        plt.figure()
        plt.bar(range(1, len(tries) + 1), scores)          # sorted best -> worst
        plt.axhline(base, color="red", linestyle="--", label="baseline")
        plt.ylim(min(scores.min(), base) - 0.02, scores.max() + 0.02)
        plt.xlabel("Combination (1 = best)")
        plt.ylabel(METRIC)
        plt.title(f"{name}: all {len(tries)} combinations tried")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{name}_combinations.png"), dpi=300, bbox_inches="tight")
        #plt.show()


if __name__ == "__main__":
    # python -m src.tuning.classification_tuning            -> all models
    # python -m src.tuning.classification_tuning knn        -> one model
    results, all_results = tune_models(sys.argv[1:] or None)
    plot_results(results, all_results)