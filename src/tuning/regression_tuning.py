import os
import sys
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skops.io as skops

from scipy.stats import loguniform, randint

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, cross_validate
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data, filter_train_outliers
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import add_booking_features, get_regression_features

#experiment config knobs
SEED = 42
CV_FOLDS = 5 #5-FOLD CV
N_ITER = 12
SCORING = "neg_root_mean_squared_error" #the metric the search tries to maximize

#basline models & search spaces for each model {model_name: (baseline model with its settings, search space)}
#format -> "name": (untuned_model, hyperparam_search_space)

MODELS = {
    "ridge": (
        Ridge(random_state=SEED), 
        {"model__alpha": loguniform(1e-3, 1e2)} #PENALTY STRENGTH
    ),

    "knn": (
        KNeighborsRegressor(n_neighbors=5),
        {
            "model__n_neighbors": list(range(3, 32, 2)), # Taking only odd numbers
            "model__weights": ["uniform", "distance"],   # uniform or nearest neighbors have higher weights
            "model__p": [1, 2],   # 1 -> Manhattan Distance, 2 -> Euclidean Distance
        }
    ),

    "random_forest": (
        RandomForestRegressor(random_state=SEED),
        {
            "model__n_estimators": randint(100, 350), # OF TREES
            "model__max_depth": [10, 20, 30, None],   # MAX QUESTIONS PER TREE
            "model__min_samples_leaf": randint(1, 10), # MINIMUM SAMPLES PER LEAF NODE
            "model__max_features": ["sqrt", 0.5, 1.0], # MAX FEATURES TO CONSIDER WHEN SPLITTING
        }),

    "hist_gradient_boosting": (
        HistGradientBoostingRegressor(random_state=SEED),
        {
            "model__learning_rate": loguniform(0.02, 0.2), # LEARNING RATE
            "model__max_iter": randint(100, 350), # MAX ITERATIONS
            "model__max_depth": [6, 10, 15, None], # MAX DEPTH
            "model__min_samples_leaf": randint(10, 50), # MINIMUM SAMPLES PER LEAF NODE
            "model__l2_regularization": loguniform(1e-3, 10.0), # L2 REGULARIZATION
        }),
}

# HELPER FUNCTIONS
def to_dense_array(matrix):
    #Top-level helper so HistGradientBoosting gets a dense matrix and skops stays happy."""
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return matrix

def metrics(y_true, y_pred):
    #Computes standard regression scores
    return {
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }

def plain(v):
    #Safely converts NumPy types into native Python types for JSON & logs.  
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return str(v)

def build_pipeline(columns, selected_features: list[str], model) -> Pipeline:
    #Builds a pipeline with feature engineering, preprocessing, and the model.
    steps = [
        ("fe", FunctionTransformer(add_booking_features, validate=False)),
        ("prep", Transformer(columns=columns, features=selected_features)),
    ]

    #HistGradientBoosting requires a dense matrix, OneHotEncoder outputs sparse
    if isinstance(model, HistGradientBoostingRegressor):
        steps.append(("to_dense", FunctionTransformer(to_dense_array, validate=False)))

    steps.append(("model", model))
    return Pipeline(steps)


#FEATURE SET CHECK, A 5 FOLD CV ON x_train
def check_sparse_features(X_train, y_train, columns, cv) -> bool:
    #evaluates 22 features (Core + Engineered) vs 27 features (with 5 Sparse) via 5-fold CV on Ridge to see which yields a lower RMSE

    print("\nFEATURE SET CHECK (5-fold CV on X_train using ridge) ========")
    results = {}

    for include_sparse in [False, True]:
        features = get_regression_features(include_sparse=include_sparse, include_engineered=True)
        pipe = build_pipeline(columns, features, Ridge(random_state=SEED))
        scores = cross_validate_scores(pipe, X_train, y_train, cv)
        
        label = "27 features (with sparse)" if include_sparse else "22 features (core + engineered)"
        results[include_sparse] = scores["RMSE"]
        print(f"  {label}: CV RMSE = {scores['RMSE']:.4f}")

    if results[True] < results[False]:
        print("  -> Keeping sparse features (lower CV RMSE).")
        return True
    else:
        print("  -> Dropping sparse features (lower or equal CV RMSE).")
        return False

def cross_validate_scores(pipe, X, y, cv):
    #Runs 5-fold CV and averages RMSE, MAE, and R2.
    scores = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )
    return {
        "RMSE": -scores["test_rmse"].mean(),
        "MAE": -scores["test_mae"].mean(),
        "R2": scores["test_r2"].mean(),
    }

#THE TUNER
def tune_models(names=None):
    #runs untuned baseline vs. RandomizedSearchCV 5-fold CV strictly on X_train.
    #names=None -> tunes all models; names=["ridge"] -> tunes only the named models.

    if names is None:
        names = list(MODELS.keys())

    # to uncomment in Stage 4 when saving artifacts & reports
    os.makedirs("artifacts/tuned/regression", exist_ok=True)
    os.makedirs("outputs/regression", exist_ok=True)

    #Load, clean, split, and clip outliers strictly on X_train (X_val stays sealed)
    cleaned_data, columns = clean(os.path.join("data", "Raw_data", "H2.csv"))
    x_train, x_val, y_train, y_val = split_data(
        df=cleaned_data,
        target_column="ADR",
        test_size=0.2,
        random_state=SEED,
    )
    x_train, y_train = filter_train_outliers(
        x_train,
        y_train,
        target_column="ADR",
        quantile=0.99,
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    # 2. Decide 22 or 27 features strictly via 5-fold CV on X_train
    use_sparse = check_sparse_features(x_train, y_train, columns, cv)
    features = get_regression_features(
        include_sparse=use_sparse,
        include_engineered=True,
    )

    rows = []
    best_params = {}
    all_results = {}
    best_models = {}

    #baseline vs. tuned for each model
    for name in names:
        if name not in MODELS:
            raise ValueError(f"Model '{name}' is not defined in MODELS. Available models: {list(MODELS.keys())}")

        baseline_model, search_space = MODELS[name]
        base_pipe = build_pipeline(columns, features, baseline_model)

        print(f"\n{name} ========", flush=True)
        print(f"Features used: {features}", flush=True)

        #Untuned baseline model
        start = time.time()
        base_cv = cross_validate_scores(base_pipe, x_train, y_train, cv)
        base_time = time.time() - start

        #Tuned model via RandomizedSearchCV
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=search_space,
            n_iter=N_ITER,
            scoring=SCORING,
            cv=cv,
            random_state=SEED,
            n_jobs=-1,
            refit=True,
        )

        start = time.time()
        search.fit(x_train, y_train)
        tune_time = time.time() - start

        #compare the winning pipeline across the errors
        best_pipe = search.best_estimator_
        tuned_cv = cross_validate_scores(best_pipe, x_train, y_train, cv)
        best_models[name] = best_pipe

        #save the best n_iter combinations tried (sorted best to worst RMSE)
        tries = pd.DataFrame(search.cv_results_)[["rank_test_score", "mean_test_score", "std_test_score", "params"]].sort_values("rank_test_score")
        tries["cv_RMSE"] = -tries["mean_test_score"]
        all_results[name] = tries[["rank_test_score", "cv_RMSE", "std_test_score", "params"]]

        #clean parameter dict so it prints and saves to JSON nicely
        cleaned_params = {}
        for k,v in search.best_params_.items():
            cleaned_params[k] = plain(v)

        best_params[name] = cleaned_params

        #to uncomment in Stage 4 to export the winning pipeline
        skops.dump(best_pipe, f"artifacts/tuned/regression/{name}_tuned.skops")

        rows.append({
            "model":name,
            "version":"baseline",
            "cv_RMSE":base_cv["RMSE"],
            "cv_MAE":base_cv["MAE"],
            "cv_R2":base_cv["R2"],
            "seconds":base_time,
        })

        rows.append({
            "model":name,
            "version":"tuned",
            "cv_RMSE":tuned_cv["RMSE"],
            "cv_MAE":tuned_cv["MAE"],
            "cv_R2":tuned_cv["R2"],
            "seconds":tune_time,
        })

        print(
            f"CV RMSE: baseline {base_cv['RMSE']:.4f} -> tuned {tuned_cv['RMSE']:.4f}"
            f"| CV R2: baseline {base_cv['R2']:.4f} -> tuned {tuned_cv['R2']:.4f}"
        )

        print("Best params:", best_params[name])
        print("Top 5 combinations:\n", all_results[name].head(5).to_string(index=False), flush=True)

    results = pd.DataFrame(rows).round(4)
    print("\nSummary of baseline vs tuned models:\n", results.to_string(index=False), flush=True)

    #to ucomment in Stage 4 to save CSV & JSON reports:
    results.to_csv("outputs/regression/tuning_results.csv", index=False)
    with open("outputs/regression/best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)


    return results, all_results, best_models, x_val, y_val


#PLOTTER (BASE V TUNED)

def plot_results(results, all_results):
    #plot 1: grouped bar chart comparing basline vs tuned cv rmse
    #plot 2: per-model bar chart of all n_iter hyperparameter combinations tried vs the baseline line

    table = results.pivot(index="model", columns="version", values="cv_RMSE")[
        ["baseline","tuned"]
    ]
    table.plot(kind="bar", rot=0)
    plt.ylabel("CV RMSE (€)")
    plt.title("Regression models: Baseline v Tuned")
    plt.tight_layout()

    #uncomment in Stage 4 to save figure
    plt.savefig("outputs/regression/baseline_vs_tuned_rmse.png", dpi=150)
    plt.close()

    #PLOT2
    for name, tries in all_results.items():
        base_rmse = results[
            (results["model"] == name) & (results["version"] == "baseline")
        ]["cv_RMSE"].iloc[0]

        scores = tries["cv_RMSE"]
        trial_numbers = range(1, len(tries) + 1)

        #making the y axis dynamic
        low = min(scores.min(), base_rmse)
        high = max(scores.max(), base_rmse)
        pad = max((high - low) *0.15, 0.5)

        plt.figure()
        plt.bar(trial_numbers, scores)
        plt.axhline(base_rmse, color="red", linestyle="--", label="baseline")
        plt.ylim(max(0, low - pad), high + pad)
        plt.xlabel("Combination Rank (1 = Best / Lowest RMSE)")
        plt.ylabel("CV RMSE (€)")
        plt.title(f"{name}: all {len(tries)} combinations tried")
        plt.legend()
        plt.tight_layout()
        # Uncomment in Stage 4 to save figure:
        plt.savefig(f"outputs/regression/{name}_tuning_trials.png", dpi=150)
        plt.close()


#FINAL EVALUATION ON X_VAL

def evaluate_on_validation(best_models, results, x_val, y_val):

    val_rows = []
    for name, pipe in best_models.items():
        preds = pipe.predict(x_val)
        scores = metrics(y_val, preds)
        val_rows.append({
            "model": name,
            "val_RMSE": scores["RMSE"],
            "val_MAE": scores["MAE"],
            "val_R2": scores["R2"],
        })

    val_results = pd.DataFrame(val_rows).sort_values("val_RMSE").round(4)
    val_results.to_csv("outputs/regression/val_results.csv", index=False)

    print("\nFINAL HOLDOUT EVALUATION (Unseen X_val) ========")
    print(val_results.to_string(index=False), flush=True)

    #Pick champion strictly by CV RMSE (never by peeking at X_val)
    tuned_cv = results[results["version"] == "tuned"].sort_values("cv_RMSE")
    champion_name = tuned_cv.iloc[0]["model"]
    champion_pipe = best_models[champion_name]

    y_pred = champion_pipe.predict(x_val)
    residuals = y_val - y_pred

    #Diagnostic Plot 1: Actual vs. Predicted ADR
    plt.figure(figsize=(6, 6))
    plt.scatter(y_val, y_pred, alpha=0.2, s=10)
    low = min(y_val.min(), y_pred.min())
    high = max(y_val.max(), y_pred.max())
    plt.plot([low, high], [low, high], color="red", linestyle="--", label="Perfect Prediction (y = x)")
    plt.xlabel("Actual ADR (€)")
    plt.ylabel("Predicted ADR (€)")
    plt.title(f"{champion_name}: Actual vs. Predicted (X_val)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"outputs/regression/{champion_name}_actual_vs_pred.png", dpi=150)
    plt.close()

    #Diagnostic Plot 2: Residuals vs. Predicted + Residual Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.2, s=10)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted ADR (€)")
    axes[0].set_ylabel("Residual (Actual - Predicted €)")
    axes[0].set_title(f"{champion_name}: Residuals vs. Predicted")

    axes[1].hist(residuals, bins=50, edgecolor="black", alpha=0.75)
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual Error (€)")
    axes[1].set_ylabel("Booking Count")
    axes[1].set_title(f"{champion_name}: Residual Distribution")

    plt.tight_layout()
    plt.savefig(f"outputs/regression/{champion_name}_residuals.png", dpi=150)
    plt.close()

    print(f"\nChampion ({champion_name}) diagnostic plots saved to outputs/regression/")
    return val_results


#FINALLY CONNECTING TO THE CLI

if __name__ == "__main__":
    #run all 4 models
    #python -m src.tuning.regression_tuning

    #or run only specific model/s
    #   python -m src.tuning.regression_tuning ridge
    #   python -m src.tuning.regression_tuning ridge knn

    selected_models = sys.argv[1:] or None
    results, all_results, best_models, x_val, y_val = tune_models(selected_models)
    plot_results(results, all_results)
    evaluate_on_validation(best_models,results,x_val,y_val)
