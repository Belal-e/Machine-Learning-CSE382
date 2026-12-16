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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category= ConvergenceWarning)
warnings.filterwarnings('ignore', message= 'Variables are collinear')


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

    cleaned_data, columns = clean(os.path.join("data", "Raw_data", "H2.csv"))
    features = ['LeadTime', 'ArrivalDateYear', 'ArrivalDateMonth', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth',
                'StaysInWeekendNights', 'StaysInWeekNights', 'Adults', 'Children', 'Babies', 'Meal', 'Country',
                'MarketSegment', 'DistributionChannel', 'IsRepeatedGuest', 'PreviousCancellations',
                'PreviousBookingsNotCanceled', 'ReservedRoomType', 'DepositType', 'Agent', 'CustomerType']

    x_train, x_val, y_train, y_val = split_data(df= cleaned_data, target_column='IsCanceled', test_size= 0.2)

    transformer = Transformer(columns= columns, features= features)
    x_train_transformed = to_dense(transformer.fit_transform(x_train))
    x_val_transformed = to_dense(transformer.transform(x_val))
    print("Columns after preprocessing:", x_train_transformed.shape[1])    # 79: show how many columns the models start with

    # ----- Step 1: How many pca components -----
    k, cumulative, table = choose_components(x_train_transformed= x_train_transformed)
    print("\nVariance kept vs components needed:\n", table.to_string(index= False))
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

    for name in names:
        for rep_name, reducer in representations.items():   # rep_name: representation name, reducer: original/ PCA/ LDA
            print(f"{name} | {rep_name}", flush=True)

            reduce_step = reducer if isinstance("reduce", str) else clone(reducer)

            # PCA/LDA sit inside the pipeline, so they are refitted on the training part of every fold
            pipe = Pipeline([("reduce", reduce_step), ("model", clone(MODELS[name]))]) 

            cv_score = cross_val_score(pipe, x_train_transformed, y_train, cv= cv, scoring= "roc_auc").mean()

            start = time.time()
            pipe.fit(x_train_transformed, y_train)   # fit pipeline on training data
            fit_seconds = time.time() - start
            fitted_reducers[rep_name] = pipe[0]                       # the fitted PCA / LDA inside this pipeline

            val = metrics(y_val, pipe.predict(x_val_transformed), pipe.predict_proba(x_val_transformed)[:, 1])
            train_auc = roc_auc_score(y_train, pipe.predict_proba(x_train_transformed)[:, 1])

            rows.append({"model": name, 
                         "features": rep_name,
                         "n_feautures": sizes[rep_name],
                         "cv_roc_auc": cv_score,
                         "train_roc_auc": train_auc,
                         "fit_seconds": fit_seconds}
                         )

    results = pd.DataFrame(rows).round(4)
    print("\n", results.to_string(index=False))

    # the PCA and LDA objects that were fitted on the whole training set inside the pipelines
    # (the same objects that produced the results above; used for chart 3 and, later, for saving)
    pca = fitted_reducers[f"PCA({k})"]
    lda = fitted_reducers["LDA(1)"]

    # skops.dump(pca, "artifacts/transformers/classification_pca.skops")
    # skops.dump(lda, "artifacts/transformers/classification_lda.skops")
    # results.to_csv("outputs/classification/pca_lda_results.csv", index=False)

    extras = {"cumulative": cumulative, "k": k, "table": table,
              "lda_val": lda.transform(x_val_transformed).ravel(), "y_val": np.asarray(y_val),
              "pca_total_variance": pca.explained_variance_ratio_.sum()}
    return results, extras


def plot_results(results, extras):
    # plot 1: how much variance the first n components keep
    cumulative, k = extras["cumulative"], extras["k"]
    plt.figure()
    plt.plot(range(1, len(cumulative) + 1), cumulative)
    plt.axhline(VARIANCE_TARGET, color="red", linestyle="--", label=f"{int(VARIANCE_TARGET * 100)}% of the variance")
    plt.axvline(k, color="green", linestyle="--", label=f"{k} components")
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA: explained variance")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # plot 2: held-out ROC-AUC of each model with original, PCA and LDA features
    order = list(results["features"].unique())
    table = results.pivot(index="model", columns="features", values="cv_roc_auc")[order]
    table.plot(kind="bar", rot=0)
    plt.ylabel("ROC-AUC (held-out)")
    plt.title("Original vs PCA vs LDA features")
    plt.tight_layout()
    plt.show()

    # plot 3: the single LDA component for each class (why one column can still separate them)
    plt.figure()
    plt.hist(extras["lda_val"][extras["y_val"] == 0], bins=40, alpha=0.6, density=True, label="not canceled")
    plt.hist(extras["lda_val"][extras["y_val"] == 1], bins=40, alpha=0.6, density=True, label="canceled")
    plt.xlabel("LDA component")
    plt.ylabel("Density")
    plt.title("LDA: the one component, by class (held-out)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # python -m src.features.pca_lda_experiment                -> all models
    # python -m src.features.pca_lda_experiment logistic_regression random_forest
    results, extras = run_experiment(sys.argv[1:] or None)
    plot_results(results, extras)
