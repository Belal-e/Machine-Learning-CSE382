import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from src.preprocessing.splitter import split_data, filter_train_outliers
from src.preprocessing.cleaner import clean
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import (add_booking_features, get_classification_features)
from sklearn.model_selection import KFold
import skops.io as sio
import os

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

class Classification:
    def __init__(self, x_train: pd.DataFrame, y_train, columns, features=None, save=True):
        target = 'IsCanceled'
        if features is None:
            features = get_classification_features(include_sparse=False, include_engineered=True)
        self.transformer = Transformer(columns, features)
        x_train_engineered = add_booking_features(x_train)
        x_train_transformed = self.transformer.fit_transform(x_train_engineered)

        self.logisitic_regression_model = LogisticRegression(max_iter=200,random_state=56)
        self.logisitic_regression_model.fit(x_train_transformed, y_train)

        self.KNN_classification_model =  KNeighborsClassifier(n_neighbors=5)
        self.KNN_classification_model.fit(x_train_transformed,y_train)

        self.DecisionTreeClassifier_model =  DecisionTreeClassifier(max_depth=25, class_weight='balanced', random_state=42)
        self.DecisionTreeClassifier_model.fit(x_train_transformed,y_train)

        if save:
            os.makedirs("artifacts/transformers", exist_ok=True)
            os.makedirs("artifacts/untuned/classification", exist_ok=True)
            sio.dump(self.transformer, "artifacts/transformers/classification_transformer.skops")
            sio.dump(self.logisitic_regression_model, "artifacts/untuned/classification/logisitic_regression_classifier_untuned.skops")
            sio.dump(self.KNN_classification_model, "artifacts/untuned/classification/KNN_classifier_untuned.skops")
            sio.dump(self.DecisionTreeClassifier_model, "artifacts/untuned/classification/decision_tree_classifier_untuned.skops")

    #classification metrics required
    def classification_metrics(self,y_true, y_pred, y_prob):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1" : f1_score(y_true, y_pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_true, y_prob)
        }
    
    
    #Models    
    def Logistic_Classification(self, val_Data: pd.DataFrame, y_val):
        if 'IsCanceled' in val_Data.columns:
            val_Data = val_Data.drop(columns='IsCanceled')
        x_val_t = self.transformer.transform(add_booking_features(val_Data))
        prediction = self.logisitic_regression_model.predict(x_val_t)
        probability = self.logisitic_regression_model.predict_proba(x_val_t)[:, 1]
        print(self.classification_metrics(y_val,prediction, probability))
        return prediction

    def KNN_Classification(self, val_Data: pd.DataFrame, y_val):
        if 'IsCanceled' in val_Data.columns:
            val_Data = val_Data.drop(columns='IsCanceled')
        x_val_t = self.transformer.transform(add_booking_features(val_Data))
        prediction = self.KNN_classification_model.predict(x_val_t)
        probability = self.KNN_classification_model.predict_proba(x_val_t)[:, 1]
        print(self.classification_metrics(y_val,prediction, probability))
        return prediction

    def DecisionTreeClassifier(self, val_Data: pd.DataFrame, y_val):
        if 'IsCanceled' in val_Data.columns:
            val_Data = val_Data.drop(columns='IsCanceled')
        x_val_t = self.transformer.transform(add_booking_features(val_Data))
        prediction = self.DecisionTreeClassifier_model.predict(x_val_t)
        probability = self.DecisionTreeClassifier_model.predict_proba(x_val_t)[:, 1]
        print(self.classification_metrics(y_val,prediction, probability))
        return prediction
        
        
        
#--------------------------------------------Functions----------------------------------------------------------

from sklearn.model_selection import StratifiedKFold


def cross_validate(x_train, y_train, columns, features = None, n_splits=5):
    if features is None:
        features = get_classification_features(include_sparse=False, include_engineered=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []

    for fold, (transform_idx, val_idx) in enumerate(kf.split(x_train, y_train)):
        print(f"Fold {fold + 1}/{n_splits} ...", flush=True)

        x_transform, x_val = x_train.iloc[transform_idx], x_train.iloc[val_idx]
        y_transform, y_val = y_train.iloc[transform_idx], y_train.iloc[val_idx]

        clf = Classification(x_transform, y_transform, columns, features)
        x_val_t = clf.transformer.transform(add_booking_features(x_val))

        models = {
            "Linear": clf.logisitic_regression_model,
            "KNN": clf.KNN_classification_model,
            "Tree": clf.DecisionTreeClassifier_model,
        }

        for name, m in models.items():
            prediction = m.predict(x_val_t)
            probability = m.predict_proba(x_val_t)[:, 1]
            metrics = clf.classification_metrics(y_val, prediction, probability)
            rows.append({"fold": fold + 1, "model": name, **metrics})

    results = pd.DataFrame(rows)
    summary = results.groupby("model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].agg(["mean", "std"])
    return results, summary

#--------------------------------------------Testing Classification-------------------------------------------------
if __name__ == "__main__":
    datapath = r'data\Raw_data\H2.csv'
    #split data

    cleaned_data, columns = clean(datapath)
    target = 'IsCanceled'

    x_train, x_val, y_train, y_val = split_data(cleaned_data, target, 0.2, 1)
    x_train, y_train = filter_train_outliers(x_train, y_train, target_column="IsCanceled", quantile=0.99)
    filtered_features = get_classification_features(include_sparse=False, include_engineered=True)
    cv_results, cv_summary = cross_validate(x_train, y_train, columns, filtered_features)
    print(cv_results)
    print(cv_summary)

    model = Classification(x_train, y_train, columns, filtered_features)
    model.Logistic_Classification(x_val, y_val)
    model.KNN_Classification(x_val, y_val)
    model.DecisionTreeClassifier(x_val, y_val)