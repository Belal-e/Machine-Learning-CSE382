import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data, filter_train_outliers
from src.preprocessing.transformer import Transformer
from src.features.feature_engineering import (add_booking_features, get_regression_features)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
import skops.io as sio
import os

'''
Regression Model is trained when making an object
Models will return output according to data (Right now it just says Score)
'''
class Regression:
    def __init__(self, x_train: pd.DataFrame, y_train, columns, features=None, save=True):
        if features is None:
            features = get_regression_features(include_sparse=True, include_engineered=True)
        self.transformer = Transformer(columns, features)
        x_train_engineered = add_booking_features(x_train)
        x_train_transformed = self.transformer.fit_transform(x_train_engineered)

        self.linear_regression_model = LinearRegression()
        self.linear_regression_model.fit(x_train_transformed, y_train)

        self.KNN_regression_model = KNeighborsRegressor()
        self.KNN_regression_model.fit(x_train_transformed, y_train)

        self.RandomForestRegressor_model = RandomForestRegressor(max_depth=20, random_state=42)
        self.RandomForestRegressor_model.fit(x_train_transformed, y_train)

        if save:
            os.makedirs("artifacts/transformers", exist_ok=True)
            os.makedirs("artifacts/untuned/regression", exist_ok=True)
            sio.dump(self.transformer, "artifacts/transformers/regression_transformer.skops")
            sio.dump(self.linear_regression_model, "artifacts/untuned/regression/linear_regression_untuned.skops")
            sio.dump(self.KNN_regression_model, "artifacts/untuned/regression/knn_regressor_untuned.skops")
            sio.dump(self.RandomForestRegressor_model, "artifacts/untuned/regression/random_forest_regressor_untuned.skops")

    @classmethod
    def load_untuned(cls):
        obj = cls.__new__(cls)
        obj.transformer = load_skops_file("artifacts/transformers/regression_transformer.skops")
        obj.linear_regression_model = load_skops_file("artifacts/untuned/regression/linear_regression_untuned.skops")
        obj.KNN_regression_model = load_skops_file("artifacts/untuned/regression/knn_regressor_untuned.skops")
        obj.RandomForestRegressor_model = load_skops_file("artifacts/untuned/regression/random_forest_regressor_untuned.skops")
        return obj

    #regression metrics required
    def regression_metrics(self,y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        return {
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_true, y_pred)
        }
    
    
    #Models    
    def Linear_Regression(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(add_booking_features(val_Data))
        prediction = self.linear_regression_model.predict(x_val_t)
        print(self.regression_metrics(y_val,prediction))
        return prediction

    def KNN_Regression(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(add_booking_features(val_Data))
        prediction = self.KNN_regression_model.predict(x_val_t)
        print(self.regression_metrics(y_val,prediction))
        return prediction

    def RandomForestRegressor(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(add_booking_features(val_Data))
        prediction = self.RandomForestRegressor_model.predict(x_val_t)
        print(self.regression_metrics(y_val,prediction))
        return prediction
        
        
        
#--------------------------------------------Functions----------------------------------------------------------
def cross_validate(x_train, y_train, columns, features=None, n_splits=5):
    if features is None:
        features = get_regression_features(include_sparse=True, include_engineered=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(x_train)):
        print(f"Fold {fold + 1}/{n_splits} ...", flush=True)   # shows it is running

        x_tr, x_va = x_train.iloc[tr_idx], x_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

        reg = Regression(x_tr, y_tr, columns, features, save=False)
        x_va_t = reg.transformer.transform(add_booking_features(x_va))

        models = {
            "Linear": reg.linear_regression_model,
            "KNN": reg.KNN_regression_model,
            "Tree": reg.RandomForestRegressor_model,
        }

        for name, m in models.items():
            metrics = reg.regression_metrics(y_va, m.predict(x_va_t))
            rows.append({"fold": fold, "model": name, **metrics})

    results = pd.DataFrame(rows)
    summary = results.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
    return results, summary

def load_skops_file(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Saved model not found at '{path}'.... Train and export it first"
        )
    untrusted_types = sio.get_untrusted_types(file=path)
    return sio.load(path, trusted=untrusted_types)

def load_tuned_model(model_name: str = "hist_gradient_boosting"):
    path = f"artifacts/tuned/regression/{model_name}_tuned.skops"
    return load_skops_file(path)

#--------------------------------------------Testing Regression-------------------------------------------------
if __name__ == "__main__":
    #Data location
    datapath = r'data\Raw_data\H2.csv'

    #preprocess data
    cleaned_data, columns = clean(datapath)
    target = 'ADR'
    #split data
    x_train, x_val, y_train, y_val = split_data(cleaned_data, target, test_size = 0.2)
    x_train, y_train = filter_train_outliers(x_train, y_train, target_column="ADR", quantile=0.99)
    filtered_features = get_regression_features(include_sparse=True, include_engineered=True)
    cv_results, cv_summary = cross_validate(x_train, y_train, columns, filtered_features)
    print(cv_results)
    print(cv_summary)
    #Fit and transform the training data
    '''
    trans = Transformer(columns)
    x_train_transformed = trans.fit_transform(x_train)
    x_val_transformed = trans.transform(x_val)
    '''
    model = Regression(x_train, y_train, columns, filtered_features)
    model.Linear_Regression(x_val, y_val)
    model.KNN_Regression(x_val, y_val)
    model.RandomForestRegressor(x_val, y_val)

    # Verify loading the tuned champion (passes raw x_val — pipeline handles FE + scaling)
    tuned_hgb = load_tuned_model("hist_gradient_boosting")
    hgb_preds = tuned_hgb.predict(x_val)
    mse = mean_squared_error(y_val, hgb_preds)
    print("Loaded Tuned HGB:", {
        "MAE": mean_absolute_error(y_val, hgb_preds),
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_val, hgb_preds),
    })