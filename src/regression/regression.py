import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


'''
Regression Model is trained when making an object
Models will return output according to data (Right now it just says Score)
'''
class Regression:
    #important features according to correlation not used right now because it reduces accuracy
    filtered_features = ['ReservedRoomType','AssignedRoomType','Children','Adults','ReservationStatusYear','ArrivalDateYear','MarketSegment','Agent']

    def __init__(self, x_train: pd.DataFrame, y_train, columns):
        self.transformer = Transformer(columns)
        x_train_transformed = self.transformer.fit_transform(x_train)

        self.linear_regression_model = LinearRegression()
        self.linear_regression_model.fit(x_train_transformed, y_train)
        self.KNN_regression_model =  KNeighborsRegressor(n_neighbors=5)
        self.KNN_regression_model.fit(x_train_transformed,y_train)
        self.DecisionTreeRegressor_model =  DecisionTreeRegressor(max_depth=25, random_state=42)
        self.DecisionTreeRegressor_model.fit(x_train_transformed,y_train)



    #regression metrics required
    def regression_metrics(self,y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        return {
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_true, y_pred),
        }
    
    
    #Models    
    def Linear_Regression(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(val_Data)
        prediction = self.linear_regression_model.predict(x_val_t)
        print(self.regression_metrics(y_val,prediction))
        return prediction

    def KNN_Regression(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(val_Data)
        prediction = self.KNN_regression_model.predict(x_val_t)
        print(self.regression_metrics(y_val,prediction))
        return prediction

    def DecisionTreeRegressor(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(val_Data)
        prediction = self.DecisionTreeRegressor_model.predict(x_val_t)
        print(self.regression_metrics(y_val,prediction))
        return prediction
        
        
        
#--------------------------------------------Functions----------------------------------------------------------
def cross_validate(x_train, y_train, columns, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(x_train)):
        print(f"Fold {fold + 1}/{n_splits} ...", flush=True)   # shows it is running

        x_tr, x_va = x_train.iloc[tr_idx], x_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

        reg = Regression(x_tr, y_tr, columns)
        x_va_t = reg.transformer.transform(x_va)

        models = {
            "Linear": reg.linear_regression_model,
            "KNN": reg.KNN_regression_model,
            "Tree": reg.DecisionTreeRegressor_model,
        }

        for name, m in models.items():
            metrics = reg.regression_metrics(y_va, m.predict(x_va_t))
            rows.append({"fold": fold, "model": name, **metrics})

    results = pd.DataFrame(rows)
    summary = results.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
    return results, summary

#--------------------------------------------Testing Regression-------------------------------------------------


#Data location
datapath = r'data\Raw_data\H2.csv'

#preprocess data
cleaned_data, columns = clean(datapath)
target = 'ADR'

#split data
x_train, x_val, y_train, y_val = split_data(cleaned_data, target, test_size = 0.2)
cv_results, cv_summary = cross_validate(x_train, y_train, columns)
print(cv_results)
print(cv_summary)
#Fit and transform the training data
'''
trans = Transformer(columns)
x_train_transformed = trans.fit_transform(x_train)
x_val_transformed = trans.transform(x_val)
'''
model = Regression(x_train,y_train,columns)
model.Linear_Regression(x_val,y_val)
model.KNN_Regression(x_val,y_val)
model.DecisionTreeRegressor(x_val,y_val)