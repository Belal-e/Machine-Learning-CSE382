from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
import pandas as pd
import numpy as np

#sin cos encoding for cyclical features
def sin_cos_encoder(column, cycle):
    return np.column_stack((np.sin(2 * np.pi * column / cycle), np.cos(2 * np.pi * column / cycle)))

def fit_transform(train_data: pd.DataFrame, columns):
    le = OneHotEncoder(handle_unknown='ignore')
    scaler = StandardScaler()
    day_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 31})
    week_year_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 52})
    month_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 12})
    column_transformer = ColumnTransformer(
        transformers=[
            ('scaler', scaler, columns[1] + columns[3] + [columns[2][0], columns[2][3]]), #integer, float, year columns
            ('encoder', le, columns[0]), #categorical columns
            ('week_year', week_year_transformer, [columns[2][1]]), #week of the year column
            ('day', day_transformer, [columns[2][2], columns[2][5]]), #day of the month columns
            ('month', month_transformer, [columns[2][4]]) #month column
        ],
        remainder='passthrough'
    )
    return column_transformer.fit_transform(train_data), column_transformer

def transform(test_data: pd.DataFrame, column_transformer: ColumnTransformer):
    return column_transformer.transform(test_data)