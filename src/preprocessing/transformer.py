from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
import pandas as pd
import numpy as np
from typing import Sequence, Optional

#sin cos encoding for cyclical features
def sin_cos_encoder(column, cycle):
    return np.column_stack((np.sin(2 * np.pi * column / cycle), np.cos(2 * np.pi * column / cycle)))

class Transformer:
    def __init__(self, columns: Sequence[Sequence[str]], features: Optional[Sequence[str]] = None):
        self.columns = columns
        self.features = features
        self.column_transformer = None

    def fit_transform(self, train_data: pd.DataFrame):
        transformed_data, self.column_transformer = fit_transform(train_data, self.columns, self.features)
        return transformed_data

    def transform(self, test_data: pd.DataFrame):
        if self.column_transformer is None:
            raise ValueError("The transformer has not been fitted yet. Call fit_transform first.")
        return transform(test_data, self.column_transformer)

def fit_transform(
    train_data: pd.DataFrame,
    columns: Sequence[Sequence[str]],
    features: Optional[Sequence[str]] = None,
):  
    '''
    Columns: This is a list of column groups provided by the clean() function from cleaner
    Features: Specifies the features to use and scale for this instance of the transformer
    '''
    selected_features = list(train_data.columns) if features is None else list(features)
    invalid_features = [feature for feature in selected_features if feature not in train_data.columns]
    if invalid_features:
        raise ValueError(f"Selected features are missing from training data: {invalid_features}")
    if not selected_features:
        raise ValueError("At least one feature must be selected.")

    selected = set(selected_features)

    def available(group_index):
        if group_index >= len(columns):
            return []
        return [column for column in columns[group_index] if column in selected]

    calendar = columns[2] if len(columns) > 2 else []
    def calendar_columns(indices):
        return [calendar[index] for index in indices if index < len(calendar) and calendar[index] in selected]

    #sin cos encoding for cyclical features
    # def sin_cos_encoder(column, cycle):
    #     return np.column_stack((np.sin(2 * np.pi * column / cycle), np.cos(2 * np.pi * column / cycle)))

    le = OneHotEncoder(handle_unknown='ignore')
    scaler = StandardScaler()
    day_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 31})
    week_year_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 52})
    month_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 12})
    scaler_columns = (
        available(1)
        + available(3)
        + calendar_columns([0, 3])
    )
    encoder_columns = available(0)
    week_columns = calendar_columns([1])
    day_columns = calendar_columns([2, 5])
    month_columns = calendar_columns([4])

    transformers = []
    if scaler_columns:
        transformers.append(('scaler', scaler, scaler_columns))
    if encoder_columns:
        transformers.append(('encoder', le, encoder_columns))
    if week_columns:
        transformers.append(('week_year', week_year_transformer, week_columns))
    if day_columns:
        transformers.append(('day', day_transformer, day_columns))
    if month_columns:
        transformers.append(('month', month_transformer, month_columns))

    transformed_columns = set(
        scaler_columns + encoder_columns + week_columns + day_columns + month_columns
    )
    passthrough_columns = [
        feature for feature in selected_features if feature not in transformed_columns
    ]
    if passthrough_columns:
        transformers.append(('passthrough', 'passthrough', passthrough_columns))

    column_transformer = ColumnTransformer(transformers=transformers, remainder='drop')
    return column_transformer.fit_transform(train_data), column_transformer

def transform(test_data: pd.DataFrame, column_transformer: ColumnTransformer):
    return column_transformer.transform(test_data)