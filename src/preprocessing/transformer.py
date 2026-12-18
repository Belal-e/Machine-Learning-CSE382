from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
import calendar
import pandas as pd
import numpy as np
from typing import Sequence, Optional

#sin cos encoding for cyclical features
def sin_cos_encoder(column, cycle):
    return np.column_stack((np.sin(2 * np.pi * column / cycle), np.cos(2 * np.pi * column / cycle)))

#numerical encoding for months
def month_sin_cos_encoder(data):
    if isinstance(data, pd.DataFrame):
        values = data.iloc[:, 0]
    elif isinstance(data, pd.Series):
        values = data
    else:
        values = pd.Series(np.asarray(data).reshape(-1))

    months = {}

    for i in range(1, 13):
        months[calendar.month_name[i].lower()] = i
        months[calendar.month_abbr[i].lower()] = i

    def convert_month(value):
        if pd.isna(value):
            return np.nan

        # Handle numeric values and numeric strings
        try:
            return float(value)
        except (ValueError, TypeError):
            pass

        # Handle month names and abbreviations
        return months.get(str(value).strip().lower(), np.nan)

    month_numbers = values.map(convert_month)

    invalid = month_numbers.isna() | ~month_numbers.between(1, 12)

    if invalid.any():
        invalid_values = values[invalid].unique().tolist()
        raise ValueError(
            f"Invalid ArrivalDateMonth values: {invalid_values}"
        )

    return sin_cos_encoder(month_numbers.to_numpy(), 12)

#normalize strings
def normalize_string_columns(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    string_columns = data.select_dtypes(
        include=["str", "string"]
    ).columns

    for column in string_columns:
        data[column] = data[column].astype(object)

    if "Agent" in data.columns:
        data["Agent"] = (
            data["Agent"]
            .astype(str)
            .str.strip()
        )

    return data

class Transformer(TransformerMixin, BaseEstimator):
    def __init__(self, columns: Sequence[Sequence[str]], features: Optional[Sequence[str]] = None):
        self.columns = columns
        self.features = features
        self.column_transformer: Optional[ColumnTransformer] = None

    def set_unfitted_column_transformer(self, data: pd.DataFrame) -> ColumnTransformer:
        self.column_transformer = _create_column_transformer(data, self.columns, self.features)
        return self.column_transformer

    def fit(self, X: pd.DataFrame, y=None):
        X = normalize_string_columns(X)
        column_transformer = self.set_unfitted_column_transformer(X)
        column_transformer.fit(X, y)
        return self

    def transform(self, test_data: pd.DataFrame):
        if self.column_transformer is None:
            raise ValueError("The transformer has not been fitted yet. Call fit first.")
        test_data = normalize_string_columns(test_data)
        return transform(test_data, self.column_transformer)

def fit_transform(
    train_data: pd.DataFrame,
    columns: Sequence[Sequence[str]],
    features: Optional[Sequence[str]] = None,
):  
    train_data = normalize_string_columns(train_data)
    column_transformer = _create_column_transformer(train_data, columns, features)
    return column_transformer.fit_transform(train_data), column_transformer

def _create_column_transformer(
    data: pd.DataFrame,
    columns: Sequence[Sequence[str]],
    features: Optional[Sequence[str]] = None,
) -> ColumnTransformer:
    '''
    Columns: This is a list of column groups provided by the clean() function from cleaner
    Features: Specifies the features to use and scale for this instance of the transformer
    '''
    selected_features = list(data.columns) if features is None else list(features)
    invalid_features = [feature for feature in selected_features if feature not in data.columns]
    if invalid_features:
        raise ValueError(f"Selected features are missing from training data: {invalid_features}")
    if not selected_features:
        raise ValueError("At least one feature must be selected.")

    selected = set(selected_features)

    def available(group_index):
        if group_index >= len(columns):
            return []
        return [column for column in columns[group_index] if column in selected]

    def selected_calendar_columns(names):
        return [name for name in names if name in selected]

    scaler = StandardScaler()
    day_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 31})
    week_year_transformer = FunctionTransformer(sin_cos_encoder, kw_args={'cycle': 52})
    month_transformer = FunctionTransformer(month_sin_cos_encoder)
    scaler_columns = (
        available(1)
        + available(3)
        + selected_calendar_columns(['ArrivalDateYear', 'ReservationStatusYear'])
    )
    encoder_columns = available(0)
    country_columns = [column for column in encoder_columns if column == 'Country']
    agent_columns = [column for column in encoder_columns if column == "Agent"]
    other_encoder_columns = [column for column in encoder_columns if column not in ("Country", "Agent")]
    week_columns = selected_calendar_columns(['ArrivalDateWeekNumber'])
    day_columns = selected_calendar_columns(['ArrivalDateDayOfMonth', 'ReservationStatusDay'])
    month_columns = selected_calendar_columns(['ArrivalDateMonth', 'ReservationStatusMonth'])


    transformers = []
    if other_encoder_columns:
        transformers.append((
            'encoder',
            OneHotEncoder(handle_unknown='ignore'),
            other_encoder_columns,
        ))
    if country_columns:
        transformers.append((
            'country_encoder',
            OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=500),
            country_columns,
        ))
    if agent_columns:
        transformers.append((
            "agent_encoder",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=500,
            ),
            agent_columns,
        ))
    if week_columns:
        transformers.append(('week_year', week_year_transformer, week_columns))
    if day_columns:
        transformers.append(('day', day_transformer, day_columns))
    if month_columns:
        transformers.append(('month', month_transformer, month_columns))

    assigned_columns = set(
        scaler_columns + encoder_columns + week_columns + day_columns + month_columns + available(4)
    )
    engineered_columns = [
        feature for feature in selected_features if feature not in assigned_columns
    ]
    engineered_numeric_columns = [
        feature for feature in engineered_columns
        if pd.api.types.is_numeric_dtype(data[feature])
        and not pd.api.types.is_bool_dtype(data[feature])
    ]
    engineered_categorical_columns = [
        feature for feature in engineered_columns
        if feature not in engineered_numeric_columns
    ]
    scaler_columns += engineered_numeric_columns
    if scaler_columns:
        transformers.insert(0, ('scaler', scaler, scaler_columns))
    if engineered_categorical_columns:
        transformers.append((
            'engineered_encoder',
            OneHotEncoder(handle_unknown='ignore'),
            engineered_categorical_columns,
        ))

    transformed_columns = set(
        scaler_columns + encoder_columns + week_columns + day_columns + month_columns + engineered_categorical_columns
    )
    passthrough_columns = [
        feature for feature in selected_features if feature not in transformed_columns
    ]
    if passthrough_columns:
        transformers.append(('passthrough', 'passthrough', passthrough_columns))

    return ColumnTransformer(transformers=transformers, remainder='drop')

def transform(test_data: pd.DataFrame, column_transformer: ColumnTransformer):
    return column_transformer.transform(test_data)