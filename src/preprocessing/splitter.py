from sklearn.model_selection import train_test_split
import pandas as pd


def split_data(df: pd.DataFrame, target_column: str, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_val, y_train, y_val


def filter_train_outliers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_column: str = "ADR",
    quantile: float = 0.99,
):

    # Computes 99th-percentile upper bounds strictly on training data to avoid indirect data leakage from X_val / y_val.

    mask = pd.Series(True, index=X_train.index)

    if target_column == "ADR":
        adr_cap = y_train.quantile(quantile)
        mask = mask & (y_train <= adr_cap)

    if "LeadTime" in X_train.columns:
        leadtime_cap = X_train["LeadTime"].quantile(quantile)
        mask = mask & (X_train["LeadTime"] <= leadtime_cap)

    if "TotalNights" not in X_train.columns:
        if "StaysInWeekendNights" in X_train.columns and "StaysInWeekNights" in X_train.columns:
            total_nights = X_train["StaysInWeekendNights"] + X_train["StaysInWeekNights"]
        else:
            total_nights = None
    else:
        total_nights = X_train["TotalNights"]

    if total_nights is not None:
        total_nights_cap = 20
        mask = mask & (total_nights <= total_nights_cap)

    return X_train.loc[mask].copy(), y_train.loc[mask].copy()