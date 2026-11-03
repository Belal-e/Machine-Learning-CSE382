from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.loader import load_dataset
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer
from sklearn.model_selection import cross_validate, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import numpy as np

#Mock linear regression model for pipeline testing
def main():
    # Load the dataset
    datafile = r"data\Raw_data\H2.csv"
    
    # Clean the dataset
    df, *columns = clean(datafile)
        
    # Split the dataset into training and validation sets
    target_column = 'ADR'  # Replace with your actual target column name
    X_train, X_val, y_train, y_val = split_data(df, target_column)

    # Define the columns for transformation
    columns = [
    [column for column in group if column in X_train.columns]
    for group in columns]
    
    # Fit and transform the training data
    trans = Transformer(columns)
    trans.fit_transform(X_train)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"rmse": "neg_root_mean_squared_error",
               "mae": "neg_mean_absolute_error",
               "r2": "r2"}

    model = LinearRegression()
    lin = Pipeline(steps=[('preprocessor', trans.column_transformer), ('regressor', model)])

    r = cross_validate(lin, X_train, y_train, cv=cv, scoring=scoring)
    print("CV RMSE:", -r["test_rmse"].mean())
    print("CV MAE :", -r["test_mae"].mean())
    print("CV R2  :", r["test_r2"].mean())

    # Train a linear regression model
    lin.fit(X_train, y_train)
    pred = lin.predict(X_val)
    print("Test MAE :", mean_absolute_error(y_val, pred))
    print("Test RMSE:", np.sqrt(mean_squared_error(y_val, pred)))
    print("Test R2  :", r2_score(y_val, pred))

if __name__ == "__main__":
    main()