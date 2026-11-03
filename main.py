from src.data.loader import load_dataset
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import fit_transform, transform
from sklearn.linear_model import LinearRegression

#Mock linear regression model for pipeline testing
def main():
    # Load the dataset
    datafile = r"data\Raw_data\H2.csv"
    
    model = LinearRegression()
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
    X_train_transformed, column_transformer = fit_transform(X_train, columns)
        
    # Transform the validation data
    X_val_transformed = transform(X_val, column_transformer)
        
    # Train a linear regression model
    model.fit(X_train_transformed, y_train)
    score = model.score(X_val_transformed, y_val)
    print(f"Model Score: {score}")

if __name__ == "__main__":
    main()