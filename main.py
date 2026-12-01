from src.classification.classification import Classification as clf
from src.regression.regression import Regression as reg
from src.clustering.clustering import Clustering as cls
from src.preprocessing.cleaner import clean
import argparse

def main():
    datapath = r'data\Raw_data\H2.csv'

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("analyze", help="Run the analysis")

    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument(
        "--task", 
        required=True, 
        choices=["regression", "classification"],
        help="ML task"
    )
    train_parser.add_argument(
        "--model", 
        required=True, 
        choices=["random_forest", "linear", "logistic", "knn", "all"], 
        help="Model to train. ex: linear"
    )

    cluster_parser = subparsers.add_parser("cluster", help="Run a clustering algorithm")
    cluster_parser.add_argument(
        "--algorithm", 
        required=True, 
        choices=["kmeans", "dbscan", "agglomerative"],
        help="Clustering algorithm. ex: kmeans"
    )

    tune_parser = subparsers.add_parser("tune", help="Tune a model")
    tune_parser.add_argument(
        "--task", 
        required=True, 
        choices=["regression", "classification"],
        help="ML task"
    )
    tune_parser.add_argument(
        "--model", 
        required=True, 
        choices=["random_forest", "linear", "logistic", "knn", "all"], 
        help="Model to train. ex: linear"
    )

    predict_parser = subparsers.add_parser("predict", help="Make a prediction")
    predict_parser.add_argument(
        "--task", 
        required=True, 
        choices=["regression", "classification"],
        help="ML task"
    )

    evaluation_parser = subparsers.add_parser("evaluation", help="Evaluate")
    evaluation_parser.add_argument(
        "--task", 
        required=True, 
        choices=["regression", "classification"],
        help="ML task"
    )
    evaluation_parser.add_argument(
        "--model", 
        required=True, 
        choices=["random_forest", "linear", "logistic", "knn", "all"], 
        help="Model to train. ex: linear"
    )
    
    args = parser.parse_args()

    if args.command.lower() == "analyze":
        pass

    if args.command.lower() == "train":
        cleaned_data, columns = clean(datapath)
        pass

    if args.command.lower() == "cluster":
        cleaned_data, columns = clean(datapath)
        pass

    if args.command.lower() == "tune":
        pass
    
    if args.command.lower() == "predict":
        pass

    if args.command.lower() == "evaluate":
        pass
    

if __name__ == "__main__":
    main()