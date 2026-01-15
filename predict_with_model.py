"""
MLflow Demonstration: Loading and Using Saved Models
This script demonstrates how to load models from MLflow and make predictions
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import argparse


def load_dataset(dataset_name='iris'):
    """Load a sample dataset for demonstration"""
    datasets = {
        'iris': load_iris(),
        'wine': load_wine(),
        'breast_cancer': load_breast_cancer()
    }
    
    if dataset_name not in datasets:
        raise ValueError(f"Dataset must be one of {list(datasets.keys())}")
    
    data = datasets[dataset_name]
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    
    return X, y, data.target_names


def predict_with_run_id(run_id, dataset_name='iris', n_samples=5):
    """
    Load a model using its run ID and make predictions
    
    Args:
        run_id: MLflow run ID
        dataset_name: Dataset to use for predictions
        n_samples: Number of samples to predict
    """
    
    print(f"Loading model from run: {run_id}")
    
    # Load the model
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)
    
    print(f"Model loaded successfully!")
    
    # Load dataset
    X, y, class_names = load_dataset(dataset_name)
    
    # Select random samples
    indices = np.random.choice(len(X), size=n_samples, replace=False)
    X_samples = X.iloc[indices]
    y_true = y.iloc[indices]
    
    # Make predictions
    predictions = model.predict(X_samples)
    
    # Display results
    print(f"\nPredictions on {n_samples} random samples:")
    print(f"{'Sample':<10} {'True Label':<20} {'Predicted Label':<20} {'Match':<10}")
    print(f"{'-' * 70}")
    
    for i, (idx, pred, true) in enumerate(zip(indices, predictions, y_true)):
        true_name = class_names[true]
        pred_name = class_names[pred]
        match = "✓" if pred == true else "✗"
        print(f"{i+1:<10} {true_name:<20} {pred_name:<20} {match:<10}")
    
    accuracy = np.mean(predictions == y_true)
    print(f"\nAccuracy on these samples: {accuracy:.2%}")


def predict_with_model_name(model_name, dataset_name='iris', n_samples=5, version=None):
    """
    Load a model using its registered name and make predictions
    
    Args:
        model_name: Registered model name
        dataset_name: Dataset to use for predictions
        n_samples: Number of samples to predict
        version: Model version (defaults to latest)
    """
    
    if version:
        model_uri = f"models:/{model_name}/{version}"
        print(f"Loading model: {model_name} (version {version})")
    else:
        model_uri = f"models:/{model_name}/latest"
        print(f"Loading model: {model_name} (latest version)")
    
    try:
        # Load the model
        model = mlflow.sklearn.load_model(model_uri)
        print(f"Model loaded successfully!")
        
        # Load dataset
        X, y, class_names = load_dataset(dataset_name)
        
        # Select random samples
        indices = np.random.choice(len(X), size=n_samples, replace=False)
        X_samples = X.iloc[indices]
        y_true = y.iloc[indices]
        
        # Make predictions
        predictions = model.predict(X_samples)
        
        # Display results
        print(f"\nPredictions on {n_samples} random samples:")
        print(f"{'Sample':<10} {'True Label':<20} {'Predicted Label':<20} {'Match':<10}")
        print(f"{'-' * 70}")
        
        for i, (idx, pred, true) in enumerate(zip(indices, predictions, y_true)):
            true_name = class_names[true]
            pred_name = class_names[pred]
            match = "✓" if pred == true else "✗"
            print(f"{i+1:<10} {true_name:<20} {pred_name:<20} {match:<10}")
        
        accuracy = np.mean(predictions == y_true)
        print(f"\nAccuracy on these samples: {accuracy:.2%}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print(f"\nMake sure the model is registered. You can check available models with:")
        print(f"  mlflow models list")


def list_recent_runs(experiment_name, n=5):
    """
    List recent runs from an experiment
    
    Args:
        experiment_name: Name of the experiment
        n: Number of recent runs to display
    """
    
    # Get experiment
    experiment = mlflow.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        print(f"Experiment '{experiment_name}' not found.")
        print(f"\nAvailable experiments:")
        for exp in mlflow.search_experiments():
            print(f"  - {exp.name}")
        return
    
    # Search runs
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=n
    )
    
    if len(runs) == 0:
        print(f"No runs found in experiment '{experiment_name}'")
        return
    
    print(f"\nRecent runs in experiment '{experiment_name}':")
    print(f"{'Run ID':<35} {'Model Type':<20} {'Test Accuracy':<15} {'Status':<10}")
    print(f"{'-' * 85}")
    
    for _, run in runs.iterrows():
        run_id = run['run_id']
        model_type = run.get('params.model_type', 'N/A')
        accuracy = run.get('metrics.test_accuracy', 0)
        status = run['status']
        
        print(f"{run_id:<35} {model_type:<20} {accuracy:<15.4f} {status:<10}")
    
    print(f"\nTo use a model, run:")
    print(f"  python predict_with_model.py --run-id <RUN_ID>")


def main():
    parser = argparse.ArgumentParser(description='Load and use MLflow models for predictions')
    parser.add_argument('--run-id', type=str, default=None,
                        help='MLflow run ID to load model from')
    parser.add_argument('--model-name', type=str, default=None,
                        help='Registered model name to load')
    parser.add_argument('--version', type=int, default=None,
                        help='Model version (for registered models)')
    parser.add_argument('--dataset', type=str, default='iris',
                        choices=['iris', 'wine', 'breast_cancer'],
                        help='Dataset to use for predictions')
    parser.add_argument('--n-samples', type=int, default=5,
                        help='Number of samples to predict')
    parser.add_argument('--list-runs', action='store_true',
                        help='List recent runs from experiment')
    parser.add_argument('--experiment', type=str, default='mlflow-demo-iris',
                        help='Experiment name (for --list-runs)')
    
    args = parser.parse_args()
    
    if args.list_runs:
        list_recent_runs(args.experiment)
    elif args.run_id:
        predict_with_run_id(args.run_id, args.dataset, args.n_samples)
    elif args.model_name:
        predict_with_model_name(args.model_name, args.dataset, args.n_samples, args.version)
    else:
        print("Please provide either --run-id, --model-name, or --list-runs")
        print("\nExamples:")
        print("  # List recent runs")
        print("  python predict_with_model.py --list-runs --experiment mlflow-demo-iris")
        print("\n  # Predict using run ID")
        print("  python predict_with_model.py --run-id <RUN_ID>")
        print("\n  # Predict using registered model")
        print("  python predict_with_model.py --model-name random_forest_iris")


if __name__ == "__main__":
    main()
