"""
MLflow Demonstration: Training a Classification Model
This script demonstrates MLflow's core features including:
- Experiment tracking
- Parameter logging
- Metric logging
- Model logging
- Artifact logging
"""

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os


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


def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """Create and save confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_feature_importance(model, feature_names, output_path):
    """Create and save feature importance plot (for tree-based models)"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]  # Top 10 features
        
        plt.figure(figsize=(10, 6))
        plt.title('Top 10 Feature Importances')
        plt.bar(range(len(indices)), importances[indices])
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        return True
    return False


def train_model(dataset_name='iris', model_type='random_forest', 
                n_estimators=100, max_depth=None, test_size=0.2, random_state=42):
    """
    Train a classification model with MLflow tracking
    
    Args:
        dataset_name: Name of the dataset to use
        model_type: Type of model ('random_forest', 'logistic_regression', 'svm')
        n_estimators: Number of trees (for random_forest)
        max_depth: Maximum depth of trees (for random_forest)
        test_size: Proportion of test set
        random_state: Random seed for reproducibility
    """
    
    # Set experiment name
    mlflow.set_experiment(f"mlflow-demo-{dataset_name}")
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"{model_type}_{dataset_name}"):
        
        # Log parameters
        mlflow.log_param("dataset", dataset_name)
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)
        
        # Load data
        print(f"Loading {dataset_name} dataset...")
        X, y, class_names = load_dataset(dataset_name)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        # Create model based on type
        if model_type == 'random_forest':
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth if max_depth else "None")
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state
            )
        elif model_type == 'logistic_regression':
            model = LogisticRegression(max_iter=1000, random_state=random_state)
        elif model_type == 'svm':
            model = SVC(probability=True, random_state=random_state)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        print(f"Training {model_type} model...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        test_precision = precision_score(y_test, y_pred_test, average='weighted')
        test_recall = recall_score(y_test, y_pred_test, average='weighted')
        test_f1 = f1_score(y_test, y_pred_test, average='weighted')
        
        # Log metrics
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_precision", test_precision)
        mlflow.log_metric("test_recall", test_recall)
        mlflow.log_metric("test_f1_score", test_f1)
        
        print(f"\nResults:")
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Precision: {test_precision:.4f}")
        print(f"Test Recall: {test_recall:.4f}")
        print(f"Test F1 Score: {test_f1:.4f}")
        
        # Create artifacts directory
        artifacts_dir = "artifacts"
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Plot and log confusion matrix
        cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred_test, class_names, cm_path)
        mlflow.log_artifact(cm_path)
        
        # Plot and log feature importance (if applicable)
        fi_path = os.path.join(artifacts_dir, "feature_importance.png")
        if plot_feature_importance(model, X.columns, fi_path):
            mlflow.log_artifact(fi_path)
        
        # Save predictions as CSV
        predictions_df = pd.DataFrame({
            'true_label': y_test.values,
            'predicted_label': y_pred_test,
            'correct': y_test.values == y_pred_test
        })
        predictions_path = os.path.join(artifacts_dir, "predictions.csv")
        predictions_df.to_csv(predictions_path, index=False)
        mlflow.log_artifact(predictions_path)
        
        # Log the model
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name=f"{model_type}_{dataset_name}"
        )
        
        print(f"\nMLflow run completed!")
        print(f"Run ID: {mlflow.active_run().info.run_id}")
        print(f"Experiment ID: {mlflow.active_run().info.experiment_id}")
        
        return model, test_accuracy


def main():
    parser = argparse.ArgumentParser(description='Train a model with MLflow tracking')
    parser.add_argument('--dataset', type=str, default='iris',
                        choices=['iris', 'wine', 'breast_cancer'],
                        help='Dataset to use for training')
    parser.add_argument('--model', type=str, default='random_forest',
                        choices=['random_forest', 'logistic_regression', 'svm'],
                        help='Type of model to train')
    parser.add_argument('--n-estimators', type=int, default=100,
                        help='Number of trees for Random Forest')
    parser.add_argument('--max-depth', type=int, default=None,
                        help='Maximum depth for Random Forest')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proportion of test set')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    train_model(
        dataset_name=args.dataset,
        model_type=args.model,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        test_size=args.test_size,
        random_state=args.random_state
    )


if __name__ == "__main__":
    main()
