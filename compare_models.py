"""
MLflow Demonstration: Comparing Multiple Models
This script trains multiple models and logs them to MLflow for comparison
"""

import mlflow
from train_model import train_model


def compare_models(dataset_name='iris'):
    """
    Train multiple models with different configurations and compare them
    """
    
    print(f"=" * 60)
    print(f"Comparing Models on {dataset_name} Dataset")
    print(f"=" * 60)
    
    # Set experiment
    mlflow.set_experiment(f"mlflow-demo-{dataset_name}")
    
    # Configuration for different models
    model_configs = [
        {
            'name': 'Random Forest (100 trees)',
            'model_type': 'random_forest',
            'n_estimators': 100,
            'max_depth': None
        },
        {
            'name': 'Random Forest (50 trees, depth=5)',
            'model_type': 'random_forest',
            'n_estimators': 50,
            'max_depth': 5
        },
        {
            'name': 'Random Forest (200 trees, depth=10)',
            'model_type': 'random_forest',
            'n_estimators': 200,
            'max_depth': 10
        },
        {
            'name': 'Logistic Regression',
            'model_type': 'logistic_regression',
            'n_estimators': 100,  # Not used but needed for function signature
            'max_depth': None
        },
        {
            'name': 'Support Vector Machine',
            'model_type': 'svm',
            'n_estimators': 100,  # Not used but needed for function signature
            'max_depth': None
        }
    ]
    
    results = []
    
    # Train each model
    for config in model_configs:
        print(f"\n{'=' * 60}")
        print(f"Training: {config['name']}")
        print(f"{'=' * 60}")
        
        model, accuracy = train_model(
            dataset_name=dataset_name,
            model_type=config['model_type'],
            n_estimators=config['n_estimators'],
            max_depth=config['max_depth']
        )
        
        results.append({
            'name': config['name'],
            'accuracy': accuracy
        })
    
    # Print summary
    print(f"\n{'=' * 60}")
    print(f"COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Model':<40} {'Test Accuracy':>15}")
    print(f"{'-' * 60}")
    
    # Sort by accuracy
    results.sort(key=lambda x: x['accuracy'], reverse=True)
    
    for result in results:
        print(f"{result['name']:<40} {result['accuracy']:>15.4f}")
    
    print(f"\n{'=' * 60}")
    print(f"Best Model: {results[0]['name']} (Accuracy: {results[0]['accuracy']:.4f})")
    print(f"{'=' * 60}")
    print(f"\nView results in MLflow UI:")
    print(f"  mlflow ui")
    print(f"  Then open: http://localhost:5000")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Compare multiple models with MLflow')
    parser.add_argument('--dataset', type=str, default='iris',
                        choices=['iris', 'wine', 'breast_cancer'],
                        help='Dataset to use for comparison')
    
    args = parser.parse_args()
    compare_models(args.dataset)
