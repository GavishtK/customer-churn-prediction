import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
import pickle
import json
from pathlib import Path
from preprocess import load_and_preprocess_data

Models={
    'logistic':  LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'random_forest' : RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced'),
    'gradient_boosting' : GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
}

def train_model(X_train, y_train, model_name='logistic', cv_folds=5):
    print(f"\n{'='*60}")
    print(f"Training: {model_name.upper()}")
    print(f"{'='*60}")
    
    model = Models[model_name]
    CV = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    cv_results = cross_validate(model, X_train, y_train, cv=CV, scoring=scoring)
    
    print(f"\nCross-validation results ({cv_folds} folds):")
    for metric in scoring:
        scores = cv_results[f'test_{metric}']
        print(f"{metric.upper():12s}: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    model.fit(X_train, y_train)
    return model, cv_results

def save_model_artifacts(model, scaler, model_name):
    Path('models').mkdir(exist_ok=True)
    
    with open(f'models/{model_name}_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open(f'models/{model_name}_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n✓ Model and Scaler saved to models/{model_name}_*.pkl")

def compare_all_models(X_train, y_train, scaler):
    results = []
    
    for model_name in Models.keys():
        model, cv_results = train_model(X_train, y_train, model_name)
        
        results.append({
            'model': model_name,
            'accuracy': cv_results['test_accuracy'].mean(),
            'precision': cv_results['test_precision'].mean(),
            'recall': cv_results['test_recall'].mean(),
            'f1': cv_results['test_f1'].mean(),
            'roc_auc': cv_results['test_roc_auc'].mean()
        })
        
        save_model_artifacts(model, scaler, model_name)
    
    comparison_df = pd.DataFrame(results).sort_values('roc_auc', ascending=False)
    
    print(f"\n{'='*60}")
    print("Model Comparison (sorted by ROC AUC)")
    print(f"{'='*60}")
    print(comparison_df.to_string(index=False))
    
    comparison_df.to_csv('models/model_comparison.csv', index=False)
    print(f"\n✓ Comparison saved to models/model_comparison.csv")
    
    return comparison_df

if __name__ == '__main__':
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data('data/Telco_customer_churn.csv')
    
    print(f"\nDataset shape:")
    print(f"  Training: {X_train.shape}")
    print(f"  Test: {X_test.shape}")
    print(f"  Churn rate (train): {y_train.mean():.2%}")
    
    comparison = compare_all_models(X_train, y_train, scaler)