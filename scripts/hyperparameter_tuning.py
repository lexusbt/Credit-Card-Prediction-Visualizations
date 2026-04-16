import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import joblib
import time
import os

def tune_xgboost(X_train, y_train):
    """Hyperparameter tuning for XGBoost"""
    
    print("\n Tuning XGBoost hyperparameters...")
    
    param_dist = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5, 7],
        'gamma': [0, 0.1, 0.2, 0.3, 0.4],
        'scale_pos_weight': [1, 2, 3, 3.5, 4, 5]
    }
    
    xgb = XGBClassifier(random_state=42, eval_metric='auc')
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    random_search = RandomizedSearchCV(
        xgb,
        param_distributions=param_dist,
        n_iter=30,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    start_time = time.time()
    random_search.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    print(f"\n XGBoost tuning completed in {elapsed/60:.2f} minutes")
    print(f"   Best AUC: {random_search.best_score_:.4f}")
    print(f"   Best parameters: {random_search.best_params_}")
    
    # Save results
    results_df = pd.DataFrame(random_search.cv_results_)
    os.makedirs('reports', exist_ok=True)
    results_df.to_csv('reports/xgboost_tuning_results.csv', index=False)
    
    # Save best model
    joblib.dump(random_search.best_estimator_, 'models/xgboost_tuned.pkl')
    
    return random_search.best_estimator_

def tune_random_forest(X_train, y_train):
    """Hyperparameter tuning for Random Forest"""
    
    print("\n Tuning Random Forest hyperparameters...")
    
    param_dist = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [10, 20, 30, 40, 50, None],
        'min_samples_split': [2, 5, 10, 15, 20],
        'min_samples_leaf': [1, 2, 4, 6, 8],
        'max_features': ['sqrt', 'log2', None],
        'bootstrap': [True, False],
        'class_weight': [None, 'balanced', 'balanced_subsample']
    }
    
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    random_search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=30,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    start_time = time.time()
    random_search.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    print(f"\n Random Forest tuning completed in {elapsed/60:.2f} minutes")
    print(f"   Best AUC: {random_search.best_score_:.4f}")
    print(f"   Best parameters: {random_search.best_params_}")
    
    joblib.dump(random_search.best_estimator_, 'models/random_forest_tuned.pkl')
    
    return random_search.best_estimator_

def tune_gradient_boosting(X_train, y_train):
    """Hyperparameter tuning for Gradient Boosting"""
    
    print("\n Tuning Gradient Boosting hyperparameters...")
    
    param_dist = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'min_samples_split': [2, 5, 10, 15, 20],
        'min_samples_leaf': [1, 2, 4, 6, 8],
        'max_features': ['sqrt', 'log2', None]
    }
    
    gb = GradientBoostingClassifier(random_state=42)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    random_search = RandomizedSearchCV(
        gb,
        param_distributions=param_dist,
        n_iter=30,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    start_time = time.time()
    random_search.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    print(f"\n Gradient Boosting tuning completed in {elapsed/60:.2f} minutes")
    print(f"   Best AUC: {random_search.best_score_:.4f}")
    print(f"   Best parameters: {random_search.best_params_}")
    
    joblib.dump(random_search.best_estimator_, 'models/gradient_boosting_tuned.pkl')
    
    return random_search.best_estimator_

if __name__ == "__main__":
    from model_training import load_and_prepare_data, create_train_test_split, apply_smote, scale_features
    
    print("=" * 50)
    print(" HYPERPARAMETER TUNING PIPELINE")
    print("=" * 50)
    
    # Load data
    X, y = load_and_prepare_data()
    
    # Split
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    
    # Apply SMOTE
    X_train_resampled, y_train_resampled = apply_smote(X_train, y_train)
    
    # Scale
    X_train_scaled, X_test_scaled = scale_features(X_train_resampled, X_test)
    
    # Tune models
    best_xgb = tune_xgboost(X_train_scaled, y_train_resampled)
    best_rf = tune_random_forest(X_train_scaled, y_train_resampled)
    best_gb = tune_gradient_boosting(X_train_scaled, y_train_resampled)
    
    print("\n" + "=" * 50)
    print(" HYPERPARAMETER TUNING COMPLETE")
    print("=" * 50)
