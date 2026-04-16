import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load cleaned data and prepare for modeling"""
    print(" Loading data...")
    
    # Load cleaned data
    df = pd.read_csv('data/cleaned/cleaned_credit_default.csv')
    
    # Define target
    target = 'default.payment.next.month'
    y = df[target]
    
    # Select features (exclude ID and target)
    feature_cols = [col for col in df.columns if col not in ['ID', target]]
    X = df[feature_cols]
    
    print(f"   Features: {X.shape[1]}")
    print(f"   Samples: {len(X)}")
    print(f"   Default rate: {y.mean()*100:.1f}%")
    
    return X, y

def create_train_test_split(X, y):
    """Create train/test split with stratification"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n Data split:")
    print(f"   Train: {len(X_train)} samples ({y_train.mean()*100:.1f}% default)")
    print(f"   Test:  {len(X_test)} samples ({y_test.mean()*100:.1f}% default)")
    
    return X_train, X_test, y_train, y_test

def apply_smote(X_train, y_train):
    """Apply SMOTE to handle class imbalance"""
    print("\n Applying SMOTE...")
    
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"   Before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"   After SMOTE: {pd.Series(y_train_resampled).value_counts().to_dict()}")
    
    return X_train_resampled, y_train_resampled

def scale_features(X_train, X_test):
    """Scale features using StandardScaler"""
    print("\n Scaling features...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    
    return X_train_scaled, X_test_scaled

def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and evaluate"""
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='logloss'),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = []
    
    for name, model in models.items():
        print(f"\n Training {name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1 Score': f1_score(y_test, y_pred),
            'AUC': roc_auc_score(y_test, y_prob)
        }
        
        results.append(metrics)
        
        print(f"   Accuracy: {metrics['Accuracy']:.4f}")
        print(f"   AUC: {metrics['AUC']:.4f}")
        print(f"   F1: {metrics['F1 Score']:.4f}")
        
        # Save model
        filename = f"models/{name.lower().replace(' ', '_')}.pkl"
        joblib.dump(model, filename)
        print(f"    Saved to {filename}")
        
        # Save confusion matrix data
        cm = confusion_matrix(y_test, y_pred)
        np.save(f"models/cm_{name.lower().replace(' ', '_')}.npy", cm)
    
    return pd.DataFrame(results)

def calculate_profit_curves(models_dict, X_test, y_test):
    """Calculate profit at different thresholds"""
    
    # Cost matrix
    fn_cost = -5000  # False Negative (missed default)
    fp_cost = -1000  # False Positive (false alarm)
    tp_value = 250   # True Positive (correct default)
    tn_value = 0     # True Negative (correct non-default)
    
    results = []
    
    for name, model in models_dict.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        
        profits = []
        thresholds = np.arange(0.2, 0.8, 0.01)
        
        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            
            # Calculate confusion matrix elements
            tn = ((y_test == 0) & (y_pred == 0)).sum()
            fp = ((y_test == 0) & (y_pred == 1)).sum()
            fn = ((y_test == 1) & (y_pred == 0)).sum()
            tp = ((y_test == 1) & (y_pred == 1)).sum()
            
            profit = tn * tn_value + fp * fp_cost + fn * fn_cost + tp * tp_value
            profits.append(profit)
        
        best_idx = np.argmax(profits)
        results.append({
            'Model': name,
            'Optimal Threshold': thresholds[best_idx],
            'Max Profit': profits[best_idx]
        })
    
    return pd.DataFrame(results)

def main():
    """Main execution function"""
    print("=" * 50)
    print(" MODEL TRAINING PIPELINE")
    print("=" * 50)
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Load and prepare data
    X, y = load_and_prepare_data()
    
    # Split data
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    
    # Apply SMOTE to training data only
    X_train_resampled, y_train_resampled = apply_smote(X_train, y_train)
    
    # Scale features
    X_train_scaled, X_test_scaled = scale_features(X_train_resampled, X_test)
    
    # Train models
    results_df = train_models(X_train_scaled, y_train_resampled, X_test_scaled, y_test)
    
    # Display results
    print("\n" + "=" * 50)
    print(" MODEL PERFORMANCE SUMMARY")
    print("=" * 50)
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv('reports/model_performance.csv', index=False)
    print("\n Results saved to reports/model_performance.csv")
    
    # Load trained models for profit calculation
    models = {}
    for name in results_df['Model']:
        filename = f"models/{name.lower().replace(' ', '_')}.pkl"
        if os.path.exists(filename):
            models[name] = joblib.load(filename)
    
    # Calculate profit curves
    if models:
        profit_results = calculate_profit_curves(models, X_test_scaled, y_test)
        print("\n" + "=" * 50)
        print(" PROFIT OPTIMIZATION RESULTS")
        print("=" * 50)
        print(profit_results.to_string(index=False))
        profit_results.to_csv('reports/profit_optimization.csv', index=False)
    
    print("\n" + "=" * 50)
    print(" MODEL TRAINING COMPLETE")
    print("=" * 50)
    
    return results_df

if __name__ == "__main__":
    main()
