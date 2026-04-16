import mlflow
import mlflow.sklearn
import mlflow.tensorflow
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

def train_with_tracking(X_train, y_train, X_test, y_test):
    """Train models with MLflow tracking"""
    
    mlflow.set_experiment("credit_default_prediction")
    
    results = []
    
    # XGBoost
    with mlflow.start_run(run_name="xgboost"):
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=3.5,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        # Log parameters
        mlflow.log_params({
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "scale_pos_weight": 3.5,
            "model_type": "XGBoost"
        })
        
        # Log metrics
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "auc": roc_auc_score(y_test, y_prob),
            "f1": f1_score(y_test, y_pred)
        }
        
        mlflow.log_metrics(metrics)
        
        # Log model
        mlflow.sklearn.log_model(model, "xgboost_model")
        
        results.append({"model": "XGBoost", **metrics})
        
        print(f" XGBoost logged: AUC={metrics['auc']:.4f}")
    
    # Random Forest
    with mlflow.start_run(run_name="random_forest"):
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        mlflow.log_params({"n_estimators": 100, "model_type": "RandomForest"})
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "auc": roc_auc_score(y_test, y_prob),
            "f1": f1_score(y_test, y_pred)
        }
        
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "random_forest_model")
        
        results.append({"model": "RandomForest", **metrics})
        
        print(f" Random Forest logged: AUC={metrics['auc']:.4f}")
    
    return pd.DataFrame(results)

def train_deep_learning_with_tracking(X_train, y_train, X_test, y_test):
    """Train deep learning models with MLflow tracking"""
    
    with mlflow.start_run(run_name="ann"):
        
        # Log params
        mlflow.log_params({
            "architecture": "64-32-16",
            "dropout": 0.3,
            "batch_norm": True,
            "batch_size": 64,
            "epochs": 50,
            "optimizer": "adam",
            "model_type": "ANN"
        })
        
        # Build model
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=50,
            batch_size=64,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5)],
            verbose=0
        )
        
        # Log metrics
        for metric in ['loss', 'accuracy', 'auc']:
            for epoch, value in enumerate(history.history.get(metric, [])):
                mlflow.log_metric(f"train_{metric}", value, step=epoch)
            for epoch, value in enumerate(history.history.get(f"val_{metric}", [])):
                mlflow.log_metric(f"val_{metric}", value, step=epoch)
        
        # Log final metrics
        y_prob = model.predict(X_test).flatten()
        y_pred = (y_prob >= 0.5).astype(int)
        
        mlflow.log_metrics({
            "final_accuracy": accuracy_score(y_test, y_pred),
            "final_auc": roc_auc_score(y_test, y_prob),
            "final_f1": f1_score(y_test, y_pred)
        })
        
        # Log model
        mlflow.tensorflow.log_model(model, "ann_model")
        
        print(f" ANN logged")

if __name__ == "__main__":
    print(" MLflow Tracking Setup")
    print("Run with: mlflow ui")
