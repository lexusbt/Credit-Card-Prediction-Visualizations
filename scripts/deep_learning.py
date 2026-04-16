import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
import joblib
import os

def create_ann_model(input_dim):
    """Create a feed-forward ANN model"""
    
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(16, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    return model

def create_rnn_model(sequence_length, n_features):
    """Create an RNN/LSTM model for sequential data"""
    
    model = keras.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=(sequence_length, n_features)),
        layers.Dropout(0.3),
        
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.3),
        
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.3),
        
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    return model

def prepare_sequence_data(df, sequence_length=6):
    """Prepare data for RNN/LSTM models"""
    
    # Select temporal features
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    amt_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
    
    sequences = []
    
    for i in range(len(df)):
        seq = []
        for t in range(sequence_length):
            seq.append([
                df.iloc[i][pay_cols[t]],
                df.iloc[i][bill_cols[t]] / 100000,  # Scale bill amounts
                df.iloc[i][amt_cols[t]] / 100000    # Scale payment amounts
            ])
        sequences.append(seq)
    
    return np.array(sequences)

def train_ann(X_train, y_train, X_val, y_val, epochs=50, batch_size=64):
    """Train ANN model"""
    
    print("\n Training ANN model...")
    
    model = create_ann_model(X_train.shape[1])
    
    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_auc',
        mode='max',
        patience=10,
        restore_best_weights=True
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001
    )
    
    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    print(f" ANN training complete. Best validation AUC: {max(history.history['val_auc']):.4f}")
    
    return model, history

def train_rnn(X_train_seq, y_train, X_val_seq, y_val, epochs=50, batch_size=32):
    """Train RNN/LSTM model"""
    
    print("\n Training RNN/LSTM model...")
    
    sequence_length = X_train_seq.shape[1]
    n_features = X_train_seq.shape[2]
    
    model = create_rnn_model(sequence_length, n_features)
    
    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_auc',
        mode='max',
        patience=10,
        restore_best_weights=True
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001
    )
    
    # Train
    history = model.fit(
        X_train_seq, y_train,
        validation_data=(X_val_seq, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    print(f" RNN training complete. Best validation AUC: {max(history.history['val_auc']):.4f}")
    
    return model, history

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluate model performance"""
    
    print(f"\n Evaluating {model_name}...")
    
    # Predict
    y_prob = model.predict(X_test).flatten()
    y_pred = (y_prob >= 0.5).astype(int)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   AUC: {auc:.4f}")
    print(f"   F1 Score: {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"   Confusion Matrix:\n{cm}")
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'f1': f1,
        'predictions': y_pred,
        'probabilities': y_prob
    }

def main():
    """Main execution function"""
    print("=" * 50)
    print(" DEEP LEARNING PIPELINE")
    print("=" * 50)
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Load data
    from model_training import load_and_prepare_data, create_train_test_split, scale_features
    from feature_engineering import engineer_all_features
    
    # Load and prepare data
    X, y = load_and_prepare_data()
    
    # Split data
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    
    # Scale features for ANN
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    
    # Train ANN
    ann_model, ann_history = train_ann(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Save ANN model
    ann_model.save('models/ann_model.h5')
    print(" ANN model saved to models/ann_model.h5")
    
    # Evaluate ANN
    ann_results = evaluate_model(ann_model, X_test_scaled, y_test, "ANN")
    
    # Prepare sequence data for RNN
    print("\n Preparing sequence data for RNN...")
    
    # Combine train and test for full dataset feature engineering
    df_full = X.copy()
    df_full['default.payment.next.month'] = y
    df_full_engineered = engineer_all_features(df_full)
    
    # Get sequences
    X_seq = prepare_sequence_data(df_full_engineered)
    
    # Split sequences
    X_seq_train = X_seq[:len(X_train)]
    X_seq_test = X_seq[len(X_train):]
    
    # Train RNN
    rnn_model, rnn_history = train_rnn(X_seq_train, y_train.values, X_seq_test, y_test.values)
    
    # Save RNN model
    rnn_model.save('models/rnn_model.h5')
    print(" RNN model saved to models/rnn_model.h5")
    
    # Evaluate RNN
    rnn_results = evaluate_model(rnn_model, X_seq_test, y_test.values, "RNN/LSTM")
    
    # Compare results
    print("\n" + "=" * 50)
    print(" DEEP LEARNING COMPARISON")
    print("=" * 50)
    comparison = pd.DataFrame({
        'Model': ['ANN', 'RNN/LSTM'],
        'Accuracy': [ann_results['accuracy'], rnn_results['accuracy']],
        'AUC': [ann_results['auc'], rnn_results['auc']],
        'F1 Score': [ann_results['f1'], rnn_results['f1']]
    })
    print(comparison.to_string(index=False))
    
    # Save comparison
    comparison.to_csv('reports/deep_learning_comparison.csv', index=False)
    
    print("\n" + "=" * 50)
    print(" DEEP LEARNING PIPELINE COMPLETE")
    print("=" * 50)
    
    return ann_model, rnn_model

if __name__ == "__main__":
    main()
