from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import sys
sys.path.append('..')
from scripts.feature_engineering import create_features_for_prediction

app = Flask(__name__)

# Load model at startup
model_path = 'models/xgboost.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
    print(f" Model loaded from {model_path}")
else:
    model = None
    print(f" Model not found at {model_path}")

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    """Predict default probability for a single customer"""
    
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get data
        data = request.get_json()
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Feature engineering
        df_features = create_features_for_prediction(df)
        
        # Select only features used in training
        # In production, you'd load the feature list from training
        
        # Predict
        probability = float(model.predict_proba(df_features)[0, 1])
        
        # Apply optimal threshold (0.46)
        prediction = int(probability >= 0.46)
        
        # Determine risk level
        if probability < 0.3:
            risk_level = 'low'
        elif probability < 0.5:
            risk_level = 'medium'
        else:
            risk_level = 'high'
        
        return jsonify({
            'prediction': prediction,
            'probability': probability,
            'risk_level': risk_level,
            'threshold_used': 0.46,
            'message': 'Success'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Predict default probability for multiple customers"""
    
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get data
        data = request.get_json()
        df = pd.DataFrame(data)
        
        # Feature engineering
        df_features = create_features_for_prediction(df)
        
        # Predict
        probabilities = model.predict_proba(df_features)[:, 1]
        predictions = (probabilities >= 0.46).astype(int)
        
        # Prepare response
        results = []
        for i in range(len(df)):
            results.append({
                'customer_id': i,
                'prediction': int(predictions[i]),
                'probability': float(probabilities[i]),
                'risk_level': 'high' if probabilities[i] >= 0.5 else 'medium' if probabilities[i] >= 0.3 else 'low'
            })
        
        return jsonify({
            'predictions': results,
            'count': len(results),
            'threshold_used': 0.46
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': type(model).__name__,
        'features': model.feature_names_in_.tolist() if hasattr(model, 'feature_names_in_') else [],
        'classes': model.classes_.tolist() if hasattr(model, 'classes_') else [],
        'threshold': 0.46
    }), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
