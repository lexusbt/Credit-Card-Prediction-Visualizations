import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib
import os

def analyze_shap(model, X_sample, feature_names):
    """Perform SHAP analysis on model"""
    
    print("\n Running SHAP analysis...")
    
    # Create explainer
    if str(type(model)).find('xgboost') > -1:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.KernelExplainer(model.predict_proba, X_sample[:100])
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(X_sample)
    
    # Handle binary classification output
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Take positive class
    
    return explainer, shap_values

def plot_shap_summary(shap_values, X_sample, feature_names, output_path='visualizations/shap_summary.png'):
    """Create SHAP summary plot"""
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" SHAP summary plot saved to {output_path}")

def plot_shap_importance(shap_values, feature_names, output_path='visualizations/shap_importance.png'):
    """Create SHAP feature importance bar plot"""
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, feature_names=feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" SHAP importance plot saved to {output_path}")

def get_top_features(shap_values, feature_names, top_n=10):
    """Get top N features by mean absolute SHAP value"""
    
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_shap)[-top_n:][::-1]
    
    top_features = []
    for idx in top_indices:
        top_features.append({
            'Feature': feature_names[idx],
            'Importance': mean_shap[idx]
        })
    
    return pd.DataFrame(top_features)

def explain_prediction(explainer, shap_values, X_instance, feature_names, instance_idx=0):
    """Explain a single prediction"""
    
    print(f"\n Explaining prediction for instance {instance_idx}:")
    
    # Force plot for single instance
    shap.force_plot(
        explainer.expected_value if not isinstance(explainer.expected_value, list) else explainer.expected_value[1],
        shap_values[instance_idx,:],
        X_instance.iloc[instance_idx,:],
        feature_names=feature_names,
        matplotlib=True,
        show=False
    )
    plt.savefig(f'visualizations/shap_force_plot_{instance_idx}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" Force plot saved to visualizations/shap_force_plot_{instance_idx}.png")

def main():
    """Main SHAP analysis function"""
    
    print("=" * 50)
    print(" SHAP EXPLAINABILITY PIPELINE")
    print("=" * 50)
    
    # Create visualizations directory
    os.makedirs('visualizations', exist_ok=True)
    
    # Load model
    print("\n Loading model...")
    model = joblib.load('models/xgboost.pkl')
    
    # Load data
    print(" Loading data...")
    df = pd.read_csv('data/cleaned/cleaned_credit_default.csv')
    
    # Prepare features
    target = 'default.payment.next.month'
    feature_names = [col for col in df.columns if col not in ['ID', target]]
    X = df[feature_names]
    
    # Take sample for SHAP (computational efficiency)
    X_sample = X.sample(n=500, random_state=42)
    
    # Run SHAP analysis
    explainer, shap_values = analyze_shap(model, X_sample, feature_names)
    
    # Create plots
    plot_shap_summary(shap_values, X_sample, feature_names)
    plot_shap_importance(shap_values, feature_names)
    
    # Get top features
    top_features = get_top_features(shap_values, feature_names)
    print("\n Top 10 Features by SHAP Importance:")
    print(top_features.to_string(index=False))
    
    # Save top features
    top_features.to_csv('reports/top_features_shap.csv', index=False)
    
    # Explain a few instances
    for i in range(min(3, len(X_sample))):
        explain_prediction(explainer, shap_values, X_sample, feature_names, i)
    
    print("\n" + "=" * 50)
    print(" SHAP ANALYSIS COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    main()
