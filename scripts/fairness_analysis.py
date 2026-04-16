import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

def analyze_fairness(model, X_test, y_test, protected_attributes):
    """Analyze model fairness across protected groups"""

    results = []

    for attr_name, attr_values in protected_attributes.items():
        print(f"\n Analyzing {attr_name}...")

        for group_value, group_name in attr_values.items():
            # Get indices for this group
            mask = X_test[attr_name] == group_value
            if mask.sum() == 0:
                continue

            X_group = X_test[mask]
            y_group = y_test[mask]

            # Predict
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_group)[:, 1]
            else:
                y_prob = model.predict(X_group)

            y_pred = (y_prob >= 0.5).astype(int)

            # Calculate confusion matrix
            cm = confusion_matrix(y_group, y_pred)
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

            # Calculate metrics
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tpr

            results.append({
                'Attribute': attr_name,
                'Group': group_name,
                'Size': mask.sum(),
                'TPR': tpr,
                'TNR': tnr,
                'FPR': fpr,
                'FNR': fnr,
                'Precision': precision,
                'Recall': recall
            })

            print(f"   {group_name}: TPR={tpr:.3f}, FPR={fpr:.3f}")

    return pd.DataFrame(results)

def calculate_fairness_gaps(df_results):
    """Calculate fairness gaps across groups"""

    gaps = []

    for attribute in df_results['Attribute'].unique():
        attr_df = df_results[df_results['Attribute'] == attribute]

        if len(attr_df) < 2:
            continue

        tpr_gap = attr_df['TPR'].max() - attr_df['TPR'].min()
        fpr_gap = attr_df['FPR'].max() - attr_df['FPR'].min()

        gaps.append({
            'Attribute': attribute,
            'TPR Gap': tpr_gap,
            'FPR Gap': fpr_gap,
            'Most Favored': attr_df.loc[attr_df['TPR'].idxmax(), 'Group'],
            'Least Favored': attr_df.loc[attr_df['TPR'].idxmin(), 'Group']
        })

    return pd.DataFrame(gaps)

def get_feature_columns(df):
    """Get feature columns in the correct order"""
    # These are all the feature columns (excluding ID and target)
    feature_cols = [
        'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
        'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
        'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
        'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
    ]

    # Verify all columns exist
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns: {missing_cols}")
        # Use only available columns
        feature_cols = [col for col in feature_cols if col in df.columns]

    return feature_cols

def main():
    """Main fairness analysis function"""
    print("=" * 50)
    print(" FAIRNESS ANALYSIS PIPELINE")
    print("=" * 50)

    # Load model
    print("\n Loading model...")
    model_path = 'models/xgboost.pkl'
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return None, None

    model = joblib.load(model_path)
    print(f"✓ Model loaded (expects {model.n_features_in_} features)")

    # Load cleaned data
    print("\n Loading cleaned data...")
    data_path = 'data/cleaned/cleaned_credit_default.csv'
    if not os.path.exists(data_path):
        print(f"❌ Cleaned data not found at {data_path}")
        return None, None

    df = pd.read_csv(data_path)
    print(f"✓ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Display column info
    print(f"\n Columns in cleaned data:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2d}. {col}")

    # Get feature columns in correct order
    feature_cols = get_feature_columns(df)
    print(f"\n Feature columns ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols, 1):
        print(f"   {i:2d}. {col}")

    # Prepare features and target
    X = df[feature_cols].copy()
    y = df['default.payment.next.month'].copy()

    # Drop ID if it somehow got included (shouldn't happen with feature_cols)
    if 'ID' in X.columns:
        X = X.drop('ID', axis=1)
        print("Dropped ID column from features")

    print(f"\n Prepared feature set: {X.shape}")

    # Create train/test split
    print("\n Creating train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Test set size: {len(X_test)} samples")

    # Verify feature match
    print(f"\n Model expects: {model.n_features_in_} features")
    print(f" Test has: {X_test.shape[1]} features")

    if X_test.shape[1] != model.n_features_in_:
        print(f"\n❌ FEATURE MISMATCH!")
        print(f"   Model expects {model.n_features_in_} features")
        print(f"   Test data has {X_test.shape[1]} features")
        print(f"   Test columns: {list(X_test.columns)}")
        return None, None

    print("Feature match verified!")

    # Define protected attributes with correct column names
    protected_attributes = {
        'SEX': {1: 'Male', 2: 'Female'},
        'EDUCATION': {1: 'Graduate', 2: 'University', 3: 'High School', 4: 'Others'},
        'MARRIAGE': {1: 'Married', 2: 'Single', 3: 'Others'}
    }

    # Analyze fairness
    fairness_results = analyze_fairness(model, X_test, y_test, protected_attributes)

    if fairness_results.empty:
        print("\nNo results generated!")
        return None, None

    # Calculate gaps
    fairness_gaps = calculate_fairness_gaps(fairness_results)

    # Display results
    print("\n" + "=" * 50)
    print(" FAIRNESS METRICS BY GROUP")
    print("=" * 50)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.precision', 3)
    print(fairness_results.to_string(index=False))

    print("\n" + "=" * 50)
    print(" FAIRNESS GAPS")
    print("=" * 50)
    print(fairness_gaps.to_string(index=False))

    # Save results
    os.makedirs('fairness', exist_ok=True)
    fairness_results.to_csv('fairness/fairness_metrics.csv', index=False)
    fairness_gaps.to_csv('fairness/fairness_gaps.csv', index=False)

    # Generate report
    with open('fairness/fairness_report.md', 'w') as f:
        f.write("# Fairness Analysis Report\n\n")
        f.write("## Summary\n\n")
        f.write(f"**Analysis Date:** February 2026\n\n")
        f.write(f"**Model Evaluated:** XGBoost\n\n")
        f.write(f"**Test Set Size:** {len(X_test)} samples\n\n")

        f.write("## Fairness Gaps\n\n")
        f.write(fairness_gaps.to_markdown(index=False))

        f.write("\n\n## Detailed Metrics\n\n")
        f.write(fairness_results.to_markdown(index=False))

        if len(fairness_gaps) > 0:
            max_gap = fairness_gaps['TPR Gap'].max()
            worst_attr = fairness_gaps.loc[fairness_gaps['TPR Gap'].idxmax(), 'Attribute']

            f.write("\n\n## Recommendations\n\n")
            f.write(f"1. Monitor {worst_attr}-based disparities (largest gap at {max_gap:.3f})\n")
            f.write("2. Consider threshold adjustments for high-risk groups\n")
            f.write("3. Regular fairness audits recommended\n")
            f.write("4. Investigate feature importance across protected groups\n")

    print("\nFairness analysis complete!")
    print("   Results saved to fairness/ directory")
    print("   - fairness_metrics.csv")
    print("   - fairness_gaps.csv")
    print("   - fairness_report.md")

    return fairness_results, fairness_gaps

def quick_check():
    """Quick check of data and model compatibility"""
    print("=" * 50)
    print(" QUICK COMPATIBILITY CHECK")
    print("=" * 50)

    # Check if model exists
    if not os.path.exists('models/xgboost.pkl'):
        print("Model not found at 'models/xgboost.pkl'")
        return False

    # Check if cleaned data exists
    if not os.path.exists('data/cleaned/cleaned_credit_default.csv'):
        print("Cleaned data not found at 'data/cleaned/cleaned_credit_default.csv'")
        return False

    # Load model
    model = joblib.load('models/xgboost.pkl')
    print(f"Model loaded (expects {model.n_features_in_} features)")

    # Load data
    df = pd.read_csv('data/cleaned/cleaned_credit_default.csv')
    print(f"Data loaded ({df.shape[1]} columns)")

    # Get feature columns
    feature_cols = get_feature_columns(df)
    print(f"Feature columns defined: {len(feature_cols)}")

    # Check if all feature columns exist
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        print(f" Missing feature columns: {missing}")
    else:
        print("All feature columns present")

    # Check feature count
    if len(feature_cols) == model.n_features_in_:
        print("FEATURE COUNT MATCHES!")
        return True
    else:
        print(f"FEATURE MISMATCH: Model expects {model.n_features_in_}, defined {len(feature_cols)} features")
        print(f"   Model features: {model.n_features_in_}")
        print(f"   Available features: {len(feature_cols)}")
        return False

if __name__ == "__main__":
    # Run quick check first
    if quick_check():
        fairness_results, fairness_gaps = main()
        # print("\n" + "=" * 50)
        # response = input("\nReady for analysis. Proceed with full fairness analysis? (y/n): ")

        # if response.lower() == 'y':
        #     fairness_results, fairness_gaps = main()
        # else:
        #     print("Analysis cancelled.")
    else:
        print("\n❌ Quick check failed. Please fix the issues before proceeding.")
