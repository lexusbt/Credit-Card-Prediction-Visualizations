import pandas as pd
import numpy as np

def create_payment_features(df):
    """Create features from payment history"""
    df = df.copy()
    
    # Payment status columns (PAY_0 to PAY_6)
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    
    # 1. Number of delayed payments (>0 indicates delay)
    df['num_delayed_payments'] = (df[pay_cols] > 0).sum(axis=1)
    
    # 2. Maximum payment delay
    df['max_payment_delay'] = df[pay_cols].max(axis=1)
    
    # 3. Average payment status
    df['avg_payment_status'] = df[pay_cols].mean(axis=1)
    
    # 4. Number of on-time payments (<=0)
    df['num_ontime_payments'] = (df[pay_cols] <= 0).sum(axis=1)
    
    # 5. Payment status trend (last month - first month)
    df['payment_status_trend'] = df['PAY_0'] - df['PAY_6']
    
    # 6. Recent payment status (last 3 months avg)
    df['recent_payment_status'] = df[['PAY_0', 'PAY_2', 'PAY_3']].mean(axis=1)
    
    # 7. Payment consistency (std dev of payment status)
    df['payment_consistency'] = df[pay_cols].std(axis=1).fillna(0)
    
    return df

def create_credit_features(df):
    """Create features from credit and bill amounts"""
    df = df.copy()
    
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    pay_amt_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
    
    # 1. Average bill amount
    df['avg_bill_amt'] = df[bill_cols].mean(axis=1)
    
    # 2. Maximum bill amount
    df['max_bill_amt'] = df[bill_cols].max(axis=1)
    
    # 3. Bill amount volatility
    df['bill_amt_volatility'] = df[bill_cols].std(axis=1).fillna(0)
    
    # 4. Credit utilization (avg bill / limit)
    df['credit_utilization'] = df['avg_bill_amt'] / df['LIMIT_BAL'].clip(lower=1)
    df['credit_utilization'] = df['credit_utilization'].clip(0, 10)  # Cap at 10x
    
    # 5. Recent credit utilization (last 3 months)
    recent_bills = df[['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3']].mean(axis=1)
    df['recent_credit_utilization'] = recent_bills / df['LIMIT_BAL'].clip(lower=1)
    df['recent_credit_utilization'] = df['recent_credit_utilization'].clip(0, 10)
    
    # 6. Bill amount trend
    df['bill_amt_trend'] = df['BILL_AMT1'] - df['BILL_AMT6']
    
    return df

def create_payment_capacity_features(df):
    """Create features related to payment capacity"""
    df = df.copy()
    
    pay_amt_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    
    # 1. Average payment amount
    df['avg_payment_amt'] = df[pay_amt_cols].mean(axis=1)
    
    # 2. Payment to bill ratio
    total_bill = df[bill_cols].sum(axis=1).clip(lower=1)
    total_payment = df[pay_amt_cols].sum(axis=1)
    df['payment_to_bill_ratio'] = total_payment / total_bill
    df['payment_to_bill_ratio'] = df['payment_to_bill_ratio'].clip(0, 5)
    
    # 3. Recent payment to bill ratio
    recent_bill = df[['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3']].sum(axis=1).clip(lower=1)
    recent_payment = df[['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3']].sum(axis=1)
    df['recent_payment_to_bill'] = recent_payment / recent_bill
    df['recent_payment_to_bill'] = df['recent_payment_to_bill'].clip(0, 5)
    
    # 4. Payment amount volatility
    df['payment_amt_volatility'] = df[pay_amt_cols].std(axis=1).fillna(0)
    
    # 5. Number of zero payments
    df['num_zero_payments'] = (df[pay_amt_cols] == 0).sum(axis=1)
    
    return df

def create_demographic_features(df):
    """Create one-hot encoded demographic features"""
    df = df.copy()
    
    # Sex
    df['SEX_male'] = (df['SEX'] == 1).astype(int)
    df['SEX_female'] = (df['SEX'] == 2).astype(int)
    
    # Education
    df['EDU_graduate'] = (df['EDUCATION'] == 1).astype(int)
    df['EDU_university'] = (df['EDUCATION'] == 2).astype(int)
    df['EDU_high_school'] = (df['EDUCATION'] == 3).astype(int)
    df['EDU_others'] = (df['EDUCATION'] == 4).astype(int)
    
    # Marriage
    df['MAR_married'] = (df['MARRIAGE'] == 1).astype(int)
    df['MAR_single'] = (df['MARRIAGE'] == 2).astype(int)
    df['MAR_others'] = (df['MARRIAGE'] == 3).astype(int)
    
    # Age groups
    df['age_<25'] = (df['AGE'] < 25).astype(int)
    df['age_25-35'] = ((df['AGE'] >= 25) & (df['AGE'] < 35)).astype(int)
    df['age_35-45'] = ((df['AGE'] >= 35) & (df['AGE'] < 45)).astype(int)
    df['age_45-55'] = ((df['AGE'] >= 45) & (df['AGE'] < 55)).astype(int)
    df['age_55+'] = (df['AGE'] >= 55).astype(int)
    
    return df

def create_interaction_features(df):
    """Create interaction features"""
    df = df.copy()
    
    # Credit per age
    df['credit_per_age'] = df['LIMIT_BAL'] / df['AGE'].clip(lower=1)
    
    # High utilization and delayed payment
    df['high_util_delayed'] = ((df['credit_utilization'] > 0.8) & (df['num_delayed_payments'] > 0)).astype(int)
    
    # Low payment with high bill
    df['low_payment_high_bill'] = ((df['payment_to_bill_ratio'] < 0.3) & (df['avg_bill_amt'] > df['LIMIT_BAL'] * 0.5)).astype(int)
    
    return df

def engineer_all_features(df):
    """Apply all feature engineering functions"""
    print(" Engineering features...")
    
    df = create_payment_features(df)
    print("    Payment features created")
    
    df = create_credit_features(df)
    print("    Credit features created")
    
    df = create_payment_capacity_features(df)
    print("    Payment capacity features created")
    
    df = create_demographic_features(df)
    print("    Demographic features created")
    
    df = create_interaction_features(df)
    print("    Interaction features created")
    
    print(f"    Total features: {df.shape[1]}")
    
    return df

def create_features_for_prediction(df):
    """Feature engineering for a single prediction (API use)"""
    # This is a simplified version for real-time predictions
    df = create_payment_features(df)
    df = create_credit_features(df)
    df = create_payment_capacity_features(df)
    df = create_demographic_features(df)
    df = create_interaction_features(df)
    return df

if __name__ == "__main__":
    # Test the feature engineering
    from data_cleaning import create_sample_data
    df = create_sample_data()
    df_engineered = engineer_all_features(df)
    print(f"\n Feature engineering complete. Final shape: {df_engineered.shape}")
