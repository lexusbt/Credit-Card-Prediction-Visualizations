import pandas as pd
import numpy as np
import os

def load_data(filepath='data/raw/credit_default.csv'):
    """Load the UCI Credit Card dataset"""
    if not os.path.exists(filepath):
        print(f"  Warning: {filepath} not found. Creating sample data for testing...")
        return create_sample_data()

    df = pd.read_csv(filepath)
    print(f" Loaded {len(df)} rows from {filepath}")
    return df

def create_sample_data():
    """Create sample data for testing when real data is not available"""
    np.random.seed(42)
    n_samples = 30000

    data = {
        'ID': range(1, n_samples + 1),
        'LIMIT_BAL': np.random.randint(10000, 1000000, n_samples),
        'SEX': np.random.randint(1, 3, n_samples),
        'EDUCATION': np.random.choice([1, 2, 3, 4, 0, 5, 6], n_samples, p=[0.35, 0.45, 0.15, 0.02, 0.01, 0.01, 0.01]),
        'MARRIAGE': np.random.choice([1, 2, 3, 0], n_samples, p=[0.45, 0.52, 0.02, 0.01]),
        'AGE': np.random.randint(21, 80, n_samples),
        'default.payment.next.month': np.random.choice([0, 1], n_samples, p=[0.78, 0.22])
    }

    # Add payment history columns - CORRECTED to match actual dataset structure
    # The actual dataset has PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6 (no PAY_1)
    pay_columns = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    for pay_col in pay_columns:
        data[pay_col] = np.random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8], n_samples)

    # Bill amount columns (BILL_AMT1 through BILL_AMT6)
    for i in range(1, 7):
        data[f'BILL_AMT{i}'] = np.random.randint(0, 500000, n_samples)

    # Payment amount columns (PAY_AMT1 through PAY_AMT6)
    for i in range(1, 7):
        data[f'PAY_AMT{i}'] = np.random.randint(0, 500000, n_samples)

    df = pd.DataFrame(data)
    print(f" Created sample data with {n_samples} rows")
    print(f" Payment columns: {[col for col in df.columns if 'PAY_' in col]}")
    return df

def clean_education(df):
    """Consolidate EDUCATION categories"""
    df = df.copy()
    # Map 0,5,6 to 4 (Others)
    df.loc[df['EDUCATION'].isin([0, 5, 6]), 'EDUCATION'] = 4

    # Verify all values are 1-4
    valid_edu = df['EDUCATION'].isin([1, 2, 3, 4])
    if not valid_edu.all():
        print(f"  Found {len(df[~valid_edu])} invalid EDUCATION values")
        df.loc[~valid_edu, 'EDUCATION'] = 4

    print(f" EDUCATION categories: {sorted(df['EDUCATION'].unique())}")
    return df

def clean_marriage(df):
    """Consolidate MARRIAGE categories"""
    df = df.copy()
    # Map 0 to 3 (Others)
    df.loc[df['MARRIAGE'] == 0, 'MARRIAGE'] = 3

    # Verify all values are 1-3
    valid_mar = df['MARRIAGE'].isin([1, 2, 3])
    if not valid_mar.all():
        print(f"  Found {len(df[~valid_mar])} invalid MARRIAGE values")
        df.loc[~valid_mar, 'MARRIAGE'] = 3

    print(f" MARRIAGE categories: {sorted(df['MARRIAGE'].unique())}")
    return df

def check_data_quality(df):
    """Check data quality issues"""
    print("\n Data Quality Report:")
    print(f"   Rows: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")

    # Missing values
    missing = df.isnull().sum().sum()
    print(f"   Missing values: {missing} (0%)")

    # Duplicates
    duplicates = df.duplicated().sum()
    print(f"   Duplicates: {duplicates} (0%)")

    # Check for outliers (just informational)
    print(f"   Age range: {df['AGE'].min()} - {df['AGE'].max()}")
    print(f"   Credit limit range:  - ")

    return missing == 0 and duplicates == 0

def save_cleaned_data(df, output_path='data/cleaned/cleaned_credit_default.csv'):
    """Save cleaned dataset"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f" Saved cleaned data to {output_path}")

def main():
    """Main execution function"""
    print("=" * 50)
    print(" CREDIT DEFAULT DATA CLEANING")
    print("=" * 50)

    # Load data
    df = load_data()

    # Display original categories
    print("\n Original categories:")
    print(f"   EDUCATION: {sorted(df['EDUCATION'].unique())}")
    print(f"   MARRIAGE: {sorted(df['MARRIAGE'].unique())}")

    # Display payment columns
    pay_cols = [col for col in df.columns if 'PAY_' in col]
    print(f"   Payment columns: {pay_cols}")

    # Clean data
    df_cleaned = clean_education(df)
    df_cleaned = clean_marriage(df_cleaned)

    # Check quality
    is_clean = check_data_quality(df_cleaned)

    if is_clean:
        print("\n Data quality check PASSED")
    else:
        print("\n  Data quality check FAILED")

    # Display cleaned categories
    print("\n Cleaned categories:")
    print(f"   EDUCATION: {sorted(df_cleaned['EDUCATION'].unique())} (1=Graduate, 2=University, 3=High School, 4=Others)")
    print(f"   MARRIAGE: {sorted(df_cleaned['MARRIAGE'].unique())} (1=Married, 2=Single, 3=Others)")

    # Save
    save_cleaned_data(df_cleaned)

    print("\n" + "=" * 50)
    print(" CLEANING COMPLETE")
    print("=" * 50)

    return df_cleaned

if __name__ == "__main__":
    main()
