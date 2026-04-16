import unittest
import pandas as pd
import numpy as np
import sys
sys.path.append('..')
from scripts.feature_engineering import (
    create_payment_features,
    create_credit_features,
    create_payment_capacity_features
)

class TestFeatureEngineering(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        np.random.seed(42)
        n = 100
        
        data = {}
        
        # Payment columns
        for i in range(6):
            col = f'PAY_{i}' if i == 0 else f'PAY_{i}' if i == 1 else f'PAY_{i}'
            data[col] = np.random.choice([-2, -1, 0, 1, 2, 3], n)
        
        # Bill columns
        for i in range(1, 7):
            data[f'BILL_AMT{i}'] = np.random.randint(0, 500000, n)
        
        # Payment amount columns
        for i in range(1, 7):
            data[f'PAY_AMT{i}'] = np.random.randint(0, 500000, n)
        
        data['LIMIT_BAL'] = np.random.randint(10000, 1000000, n)
        
        self.df = pd.DataFrame(data)
    
    def test_create_payment_features(self):
        """Test payment feature creation"""
        result = create_payment_features(self.df.copy())
        
        # Check that new columns are created
        expected_cols = ['num_delayed_payments', 'max_payment_delay', 'avg_payment_status',
                        'num_ontime_payments', 'payment_status_trend', 'recent_payment_status',
                        'payment_consistency']
        
        for col in expected_cols:
            self.assertIn(col, result.columns)
        
        # Test logic for a specific row
        # If all payments are -1 (early), num_delayed_payments should be 0
        test_df = pd.DataFrame({
            'PAY_0': [-1, -1, -1, -1, -1, -1],
            'PAY_2': [-1, -1, -1, -1, -1, -1],
            'PAY_3': [-1, -1, -1, -1, -1, -1],
            'PAY_4': [-1, -1, -1, -1, -1, -1],
            'PAY_5': [-1, -1, -1, -1, -1, -1],
            'PAY_6': [-1, -1, -1, -1, -1, -1]
        }).T
        
        # Recreate with proper structure
        test_df = pd.DataFrame([{
            'PAY_0': -1, 'PAY_2': -1, 'PAY_3': -1, 'PAY_4': -1, 'PAY_5': -1, 'PAY_6': -1
        }])
        
        result = create_payment_features(test_df)
        self.assertEqual(result['num_delayed_payments'].iloc[0], 0)
        
        # If all payments are 2 (delayed), num_delayed_payments should be 6
        test_df = pd.DataFrame([{
            'PAY_0': 2, 'PAY_2': 2, 'PAY_3': 2, 'PAY_4': 2, 'PAY_5': 2, 'PAY_6': 2
        }])
        
        result = create_payment_features(test_df)
        self.assertEqual(result['num_delayed_payments'].iloc[0], 6)
    
    def test_create_credit_features(self):
        """Test credit feature creation"""
        result = create_credit_features(self.df.copy())
        
        expected_cols = ['avg_bill_amt', 'max_bill_amt', 'bill_amt_volatility',
                        'credit_utilization', 'recent_credit_utilization', 'bill_amt_trend']
        
        for col in expected_cols:
            self.assertIn(col, result.columns)
        
        # Test credit utilization calculation
        test_df = pd.DataFrame([{
            'BILL_AMT1': 50000, 'BILL_AMT2': 60000, 'BILL_AMT3': 70000,
            'BILL_AMT4': 40000, 'BILL_AMT5': 50000, 'BILL_AMT6': 60000,
            'LIMIT_BAL': 100000
        }])
        
        result = create_credit_features(test_df)
        avg_bill = (50000 + 60000 + 70000 + 40000 + 50000 + 60000) / 6
        expected_util = avg_bill / 100000
        
        self.assertAlmostEqual(result['credit_utilization'].iloc[0], expected_util, places=4)
    
    def test_create_payment_capacity_features(self):
        """Test payment capacity feature creation"""
        result = create_payment_capacity_features(self.df.copy())
        
        expected_cols = ['avg_payment_amt', 'payment_to_bill_ratio', 'recent_payment_to_bill',
                        'payment_amt_volatility', 'num_zero_payments']
        
        for col in expected_cols:
            self.assertIn(col, result.columns)
        
        # Test zero payment count
        test_df = pd.DataFrame([{
            'PAY_AMT1': 0, 'PAY_AMT2': 100, 'PAY_AMT3': 0,
            'PAY_AMT4': 200, 'PAY_AMT5': 0, 'PAY_AMT6': 300,
            'BILL_AMT1': 1000, 'BILL_AMT2': 1000, 'BILL_AMT3': 1000,
            'BILL_AMT4': 1000, 'BILL_AMT5': 1000, 'BILL_AMT6': 1000
        }])
        
        result = create_payment_capacity_features(test_df)
        self.assertEqual(result['num_zero_payments'].iloc[0], 3)  # Months 1,3,5 are zero

if __name__ == '__main__':
    unittest.main()
