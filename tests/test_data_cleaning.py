import unittest
import pandas as pd
import numpy as np
import sys
import os
sys.path.append('..')
from scripts.data_cleaning import clean_education, clean_marriage

class TestDataCleaning(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        self.df = pd.DataFrame({
            'EDUCATION': [1, 2, 3, 4, 0, 5, 6],
            'MARRIAGE': [1, 2, 3, 0, 1, 2, 3],
            'AGE': [25, 35, 45, 55, 30, 40, 50],
            'LIMIT_BAL': [50000, 100000, 150000, 200000, 75000, 125000, 175000]
        })
    
    def test_clean_education(self):
        """Test education cleaning"""
        cleaned = clean_education(self.df.copy())
        
        # Check that 0,5,6 are mapped to 4
        self.assertEqual(cleaned.loc[cleaned['EDUCATION'] == 1].iloc[0]['EDUCATION'], 1)
        self.assertEqual(cleaned.loc[cleaned['EDUCATION'] == 2].iloc[0]['EDUCATION'], 2)
        self.assertEqual(cleaned.loc[cleaned['EDUCATION'] == 3].iloc[0]['EDUCATION'], 3)
        self.assertEqual(cleaned.loc[cleaned['EDUCATION'] == 4].iloc[0]['EDUCATION'], 4)
        
        # Original 0,5,6 should now be 4
        edu_values = set(cleaned['EDUCATION'].unique())
        self.assertEqual(edu_values, {1, 2, 3, 4})
        
        # Check counts
        self.assertEqual(len(cleaned[cleaned['EDUCATION'] == 4]), 4)  # Original 4,0,5,6 → all 4
    
    def test_clean_marriage(self):
        """Test marriage cleaning"""
        cleaned = clean_marriage(self.df.copy())
        
        # Check that 0 is mapped to 3
        self.assertEqual(cleaned.loc[cleaned['MARRIAGE'] == 1].iloc[0]['MARRIAGE'], 1)
        self.assertEqual(cleaned.loc[cleaned['MARRIAGE'] == 2].iloc[0]['MARRIAGE'], 2)
        
        # All values should be 1,2,3
        mar_values = set(cleaned['MARRIAGE'].unique())
        self.assertEqual(mar_values, {1, 2, 3})
        
        # Original 0 should now be 3
        self.assertEqual(len(cleaned[cleaned['MARRIAGE'] == 3]), 3)  # Original 3,0,3 → two 3's plus mapped 0
    
    def test_no_missing_values(self):
        """Test that cleaning doesn't create missing values"""
        cleaned = clean_education(self.df.copy())
        cleaned = clean_marriage(cleaned)
        
        self.assertEqual(cleaned.isnull().sum().sum(), 0)

if __name__ == '__main__':
    unittest.main()
