import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

class ElectricityDataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        # Fill missing temperature with monthly average
        df['avg_temp'] = df['avg_temp'].fillna(
            df.groupby('month')['avg_temp'].transform('mean')
        )
        
        # Fill missing humidity with seasonal average
        df['avg_humidity'] = df['avg_humidity'].fillna(
            df.groupby('month')['avg_humidity'].transform('mean')
        )
        
        # Fill missing consumption data with median
        numeric_cols = ['prev_month_consumption', 'same_month_last_year']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        
        return df
    
    def encode_categorical_features(self, df, fit=True):
        """Encode categorical features using LabelEncoder"""
        categorical_cols = ['region', 'consumer_type']
        
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_enc'] = self.label_encoders[col].fit_transform(df[col])
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        df[f'{col}_enc'] = df[col].apply(
                            lambda x: self._safe_transform(col, x)
                        )
        
        return df
    
    def _safe_transform(self, col, value):
        """Safely transform categorical values, handling unseen categories"""
        try:
            return self.label_encoders[col].transform([value])[0]
        except ValueError:
            # Return most frequent class for unseen categories
            return 0
    
    def create_features(self, df):
        """Create additional features for better prediction"""
        # Seasonal features
        df['season'] = df['month'].apply(self._get_season)
        
        # Temperature categories
        df['temp_category'] = pd.cut(df['avg_temp'], 
                                   bins=[0, 20, 30, 40, 50], 
                                   labels=['Cold', 'Moderate', 'Hot', 'Very_Hot'])
        
        # Consumption ratio features
        if 'prev_month_consumption' in df.columns and 'same_month_last_year' in df.columns:
            df['consumption_growth'] = (df['prev_month_consumption'] / 
                                      df['same_month_last_year'].replace(0, 1))
        
        # Holiday intensity
        df['holiday_intensity'] = df['holidays'] / df['num_days']
        
        return df
    
    def _get_season(self, month):
        """Convert month to season"""
        if month in [12, 1, 2]:
            return 0  # Winter
        elif month in [3, 4, 5]:
            return 1  # Spring/Summer
        elif month in [6, 7, 8, 9]:
            return 2  # Monsoon
        else:
            return 3  # Post-monsoon
    
    def prepare_features(self, df, target_col='consumption'):
        """Prepare final feature set for modeling"""
        # Define feature columns
        self.feature_columns = [
            'month', 'year', 'region_enc', 'avg_temp', 'avg_humidity',
            'prev_month_consumption', 'same_month_last_year', 'num_days',
            'holidays', 'consumer_type_enc', 'season', 'consumption_growth',
            'holiday_intensity'
        ]
        
        # Handle temp_category encoding if it exists
        if 'temp_category' in df.columns:
            df['temp_category_enc'] = LabelEncoder().fit_transform(df['temp_category'].astype(str))
            self.feature_columns.append('temp_category_enc')
        
        # Select available features
        available_features = [col for col in self.feature_columns if col in df.columns]
        
        X = df[available_features]
        y = df[target_col] if target_col in df.columns else None
        
        return X, y
    
    def fit_transform(self, df, target_col='consumption'):
        """Fit preprocessor and transform data"""
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df, fit=True)
        
        # Create additional features
        df = self.create_features(df)
        
        # Prepare features
        X, y = self.prepare_features(df, target_col)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y, X.columns.tolist()
    
    def transform(self, df):
        """Transform new data using fitted preprocessor"""
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df, fit=False)
        
        # Create additional features
        df = self.create_features(df)
        
        # Prepare features
        X, _ = self.prepare_features(df, target_col=None)
        
        # Ensure all required columns are present
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        
        # Reorder columns to match training
        X = X[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def save_preprocessor(self, filepath):
        """Save the fitted preprocessor"""
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(preprocessor_data, filepath)
    
    def load_preprocessor(self, filepath):
        """Load a fitted preprocessor"""
        if os.path.exists(filepath):
            preprocessor_data = joblib.load(filepath)
            self.label_encoders = preprocessor_data['label_encoders']
            self.scaler = preprocessor_data['scaler']
            self.feature_columns = preprocessor_data['feature_columns']
            return True
        return False