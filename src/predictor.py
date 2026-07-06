import pandas as pd
import numpy as np
import joblib
from .preprocessor import ElectricityDataPreprocessor
from .weather_api import WeatherDataFetcher, HolidayCalculator, get_days_in_month

class ElectricityPredictor:
    def __init__(self, model_path=None, preprocessor_path=None):
        self.model = None
        self.preprocessor = ElectricityDataPreprocessor()
        self.weather_fetcher = WeatherDataFetcher()
        self.holiday_calculator = HolidayCalculator()
        
        if model_path:
            self.load_model(model_path)
        if preprocessor_path:
            self.preprocessor.load_preprocessor(preprocessor_path)
    
    def load_model(self, model_path):
        """Load trained model"""
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        return True
    
    def predict_consumption(self, month, year, region, consumer_type, 
                          prev_month_consumption, same_month_last_year=None,
                          temperature=None, humidity=None):
        """Predict electricity consumption with automatic data fetching"""
        
        # Get weather data if not provided
        if temperature is None or humidity is None:
            weather_data = self.weather_fetcher.get_monthly_average(region, year, month)
            temperature = temperature or weather_data['temperature']
            humidity = humidity or weather_data['humidity']
        
        # Get calendar data
        num_days = get_days_in_month(year, month)
        holidays = self.holiday_calculator.get_holidays_count(year, month)
        
        # Handle missing same_month_last_year
        if same_month_last_year is None:
            same_month_last_year = prev_month_consumption * 0.95  # Estimate
        
        # Create input dataframe
        input_data = pd.DataFrame([{
            'month': month,
            'year': year,
            'region': region,
            'avg_temp': temperature,
            'avg_humidity': humidity,
            'prev_month_consumption': prev_month_consumption,
            'same_month_last_year': same_month_last_year,
            'num_days': num_days,
            'holidays': holidays,
            'consumer_type': consumer_type
        }])
        
        # Preprocess data
        X_scaled = self.preprocessor.transform(input_data)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        
        return {
            'predicted_consumption': round(prediction, 2),
            'input_data': input_data.iloc[0].to_dict(),
            'weather_data': {
                'temperature': temperature,
                'humidity': humidity
            },
            'calendar_data': {
                'num_days': num_days,
                'holidays': holidays
            }
        }
    
    def batch_predict(self, input_df):
        """Make predictions for multiple inputs"""
        X_scaled = self.preprocessor.transform(input_df)
        predictions = self.model.predict(X_scaled)
        
        result_df = input_df.copy()
        result_df['predicted_consumption'] = predictions
        
        return result_df