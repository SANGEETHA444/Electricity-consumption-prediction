import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import calendar
import holidays

class ElectricityDataGenerator:
    def __init__(self, start_year=2020, end_year=2024):
        self.start_year = start_year
        self.end_year = end_year
        self.regions = ['Chennai', 'Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Hyderabad']
        self.consumer_types = ['Residential', 'Commercial', 'Industrial']
        
    def generate_weather_data(self, month, region):
        """Generate realistic weather data based on region and season"""
        base_temps = {
            'Chennai': {'summer': 35, 'winter': 28, 'monsoon': 30},
            'Mumbai': {'summer': 32, 'winter': 25, 'monsoon': 28},
            'Delhi': {'summer': 40, 'winter': 15, 'monsoon': 32},
            'Bangalore': {'summer': 28, 'winter': 20, 'monsoon': 24},
            'Kolkata': {'summer': 36, 'winter': 22, 'monsoon': 30},
            'Hyderabad': {'summer': 38, 'winter': 24, 'monsoon': 28}
        }
        
        season = 'summer' if month in [3,4,5,6] else 'monsoon' if month in [7,8,9] else 'winter'
        base_temp = base_temps[region][season]
        
        temp = np.random.normal(base_temp, 3)
        humidity = np.random.normal(65 if season == 'monsoon' else 45, 10)
        
        return max(temp, 10), max(min(humidity, 100), 20)
    
    def calculate_base_consumption(self, consumer_type, region, month):
        """Calculate base consumption based on consumer type and seasonal patterns"""
        base_consumption = {
            'Residential': 8000,
            'Commercial': 15000,
            'Industrial': 50000
        }
        
        # Regional multipliers
        regional_multiplier = {
            'Chennai': 1.2, 'Mumbai': 1.1, 'Delhi': 1.3,
            'Bangalore': 0.9, 'Kolkata': 1.0, 'Hyderabad': 1.1
        }
        
        # Seasonal multipliers (summer months have higher consumption)
        seasonal_multiplier = 1.4 if month in [4,5,6] else 1.2 if month in [3,7] else 1.0
        
        return base_consumption[consumer_type] * regional_multiplier[region] * seasonal_multiplier
    
    def generate_dataset(self, n_samples=5000):
        """Generate synthetic electricity consumption dataset"""
        data = []
        
        for _ in range(n_samples):
            year = random.randint(self.start_year, self.end_year)
            month = random.randint(1, 12)
            region = random.choice(self.regions)
            consumer_type = random.choice(self.consumer_types)
            
            # Weather data
            avg_temp, avg_humidity = self.generate_weather_data(month, region)
            
            # Calendar data
            num_days = calendar.monthrange(year, month)[1]
            
            # Holidays
            country_holidays = holidays.India(years=year)
            num_holidays = sum(1 for day in range(1, num_days + 1)
                             if datetime(year, month, day).date() in country_holidays)
            
            # Base consumption
            base_consumption = self.calculate_base_consumption(consumer_type, region, month)
            
            # Previous month consumption (with some correlation)
            prev_month_consumption = base_consumption * np.random.normal(0.95, 0.1)
            
            # Same month last year (with growth trend)
            same_month_last_year = base_consumption * np.random.normal(0.9, 0.15)
            
            # Calculate target consumption with realistic factors
            consumption = base_consumption
            
            # Temperature effect (higher temp = more AC usage)
            temp_effect = 1 + (max(avg_temp - 25, 0) * 0.02)
            consumption *= temp_effect
            
            # Holiday effect (fewer holidays = more industrial activity)
            holiday_effect = 0.95 if consumer_type == 'Industrial' and num_holidays > 2 else 1.0
            consumption *= holiday_effect
            
            # Previous month correlation
            consumption = 0.7 * consumption + 0.3 * prev_month_consumption
            
            # Add noise
            consumption *= np.random.normal(1.0, 0.05)
            
            data.append({
                'month': month,
                'year': year,
                'region': region,
                'avg_temp': round(avg_temp, 1),
                'avg_humidity': round(avg_humidity, 1),
                'prev_month_consumption': round(prev_month_consumption, 2),
                'same_month_last_year': round(same_month_last_year, 2),
                'num_days': num_days,
                'holidays': num_holidays,
                'consumer_type': consumer_type,
                'consumption': round(consumption, 2)
            })
        
        return pd.DataFrame(data)

if __name__ == "__main__":
    generator = ElectricityDataGenerator()
    df = generator.generate_dataset(5000)
    df.to_csv('../data/electricity_data.csv', index=False)
    print("Dataset generated successfully!")
    print(df.head())
    print(f"\nDataset shape: {df.shape}")