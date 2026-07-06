import requests
import json
from datetime import datetime, timedelta
import calendar
import os
from dotenv import load_dotenv

load_dotenv()

class WeatherDataFetcher:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv('OPENWEATHER_API_KEY')
        self.base_url = "http://api.openweathermap.org/data/2.5"
        self.cache = {}
        
    def get_current_weather(self, city):
        """Get current weather for a city"""
        if not self.api_key:
            # Return mock data if no API key
            return self._get_mock_weather(city)
        
        cache_key = f"current_{city}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        try:
            url = f"{self.base_url}/weather"
            params = {
                'q': city,
                'appid': self.api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            weather_data = {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'city': data['name'],
                'country': data['sys']['country']
            }
            
            # Cache the result
            self.cache[cache_key] = weather_data
            return weather_data
            
        except Exception as e:
            print(f"Error fetching weather data: {e}")
            return self._get_mock_weather(city)
    
    def get_historical_weather(self, city, year, month):
        """Get historical weather data (mock implementation)"""
        # OpenWeatherMap historical data requires a paid subscription
        # This is a mock implementation based on typical patterns
        
        cache_key = f"historical_{city}_{year}_{month}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Generate realistic historical data based on location and season
        weather_data = self._generate_historical_weather(city, month)
        self.cache[cache_key] = weather_data
        
        return weather_data
    
    def _get_mock_weather(self, city):
        """Generate mock weather data when API is not available"""
        import random
        
        # Base temperatures for different cities
        base_temps = {
            'Chennai': 30, 'Mumbai': 28, 'Delhi': 25, 'Bangalore': 22,
            'Kolkata': 27, 'Hyderabad': 29, 'Pune': 25, 'Ahmedabad': 32
        }
        
        base_temp = base_temps.get(city, 25)
        current_month = datetime.now().month
        
        # Seasonal adjustment
        if current_month in [4, 5, 6]:  # Summer
            temp_adjustment = random.uniform(5, 10)
        elif current_month in [12, 1, 2]:  # Winter
            temp_adjustment = random.uniform(-5, 0)
        else:  # Monsoon/Post-monsoon
            temp_adjustment = random.uniform(-2, 3)
        
        return {
            'temperature': round(base_temp + temp_adjustment, 1),
            'humidity': round(random.uniform(40, 80), 1),
            'city': city,
            'country': 'IN'
        }
    
    def _generate_historical_weather(self, city, month):
        """Generate realistic historical weather based on city and month"""
        import random
        
        # Regional and seasonal patterns
        regional_patterns = {
            'Chennai': {
                'base_temp': [28, 29, 32, 35, 38, 37, 35, 35, 34, 32, 29, 28],
                'base_humidity': [70, 65, 60, 55, 50, 60, 70, 70, 70, 75, 75, 70]
            },
            'Mumbai': {
                'base_temp': [24, 25, 28, 30, 32, 30, 28, 28, 29, 32, 29, 26],
                'base_humidity': [60, 55, 50, 45, 50, 80, 85, 85, 80, 65, 60, 60]
            },
            'Delhi': {
                'base_temp': [15, 18, 24, 30, 36, 38, 35, 34, 32, 28, 22, 17],
                'base_humidity': [70, 65, 55, 45, 40, 60, 75, 80, 70, 60, 65, 70]
            },
            'Bangalore': {
                'base_temp': [21, 23, 26, 28, 28, 25, 24, 24, 25, 25, 23, 21],
                'base_humidity': [60, 55, 50, 45, 50, 70, 75, 75, 70, 65, 65, 60]
            }
        }
        
        pattern = regional_patterns.get(city, regional_patterns['Chennai'])
        
        base_temp = pattern['base_temp'][month - 1]
        base_humidity = pattern['base_humidity'][month - 1]
        
        # Add some random variation
        temp_variation = random.uniform(-3, 3)
        humidity_variation = random.uniform(-10, 10)
        
        return {
            'temperature': round(base_temp + temp_variation, 1),
            'humidity': round(max(20, min(100, base_humidity + humidity_variation)), 1),
            'city': city,
            'month': month
        }
    
    def get_monthly_average(self, city, year, month):
        """Get monthly average weather (uses historical data)"""
        return self.get_historical_weather(city, year, month)
    
    def clear_cache(self):
        """Clear the weather data cache"""
        self.cache.clear()

class HolidayCalculator:
    def __init__(self):
        import holidays
        self.country_holidays = holidays.India()
    
    def get_holidays_count(self, year, month):
        """Get number of holidays in a specific month"""
        num_days = calendar.monthrange(year, month)[1]
        holiday_count = 0
        
        for day in range(1, num_days + 1):
            date = datetime(year, month, day).date()
            if date in self.country_holidays:
                holiday_count += 1
        
        return holiday_count
    
    def get_holidays_list(self, year, month):
        """Get list of holidays in a specific month"""
        num_days = calendar.monthrange(year, month)[1]
        holidays_list = []
        
        for day in range(1, num_days + 1):
            date = datetime(year, month, day).date()
            if date in self.country_holidays:
                holiday_name = self.country_holidays.get(date)
                holidays_list.append({
                    'date': date,
                    'name': holiday_name
                })
        
        return holidays_list

# Utility functions
def get_days_in_month(year, month):
    """Get number of days in a month"""
    return calendar.monthrange(year, month)[1]

def validate_date_inputs(year, month):
    """Validate year and month inputs"""
    if not (2000 <= year <= 2100):
        raise ValueError("Year must be between 2000 and 2100")
    
    if not (1 <= month <= 12):
        raise ValueError("Month must be between 1 and 12")
    
    return True