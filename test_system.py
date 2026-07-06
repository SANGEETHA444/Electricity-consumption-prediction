"""
Quick test script to verify the electricity prediction system
"""

import os
import sys
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_data_generation():
    """Test synthetic data generation"""
    print("🧪 Testing data generation...")
    
    from src.data_generator import ElectricityDataGenerator
    
    generator = ElectricityDataGenerator()
    df = generator.generate_dataset(100)  # Small sample for testing
    
    assert len(df) == 100, "Dataset size mismatch"
    assert 'consumption' in df.columns, "Target column missing"
    assert df['consumption'].min() > 0, "Invalid consumption values"
    
    print("✅ Data generation test passed")
    return df

def test_preprocessing():
    """Test data preprocessing"""
    print("🧪 Testing preprocessing...")
    
    from src.preprocessor import ElectricityDataPreprocessor
    from src.data_generator import ElectricityDataGenerator
    
    # Generate test data
    generator = ElectricityDataGenerator()
    df = generator.generate_dataset(100)
    
    # Test preprocessing
    preprocessor = ElectricityDataPreprocessor()
    X_scaled, y, feature_names = preprocessor.fit_transform(df)
    
    assert X_scaled.shape[0] == 100, "Sample count mismatch"
    assert len(y) == 100, "Target length mismatch"
    assert len(feature_names) > 5, "Too few features"
    
    print("✅ Preprocessing test passed")
    return preprocessor, X_scaled, y, feature_names

def test_model_training():
    """Test model training"""
    print("🧪 Testing model training...")
    
    from src.model_trainer import ElectricityModelTrainer
    from sklearn.model_selection import train_test_split
    
    # Get preprocessed data
    _, X_scaled, y, feature_names = test_preprocessing()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Train model
    trainer = ElectricityModelTrainer()
    results = trainer.train_multiple_models(X_train, y_train, X_test, y_test)
    
    assert trainer.best_model is not None, "No model was trained"
    assert len(results) > 0, "No training results"
    
    print("✅ Model training test passed")
    return trainer

def test_prediction():
    """Test prediction functionality"""
    print("🧪 Testing prediction...")
    
    from src.predictor import ElectricityPredictor
    
    # This test requires trained model files
    model_path = "models/electricity_model.pkl"
    preprocessor_path = "models/preprocessor.pkl"
    
    if not (os.path.exists(model_path) and os.path.exists(preprocessor_path)):
        print("⚠️ Model files not found, skipping prediction test")
        return
    
    predictor = ElectricityPredictor(model_path, preprocessor_path)
    
    # Test prediction
    result = predictor.predict_consumption(
        month=6,
        year=2024,
        region='Chennai',
        consumer_type='Residential',
        prev_month_consumption=10000,
        same_month_last_year=9500
    )
    
    assert 'predicted_consumption' in result, "Prediction result missing"
    assert result['predicted_consumption'] > 0, "Invalid prediction value"
    
    print("✅ Prediction test passed")
    return result

def test_weather_api():
    """Test weather API functionality"""
    print("🧪 Testing weather API...")
    
    from src.weather_api import WeatherDataFetcher, HolidayCalculator
    
    # Test weather fetcher (will use mock data)
    weather_fetcher = WeatherDataFetcher()
    weather_data = weather_fetcher.get_current_weather('Chennai')
    
    assert 'temperature' in weather_data, "Temperature missing"
    assert 'humidity' in weather_data, "Humidity missing"
    
    # Test holiday calculator
    holiday_calc = HolidayCalculator()
    holidays = holiday_calc.get_holidays_count(2024, 1)
    
    assert isinstance(holidays, int), "Holiday count should be integer"
    assert holidays >= 0, "Holiday count should be non-negative"
    
    print("✅ Weather API test passed")

def main():
    """Run all tests"""
    print("🚀 Starting Electricity Prediction System Tests")
    print("=" * 60)
    
    try:
        # Test individual components
        test_data_generation()
        test_preprocessing()
        test_model_training()
        test_weather_api()
        test_prediction()
        
        print("\n🎉 All tests passed successfully!")
        print("\n📋 Next steps:")
        print("1. Run 'python train_model.py' to train the full model")
        print("2. Run 'streamlit run app.py' to start the web interface")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()