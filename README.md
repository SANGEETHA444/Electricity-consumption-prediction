# ⚡ Electricity Consumption Prediction System

A comprehensive machine learning system to predict monthly electricity consumption based on weather conditions, historical data, and regional factors.

## 🚀 Features

- **Synthetic Data Generation**: Creates realistic electricity consumption datasets
- **Advanced Preprocessing**: Handles missing values, feature engineering, and scaling
- **Multiple ML Models**: Linear Regression, Random Forest, XGBoost with hyperparameter tuning
- **Weather Integration**: Automatic weather data fetching with API support
- **Web Interface**: Interactive Streamlit dashboard for predictions
- **Batch Processing**: Handle multiple predictions at once
- **Comprehensive Evaluation**: Model performance metrics and visualizations

## 📋 Requirements

- Python 3.8+
- See `requirements.txt` for dependencies

## 🛠️ Installation

1. **Clone/Download the project**
```bash
cd electricity_prediction
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment (optional)**
```bash
cp .env.example .env
# Edit .env and add your OpenWeatherMap API key
```

## 🎯 Quick Start

### 1. Train the Model
```bash
python train_model.py
```

This will:
- Generate synthetic dataset (5000 samples)
- Preprocess the data
- Train multiple ML models
- Perform hyperparameter tuning
- Save the best model

### 2. Run the Web Application
```bash
streamlit run app.py
```

### 3. Make Predictions
- Open the web interface
- Enter prediction parameters
- Get instant consumption forecasts

## 📊 Dataset Features

| Feature | Description |
|---------|-------------|
| month | Month (1-12) |
| year | Year |
| region | Geographic region |
| avg_temp | Average temperature (°C) |
| avg_humidity | Average humidity (%) |
| prev_month_consumption | Previous month consumption (kWh) |
| same_month_last_year | Same month last year consumption (kWh) |
| num_days | Days in month |
| holidays | Number of holidays |
| consumer_type | Residential/Commercial/Industrial |
| consumption | Target variable (kWh) |

## 🤖 Model Performance

The system typically achieves:
- **R² Score**: 0.85-0.95
- **MAE**: 500-1000 kWh
- **MAPE**: 5-10%

## 🌐 Web Interface Features

### Single Prediction
- Interactive form for input parameters
- Automatic weather data fetching
- Real-time predictions with detailed results

### Batch Prediction
- CSV file upload for multiple predictions
- Downloadable results
- Progress tracking

### Data Analysis
- Prediction history visualization
- Regional consumption comparisons
- Consumer type analysis

## 🔧 API Integration

### Weather Data
- OpenWeatherMap API integration
- Automatic fallback to mock data
- Caching for performance

### Holiday Calculation
- Automatic holiday detection for India
- Configurable for other countries
- Impact analysis on consumption

## 📈 Model Training Details

### Algorithms Supported
1. **Linear Regression** (Baseline)
2. **Random Forest** (Primary)
3. **XGBoost** (Advanced)

### Feature Engineering
- Seasonal encoding
- Temperature categorization
- Consumption growth ratios
- Holiday intensity metrics

### Hyperparameter Tuning
- GridSearchCV for optimal parameters
- Cross-validation for robust evaluation
- Feature importance analysis

## 🎨 Customization

### Adding New Regions
Edit `src/data_generator.py`:
```python
self.regions = ['Chennai', 'Mumbai', 'Delhi', 'YourCity']
```

### Custom Weather Patterns
Modify weather generation in `generate_weather_data()` method.

### New Consumer Types
Add to `consumer_types` list and update base consumption values.

## 📁 Project Structure

```
electricity_prediction/
├── src/
│   ├── data_generator.py      # Synthetic data generation
│   ├── preprocessor.py        # Data preprocessing
│   ├── model_trainer.py       # Model training & evaluation
│   ├── predictor.py          # Prediction interface
│   └── weather_api.py        # Weather & holiday utilities
├── data/                     # Generated datasets
├── models/                   # Trained models
├── notebooks/               # Jupyter notebooks (optional)
├── app.py                   # Streamlit web application
├── train_model.py           # Training script
├── requirements.txt         # Dependencies
└── README.md               # This file
```

## 🚀 Advanced Usage

### Custom Model Training
```python
from src.model_trainer import ElectricityModelTrainer
from src.preprocessor import ElectricityDataPreprocessor

# Load your data
df = pd.read_csv('your_data.csv')

# Preprocess
preprocessor = ElectricityDataPreprocessor()
X, y, features = preprocessor.fit_transform(df)

# Train
trainer = ElectricityModelTrainer()
results = trainer.train_multiple_models(X_train, y_train, X_test, y_test)
```

### Programmatic Predictions
```python
from src.predictor import ElectricityPredictor

predictor = ElectricityPredictor('models/electricity_model.pkl', 'models/preprocessor.pkl')

result = predictor.predict_consumption(
    month=6, year=2024, region='Chennai',
    consumer_type='Residential', prev_month_consumption=10000
)

print(f"Predicted: {result['predicted_consumption']} kWh")
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Add tests
5. Submit pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Troubleshooting

### Common Issues

1. **Model files not found**
   - Run `python train_model.py` first

2. **Weather API errors**
   - Check your API key in `.env`
   - System works with mock data if API unavailable

3. **Import errors**
   - Ensure all dependencies are installed
   - Check Python version (3.8+ required)

### Performance Tips

- Use batch prediction for multiple forecasts
- Cache weather data for repeated predictions
- Consider retraining model with local data for better accuracy

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the code documentation
3. Create an issue with detailed description