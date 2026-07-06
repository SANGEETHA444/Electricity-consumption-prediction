import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_generator import ElectricityDataGenerator
from src.preprocessor import ElectricityDataPreprocessor
from src.model_trainer import ElectricityModelTrainer

def main():
    print("🔌 Electricity Consumption Prediction - Model Training")
    print("=" * 60)
    
    # Step 1: Generate or load data
    data_path = "data/electricity_data.csv"
    
    if not os.path.exists(data_path):
        print("📊 Generating synthetic dataset...")
        os.makedirs("data", exist_ok=True)
        
        generator = ElectricityDataGenerator()
        df = generator.generate_dataset(5000)
        df.to_csv(data_path, index=False)
        print(f"✅ Dataset saved to {data_path}")
    else:
        print("📊 Loading existing dataset...")
        df = pd.read_csv(data_path)
    
    print(f"Dataset shape: {df.shape}")
    print("\nDataset preview:")
    print(df.head())
    
    # Step 2: Preprocess data
    print("\n🔧 Preprocessing data...")
    preprocessor = ElectricityDataPreprocessor()
    X_scaled, y, feature_names = preprocessor.fit_transform(df)
    
    print(f"Features: {len(feature_names)}")
    print(f"Feature names: {feature_names}")
    
    # Step 3: Split data
    print("\n📊 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Step 4: Train models
    print("\n🤖 Training models...")
    trainer = ElectricityModelTrainer()
    
    # Train multiple models
    results = trainer.train_multiple_models(X_train, y_train, X_test, y_test)
    
    # Hyperparameter tuning for best model
    print("\n🎯 Hyperparameter tuning...")
    if trainer.best_model_name == 'Random Forest':
        tuned_model, best_params = trainer.hyperparameter_tuning(X_train, y_train, 'RandomForest')
    elif trainer.best_model_name == 'XGBoost':
        tuned_model, best_params = trainer.hyperparameter_tuning(X_train, y_train, 'XGBoost')
    
    # Step 5: Evaluate model
    print("\n📈 Evaluating model...")
    evaluation_results = trainer.evaluate_model(X_test, y_test)
    
    # Step 6: Feature importance
    print("\n🔍 Analyzing feature importance...")
    importance_df = trainer.analyze_feature_importance(feature_names)
    if importance_df is not None:
        print("\nTop 10 Important Features:")
        print(importance_df.head(10))
    
    # Step 7: Save model and preprocessor
    print("\n💾 Saving model and preprocessor...")
    os.makedirs("models", exist_ok=True)
    
    trainer.save_model("models/electricity_model.pkl")
    preprocessor.save_preprocessor("models/preprocessor.pkl")
    
    print("✅ Model training completed successfully!")
    print("\n📊 Final Results Summary:")
    print(f"Best Model: {trainer.best_model_name}")
    print(f"R² Score: {evaluation_results['r2']:.4f}")
    print(f"MAE: {evaluation_results['mae']:.2f} kWh")
    print(f"RMSE: {evaluation_results['rmse']:.2f} kWh")
    print(f"MAPE: {evaluation_results['mape']:.2f}%")

if __name__ == "__main__":
    main()