"""
Example analysis script for electricity consumption prediction
Run this after training the model to see detailed analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.predictor import ElectricityPredictor
from src.data_generator import ElectricityDataGenerator

def analyze_predictions():
    """Analyze model predictions across different scenarios"""
    
    # Load trained model
    predictor = ElectricityPredictor('../models/electricity_model.pkl', '../models/preprocessor.pkl')
    
    # Generate test scenarios
    scenarios = []
    regions = ['Chennai', 'Mumbai', 'Delhi', 'Bangalore']
    consumer_types = ['Residential', 'Commercial', 'Industrial']
    months = [1, 4, 7, 10]  # Different seasons
    
    for region in regions:
        for consumer_type in consumer_types:
            for month in months:
                base_consumption = {
                    'Residential': 8000,
                    'Commercial': 15000,
                    'Industrial': 50000
                }[consumer_type]
                
                scenarios.append({
                    'month': month,
                    'year': 2024,
                    'region': region,
                    'consumer_type': consumer_type,
                    'prev_month_consumption': base_consumption,
                    'same_month_last_year': base_consumption * 0.95
                })
    
    # Make predictions
    results = []
    for scenario in scenarios:
        result = predictor.predict_consumption(**scenario)
        result_data = scenario.copy()
        result_data['predicted_consumption'] = result['predicted_consumption']
        result_data['temperature'] = result['weather_data']['temperature']
        result_data['humidity'] = result['weather_data']['humidity']
        results.append(result_data)
    
    df = pd.DataFrame(results)
    
    # Analysis and visualizations
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Consumption by region and consumer type
    pivot_data = df.pivot_table(values='predicted_consumption', 
                               index='region', columns='consumer_type', aggfunc='mean')
    sns.heatmap(pivot_data, annot=True, fmt='.0f', ax=axes[0,0], cmap='YlOrRd')
    axes[0,0].set_title('Average Consumption by Region and Consumer Type')
    
    # 2. Seasonal patterns
    df['season'] = df['month'].map({1: 'Winter', 4: 'Summer', 7: 'Monsoon', 10: 'Post-Monsoon'})
    sns.boxplot(data=df, x='season', y='predicted_consumption', hue='consumer_type', ax=axes[0,1])
    axes[0,1].set_title('Seasonal Consumption Patterns')
    axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 3. Temperature vs Consumption
    sns.scatterplot(data=df, x='temperature', y='predicted_consumption', 
                   hue='consumer_type', style='region', ax=axes[1,0])
    axes[1,0].set_title('Temperature vs Consumption')
    
    # 4. Regional comparison
    regional_avg = df.groupby('region')['predicted_consumption'].mean().sort_values(ascending=False)
    regional_avg.plot(kind='bar', ax=axes[1,1], color='skyblue')
    axes[1,1].set_title('Average Consumption by Region')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Summary statistics
    print("📊 Prediction Analysis Summary")
    print("=" * 50)
    print(f"Total scenarios analyzed: {len(df)}")
    print(f"Average consumption: {df['predicted_consumption'].mean():.2f} kWh")
    print(f"Consumption range: {df['predicted_consumption'].min():.2f} - {df['predicted_consumption'].max():.2f} kWh")
    
    print("\n🏭 By Consumer Type:")
    consumer_stats = df.groupby('consumer_type')['predicted_consumption'].agg(['mean', 'std'])
    print(consumer_stats)
    
    print("\n🌍 By Region:")
    region_stats = df.groupby('region')['predicted_consumption'].agg(['mean', 'std'])
    print(region_stats)
    
    print("\n🌡️ Temperature Impact:")
    temp_corr = df['temperature'].corr(df['predicted_consumption'])
    print(f"Temperature-Consumption correlation: {temp_corr:.3f}")
    
    return df

if __name__ == "__main__":
    try:
        results_df = analyze_predictions()
        print("\n✅ Analysis completed successfully!")
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        print("Make sure to train the model first by running: python train_model.py")