import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import calendar
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.predictor import ElectricityPredictor
from src.weather_api import WeatherDataFetcher, HolidayCalculator

# Page config
st.set_page_config(
    page_title="⚡ Electricity Consumption Predictor",
    page_icon="⚡",
    layout="wide"
)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

def load_model():
    """Load the trained model"""
    model_path = "models/electricity_model.pkl"
    preprocessor_path = "models/preprocessor.pkl"
    
    if os.path.exists(model_path) and os.path.exists(preprocessor_path):
        try:
            st.session_state.predictor = ElectricityPredictor(model_path, preprocessor_path)
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    else:
        st.warning("Model files not found. Please train the model first.")
        return False

def main():
    st.title("⚡ Electricity Consumption Predictor")
    st.markdown("Predict monthly electricity consumption using machine learning")
    
    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.selectbox("Choose a page", 
                               ["Prediction", "Batch Prediction", "Model Info", "Data Analysis"])
    
    # Load model
    if st.session_state.predictor is None:
        if not load_model():
            st.stop()
    
    if page == "Prediction":
        prediction_page()
    elif page == "Batch Prediction":
        batch_prediction_page()
    elif page == "Model Info":
        model_info_page()
    elif page == "Data Analysis":
        data_analysis_page()

def prediction_page():
    st.header("Single Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Parameters")
        
        # Date inputs
        month = st.selectbox("Month", list(range(1, 13)), 
                           format_func=lambda x: calendar.month_name[x])
        year = st.number_input("Year", min_value=2020, max_value=2030, value=2024)
        
        # Location and consumer type
        region = st.selectbox("Region", 
                            ['Chennai', 'Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Hyderabad'])
        consumer_type = st.selectbox("Consumer Type", 
                                   ['Residential', 'Commercial', 'Industrial'])
        
        # Consumption history
        prev_month_consumption = st.number_input("Previous Month Consumption (kWh)", 
                                               min_value=0.0, value=10000.0)
        same_month_last_year = st.number_input("Same Month Last Year (kWh)", 
                                             min_value=0.0, value=9500.0)
        
        # Weather inputs (optional)
        st.subheader("Weather Data (Optional)")
        use_manual_weather = st.checkbox("Enter weather data manually")
        
        temperature = None
        humidity = None
        
        if use_manual_weather:
            temperature = st.number_input("Average Temperature (°C)", 
                                        min_value=-10.0, max_value=50.0, value=30.0)
            humidity = st.number_input("Average Humidity (%)", 
                                     min_value=0.0, max_value=100.0, value=60.0)
    
    with col2:
        st.subheader("Prediction Results")
        
        if st.button("Predict Consumption", type="primary"):
            try:
                with st.spinner("Making prediction..."):
                    result = st.session_state.predictor.predict_consumption(
                        month=month,
                        year=year,
                        region=region,
                        consumer_type=consumer_type,
                        prev_month_consumption=prev_month_consumption,
                        same_month_last_year=same_month_last_year,
                        temperature=temperature,
                        humidity=humidity
                    )
                
                # Display results
                st.success(f"**Predicted Consumption: {result['predicted_consumption']:,.2f} kWh**")
                
                # Store in history
                result['timestamp'] = datetime.now()
                st.session_state.prediction_history.append(result)
                
                # Display input summary
                st.subheader("Input Summary")
                input_df = pd.DataFrame([result['input_data']])
                st.dataframe(input_df.T, use_container_width=True)
                
                # Weather and calendar info
                col3, col4 = st.columns(2)
                with col3:
                    st.metric("Temperature", f"{result['weather_data']['temperature']:.1f}°C")
                    st.metric("Humidity", f"{result['weather_data']['humidity']:.1f}%")
                
                with col4:
                    st.metric("Days in Month", result['calendar_data']['num_days'])
                    st.metric("Holidays", result['calendar_data']['holidays'])
                
            except Exception as e:
                st.error(f"Prediction failed: {e}")

def batch_prediction_page():
    st.header("Batch Prediction")
    
    st.markdown("Upload a CSV file with multiple records for batch prediction")
    
    # File upload
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.subheader("Uploaded Data")
            st.dataframe(df.head())
            
            if st.button("Run Batch Prediction"):
                with st.spinner("Processing batch prediction..."):
                    results = st.session_state.predictor.batch_predict(df)
                
                st.subheader("Prediction Results")
                st.dataframe(results)
                
                # Download results
                csv = results.to_csv(index=False)
                st.download_button(
                    label="Download Results",
                    data=csv,
                    file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"Error processing file: {e}")

def model_info_page():
    st.header("Model Information")
    
    # Model details
    st.subheader("Model Details")
    st.write("- **Algorithm**: Random Forest / XGBoost")
    st.write("- **Features**: Weather, consumption history, calendar data")
    st.write("- **Target**: Monthly electricity consumption (kWh)")
    
    # Feature importance (if available)
    if hasattr(st.session_state.predictor.model, 'feature_importances_'):
        st.subheader("Feature Importance")
        # This would require loading feature names from the preprocessor
        st.info("Feature importance visualization would be displayed here")

def data_analysis_page():
    st.header("Data Analysis")
    
    if st.session_state.prediction_history:
        df = pd.DataFrame([p['input_data'] for p in st.session_state.prediction_history])
        df['predicted_consumption'] = [p['predicted_consumption'] for p in st.session_state.prediction_history]
        
        st.subheader("Prediction History")
        st.dataframe(df)
        
        # Visualizations
        if len(df) > 1:
            st.subheader("Consumption by Region")
            fig = px.bar(df.groupby('region')['predicted_consumption'].mean().reset_index(),
                        x='region', y='predicted_consumption',
                        title="Average Predicted Consumption by Region")
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Consumption by Consumer Type")
            fig = px.box(df, x='consumer_type', y='predicted_consumption',
                        title="Consumption Distribution by Consumer Type")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No prediction history available. Make some predictions first!")

if __name__ == "__main__":
    main()