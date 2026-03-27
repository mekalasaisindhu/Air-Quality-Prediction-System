import pandas as pd
import numpy as np
import os
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
WAQI_TOKEN = os.getenv("WAQI_TOKEN", "demo") # Default to demo token if not set

def generate_sample_data(output_path='data/air_quality_data.csv'):
    """Generates synthetic air quality data for demonstration."""
    np.random.seed(42)
    start_date = datetime(2023, 1, 1)
    num_days = 365
    date_range = [start_date + timedelta(days=i) for i in range(num_days)]
    
    data = {
        'Date': date_range,
        'PM2.5': np.random.uniform(5, 150, num_days),
        'PM10': np.random.uniform(10, 200, num_days),
        'NO2': np.random.uniform(5, 100, num_days),
        'CO': np.random.uniform(0.1, 5, num_days),
        'SO2': np.random.uniform(1, 50, num_days),
        'O3': np.random.uniform(5, 120, num_days),
        'Temperature': np.random.uniform(-5, 40, num_days),
        'Humidity': np.random.uniform(10, 90, num_days),
        'Wind_Speed': np.random.uniform(0, 25, num_days)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate synthetic AQI (simplified calculation for demo)
    # AQI is typically the max of individual pollutant indices, but here we use a weighted average
    df['AQI'] = (df['PM2.5'] * 0.5 + df['PM10'] * 0.2 + df['NO2'] * 0.1 + df['CO'] * 10 + df['SO2'] * 0.1 + df['O3'] * 0.1).round(0)
    
    # Clip AQI to realistic range
    df['AQI'] = df['AQI'].clip(0, 500)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Sample data generated at: {output_path}")
    return df

def load_data(file_path='data/air_quality_data.csv'):
    """Loads dataset from csv."""
    if not os.path.exists(file_path):
        print(f"File {file_path} not found. Generating sample data...")
        return generate_sample_data(file_path)
    return pd.read_csv(file_path)

def fetch_live_data(city, token=None):
    """Fetches real-time air quality data for a city using WAQI API."""
    api_token = token if token and token != "" else WAQI_TOKEN
    url = f"https://api.waqi.info/feed/{city}/?token={api_token}"
    try:
        response = requests.get(url)
        res_data = response.json()
        
        if res_data['status'] == 'ok':
            data = res_data['data']
            iaqi = data.get('iaqi', {})
            
            # Map API fields to our internal format
            # API uses codes: pm25, pm10, co, no2, so2, o3, t (temp), h (humidity), w (wind)
            live_entry = {
                'City': data['city']['name'],
                'AQI': data.get('aqi'),
                'PM2.5': iaqi.get('pm25', {}).get('v'),
                'PM10': iaqi.get('pm10', {}).get('v'),
                'CO': iaqi.get('co', {}).get('v'),
                'NO2': iaqi.get('no2', {}).get('v'),
                'SO2': iaqi.get('so2', {}).get('v'),
                'O3': iaqi.get('o3', {}).get('v'),
                'Temperature': iaqi.get('t', {}).get('v'),
                'Humidity': iaqi.get('h', {}).get('v'),
                'Wind_Speed': iaqi.get('w', {}).get('v'),
                'Time': data['time']['s']
            }
            return live_entry
        else:
            print(f"Error fetching data: {res_data.get('data')}")
            return None
    except Exception as e:
        print(f"Expection during API call: {e}")
        return None

if __name__ == "__main__":
    generate_sample_data()
