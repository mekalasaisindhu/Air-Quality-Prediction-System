import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def clean_data(df):
    """Handles missing values and basic cleaning."""
    df = df.copy()
    # Handle missing values if any
    df = df.fillna(df.median(numeric_only=True))
    return df

def feature_engineering(df):
    """Creates additional features for prediction."""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Is_Weekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Lag features (previous day AQI)
    df['AQI_Lag1'] = df['AQI'].shift(1)
    df = df.dropna() # Drop first row with NaN lag
    
    return df

def prepare_data(df, target_col='AQI'):
    """Splits data into train/test and scales features."""
    # Features excluding Date and target
    features = [col for col in df.columns if col not in ['Date', target_col]]
    X = df[features]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, features

if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    df_clean = clean_data(df)
    df_feat = feature_engineering(df_clean)
    X_train, X_test, y_train, y_test, scaler, features = prepare_data(df_feat)
    print(f"Data prepared. Training set size: {X_train.shape}")
