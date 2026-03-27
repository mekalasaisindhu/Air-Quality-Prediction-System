import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
from data_loader import load_data
from preprocessing import clean_data, feature_engineering, prepare_data

def train_and_evaluate():
    # Load and preprocess data
    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)
    X_train, X_test, y_train, y_test, scaler, features = prepare_data(df)
    
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    }
    
    best_model = None
    best_r2 = -float('inf')
    results = {}
    
    os.makedirs('models', exist_ok=True)
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
        print(f"{name} Results: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.2f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = name
            
    # Save the best model, scaler, and features
    model_data = {
        'model': best_model,
        'scaler': scaler,
        'features': features,
        'model_name': best_model_name
    }
    joblib.dump(model_data, 'models/best_model.joblib')
    print(f"\nBest model ({best_model_name}) saved to models/best_model.joblib")
    return results

if __name__ == "__main__":
    train_and_evaluate()
