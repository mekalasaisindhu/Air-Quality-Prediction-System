# Air Quality Prediction System - Project Report

## 1. Project Objective
The **Air Quality Prediction System** is an end-to-end Machine Learning solution designed to forecast and monitor the Air Quality Index (AQI). It combines historical data analysis, predictive modeling (ML), and real-time API integration to provide actionable insights for urban environments.

---

## 2. Technologies Used
- **Programming Language**: Python 3.x
- **Frontend/UI**: Streamlit (Interactive Dashboard)
- **Machine Learning**: 
  - Scikit-learn (Random Forest Regressor)
  - XGBoost (Extreme Gradient Boosting)
  - Joblib (Model Serialization)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **API Integration**: WAQI (World Air Quality Index) API
- **Environment Management**: Python-dotenv (.env)

---

## 3. System Architecture & Workflow

### A. Data Management
1. **Synthetic Data**: Generated using `src/data_loader.py` for initial testing.
2. **Kaggle Data**: Real-world India Air Quality dataset (`kaggle_city_day.csv`) for historical validation.
3. **Live Data**: Fetched via `fetch_live_data` from the WAQI API.

### B. Machine Learning Pipeline
1. **Preprocessing (`src/preprocessing.py`)**: Handles missing values, scales features using `StandardScaler`, and prepares time-series data.
2. **Training (`src/train_model.py`)**: Trains both Random Forest and XGBoost models. It selects the best-performing model based on $R^2$ score and RMSE.
3. **Inference**: Loading the saved `.joblib` model to predict AQI for upcoming hours or days.

### C. Information Delivery (Streamlit App)
- **Dashboard**: Interactive data analysis with file upload support for custom CSVs.
- **Live Monitoring**: Real-time AQI tracking for 28 Indian states using authentic API tokens.
- **Predictions**: AI-driven forecasts based on the trained model.

---

## 4. Key Features
- ✅ **Dynamic Dashboards**: Visualize trends, correlations, and pollutant distributions.
- ✅ **Real-Time Data**: Instant updates from ground-level sensors across India.
- ✅ **Custom File Support**: Users can upload their own datasets for instant analysis.
- ✅ **ML Predictions**: Forecast future pollution levels based on environmental factors.
- ✅ **Secure Configuration**: API tokens handled via `.env` for privacy.

---

## 5. File Structure
```text
Air Quality Prediction System/
├── data/
│   ├── air_quality_data.csv    # Synthetic sample
│   └── kaggle_city_day.csv     # Real India dataset
├── models/
│   └── best_model.joblib       # Trained ML model
├── src/
│   ├── app.py                  # Main Streamlit UI
│   ├── data_loader.py          # Synthetic data generator
│   ├── preprocessing.py        # Cleaning & Scaling logic
│   ├── train_model.py          # Training script
│   └── download_dataset.py     # Script to fetch Kaggle data
├── .env                        # Secure API token storage
├── requirements.txt            # Project dependencies
└── PROJECT_REPORT.md           # This document
```

---

## 6. How to Run the Project
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Setup API Token**:
   Add your WAQI token to the `.env` file:
   `WAQI_TOKEN=your_token_here`
3. **Run the App**:
   ```bash
   streamlit run src/app.py
   ```

---

## 7. Future Enhancements
- Integration with IoT sensors for hybrid prediction.
- Mobile application interface.
- Inclusion of satellite data for large-scale forecasting.
