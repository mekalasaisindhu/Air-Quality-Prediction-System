import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from data_loader import fetch_live_data

# Set page config
st.set_page_config(page_title="Air Quality Prediction System", layout="wide")

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        color: #1f1f1f !important; /* Force dark text for visibility */
    }
    .stMetric label, .stMetric div[data-testid="stMetricValue"] {
        color: #1f1f1f !important;
    }
    .aqi-good { color: #00e400; font-weight: bold; }
    .aqi-moderate { color: #ffff00; font-weight: bold; }
    .aqi-unhealthy-sensitive { color: #ff7e00; font-weight: bold; }
    .aqi-unhealthy { color: #ff0000; font-weight: bold; }
    .aqi-very-unhealthy { color: #8f3f97; font-weight: bold; }
    .aqi-hazardous { color: #7e0023; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

def get_aqi_category(aqi):
    if aqi <= 50: return "Good", "aqi-good", "Air quality is satisfactory, and air pollution poses little or no risk."
    elif aqi <= 100: return "Moderate", "aqi-moderate", "Air quality is acceptable. However, there may be a risk for satisfies people."
    elif aqi <= 150: return "Unhealthy for Sensitive Groups", "aqi-unhealthy-sensitive", "Members of sensitive groups may experience health effects."
    elif aqi <= 200: return "Unhealthy", "aqi-unhealthy", "Everyone may begin to experience health effects."
    elif aqi <= 300: return "Very Unhealthy", "aqi-very-unhealthy", "Health alert: The risk of health effects is increased for everyone."
    else: return "Hazardous", "aqi-hazardous", "Health warning of emergency conditions: everyone is more likely to be affected."

# Load model and data
@st.cache_resource
def load_resources():
    if os.path.exists('models/best_model.joblib'):
        return joblib.load('models/best_model.joblib')
    return None

@st.cache_data
def load_data():
    if os.path.exists('data/air_quality_data.csv'):
        return pd.read_csv('data/air_quality_data.csv')
    return None

resource_data = load_resources()
df = load_data()

st.title("🌬️ ML-Based Air Quality Prediction System")
st.markdown("Predicting AQI to safeguard public health and environment.")

if resource_data and df is not None:
# Sidebar
    st.sidebar.header("Configuration")
    st.sidebar.success("API Token: Active (.env)")
    
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["Dashboard", "Live Monitoring", "Predictions", "About"])
    
    if page == "Dashboard":
        st.header("📊 Air Quality Historical Analysis")
        
        # File Uploader
        uploaded_file = st.file_uploader("Upload your Air Quality CSV file", type=['csv'])
        
        display_df = None
        if uploaded_file is not None:
            try:
                display_df = pd.read_csv(uploaded_file)
                st.success("Custom data uploaded successfully!")
            except Exception as e:
                st.error(f"Error reading file: {e}")
        else:
            display_df = df
            st.info("Showing default dataset. Upload your own CSV above for custom analysis.")

        if display_df is not None:
            # Key Metrics
            latest_data = display_df.iloc[-1]
            cat, css_class, desc = get_aqi_category(latest_data['AQI'])
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Latest AQI", f"{latest_data['AQI']:.0f}")
            col1.caption("from dataset")
            # Attempt to find common pollutants
            p25 = latest_data.get('PM2.5', 'N/A')
            p10 = latest_data.get('PM10', 'N/A')
            
            col2.metric("PM2.5", f"{p25:.1f}" if isinstance(p25, (int, float)) else p25)
            col3.metric("PM10", f"{p10:.1f}" if isinstance(p10, (int, float)) else p10)
            col4.markdown(f"**Status:** <span class='{css_class}'>{cat}</span>", unsafe_allow_html=True)
            
            st.info(desc)
            
            # Visualizations
            st.subheader("Trends in Dataset")
            date_col = 'Date' if 'Date' in display_df.columns else display_df.columns[0]
            fig, ax = plt.subplots(figsize=(12, 5))
            sns.lineplot(data=display_df.tail(50), x=date_col, y='AQI', ax=ax, color='teal')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
            st.subheader("Pollutant Correlation")
            numeric_cols = display_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                fig2, ax2 = plt.subplots(figsize=(10, 8))
                sns.heatmap(display_df[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax2)
                st.pyplot(fig2)
            else:
                st.warning("Not enough numeric columns for correlation analysis.")
        else:
            st.warning("No data available to display.")

    elif page == "Live Monitoring":
        st.header("🌍 Live Air Quality Monitoring")
        st.write("Get real-time data from the **World Air Quality Index (WAQI)** API.")
        
        # State to City Mapping for India
        india_states_cities = {
            "Andhra Pradesh": "Visakhapatnam", "Arunachal Pradesh": "Itanagar", "Assam": "Guwahati",
            "Bihar": "Patna", "Chhattisgarh": "Raipur", "Goa": "Panaji", "Gujarat": "Ahmedabad",
            "Haryana": "Gurugram", "Himachal Pradesh": "Shimla", "Jharkhand": "Ranchi",
            "Karnataka": "Bengaluru", "Kerala": "Thiruvananthapuram", "Madhya Pradesh": "Bhopal",
            "Maharashtra": "Mumbai", "Manipur": "Imphal", "Meghalaya": "Shillong", "Mizoram": "Aizawl",
            "Nagaland": "Kohima", "Odisha": "Bhubaneswar", "Punjab": "Amritsar", "Rajasthan": "Jaipur",
            "Sikkim": "Gangtok", "Tamil Nadu": "Chennai", "Telangana": "Hyderabad", "Tripura": "Agartala",
            "Uttar Pradesh": "Lucknow", "Uttarakhand": "Dehradun", "West Bengal": "Kolkata",
            "Delhi": "Delhi", "Chandigarh": "Chandigarh", "Jammu and Kashmir": "Srinagar",
            "Ladakh": "Leh", "Puducherry": "Puducherry"
        }
        
        colA, colB = st.columns([1, 1])
        with colA:
            selected_state = st.selectbox("Select State/UT (India)", ["None"] + sorted(list(india_states_cities.keys())))
        
        with colB:
            if selected_state != "None":
                search_city = india_states_cities[selected_state]
                st.info(f"Monitoring primary station in: **{search_city}**")
            else:
                search_city = st.text_input("Or Search Any City Globally", "Hyderabad")

        if st.button("Fetch Live Data"):
            with st.spinner(f"Fetching data for {search_city}..."):
                live_data = fetch_live_data(search_city)
                
                if live_data:
                    if live_data['City'].lower() == "shanghai" and search_city.lower() != "shanghai":
                        st.warning("⚠️ The API returned default Shanghai data. This can happen if the token in .env is invalid or the city is not recognized.")
                    
                    st.success(f"Data retrieved for **{live_data['City']}** as of {live_data['Time']}")
                    
                    cat, css, desc = get_aqi_category(live_data['AQI'])
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Current AQI", f"{live_data['AQI']}")
                    col2.markdown(f"**Condition:** <span class='{css}'>{cat}</span>", unsafe_allow_html=True)
                    
                    st.write("### Pollutant Breakdown")
                    p_cols = st.columns(3)
                    p_cols[0].metric("PM2.5", f"{live_data['PM2.5'] if live_data['PM2.5'] is not None else 'N/A'}")
                    p_cols[1].metric("PM10", f"{live_data['PM10'] if live_data['PM10'] is not None else 'N/A'}")
                    p_cols[2].metric("O3", f"{live_data['O3'] if live_data['O3'] is not None else 'N/A'}")
                    
                    with st.expander("Show Detailed Stats (API Raw)"):
                        st.json(live_data)

                    st.write("---")
                    st.write("### 🔮 AI Prediction for the Next Hour")
                    
                    now = datetime.now()
                    
                    # Track which values are real vs imputed
                    missing_pollutants = []
                    def clean_val(val, field_name, default):
                        if val is not None:
                            return float(val)
                        missing_pollutants.append(field_name)
                        return default

                    input_vals = {
                        'PM2.5': clean_val(live_data['PM2.5'], 'PM2.5', df['PM2.5'].mean()),
                        'PM10': clean_val(live_data['PM10'], 'PM10', df['PM10'].mean()),
                        'NO2': clean_val(live_data['NO2'], 'NO2', df['NO2'].mean()),
                        'CO': clean_val(live_data['CO'], 'CO', df['CO'].mean()),
                        'SO2': clean_val(live_data['SO2'], 'SO2', df['SO2'].mean()),
                        'O3': clean_val(live_data['O3'], 'O3', df['O3'].mean()),
                        'Temperature': clean_val(live_data['Temperature'], 'Temp', df['Temperature'].mean()),
                        'Humidity': clean_val(live_data['Humidity'], 'Humidity', df['Humidity'].mean()),
                        'Wind_Speed': clean_val(live_data['Wind_Speed'], 'Wind', df['Wind_Speed'].mean()),
                        'Month': now.month,
                        'DayOfWeek': now.weekday(),
                        'Is_Weekend': 1 if now.weekday() >= 5 else 0,
                        'AQI_Lag1': float(live_data['AQI']) if live_data['AQI'] else df['AQI'].iloc[-1]
                    }
                    
                    if missing_pollutants:
                        st.caption(f"Note: API did not provide {', '.join(missing_pollutants)}. Using regional averages for prediction.")
                    
                    input_df = pd.DataFrame([input_vals])
                    input_scaled = resource_data['scaler'].transform(input_df[resource_data['features']])
                    prediction = resource_data['model'].predict(input_scaled)[0]
                    
                    p_cat, p_css, p_desc = get_aqi_category(prediction)
                    
                    # Display prediction in a nice way
                    st.metric("Predicted AQI (Next Hour)", f"{prediction:.0f}")
                    st.markdown(f"**Predicted Condition:** <span class='{p_css}'>{p_cat}</span>", unsafe_allow_html=True)
                    
                    if prediction > 150:
                        st.warning("⚠️ High Pollution Alert! Consider wearing a mask and minimizing outdoor activity.")
                    elif prediction > 300:
                        st.error("🚨 Hazardous Conditions Alert! Stay indoors.")
                    else:
                        st.success("✅ Air quality is predicted to remain stable.")

                else:
                    st.error("Could not find data for this city. Try a major city like 'Delhi' or 'London'.")

    elif page == "Predictions":
        st.header("🔮 Forecast AQI")
        st.write("Enter the environmental conditions to predict the Air Quality Index.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            pm25 = st.number_input("PM2.5 (µg/m³)", 0.0, 500.0, float(df['PM2.5'].mean()))
            pm10 = st.number_input("PM10 (µg/m³)", 0.0, 500.0, float(df['PM10'].mean()))
            no2 = st.number_input("NO2 (µg/m³)", 0.0, 200.0, float(df['NO2'].mean()))
            co = st.number_input("CO (mg/m³)", 0.0, 10.0, float(df['CO'].mean()))
            so2 = st.number_input("SO2 (µg/m³)", 0.0, 200.0, float(df['SO2'].mean()))
        
        with col2:
            o3 = st.number_input("O3 (µg/m³)", 0.0, 300.0, float(df['O3'].mean()))
            temp = st.number_input("Temperature (°C)", -20.0, 50.0, float(df['Temperature'].mean()))
            hum = st.number_input("Humidity (%)", 0.0, 100.0, float(df['Humidity'].mean()))
            wind = st.number_input("Wind Speed (km/h)", 0.0, 100.0, float(df['Wind_Speed'].mean()))
            lag1 = st.number_input("Yesterday's AQI (Lag 1)", 0.0, 500.0, float(df['AQI'].iloc[-1]))

        if st.button("Predict AQI"):
            # Prepare input
            now = datetime.now()
            input_df = pd.DataFrame([{
                'PM2.5': pm25, 'PM10': pm10, 'NO2': no2, 'CO': co, 'SO2': so2, 'O3': o3,
                'Temperature': temp, 'Humidity': hum, 'Wind_Speed': wind,
                'Month': now.month, 'DayOfWeek': now.weekday(), 'Is_Weekend': 1 if now.weekday() >= 5 else 0,
                'AQI_Lag1': lag1
            }])
            
            # Align features with training
            input_scaled = resource_data['scaler'].transform(input_df[resource_data['features']])
            prediction = resource_data['model'].predict(input_scaled)[0]
            
            st.subheader(f"Predicted AQI: {prediction:.0f}")
            p_cat, p_css, p_desc = get_aqi_category(prediction)
            st.markdown(f"**Condition:** <span class='{p_css}'>{p_cat}</span>", unsafe_allow_html=True)
            
            if prediction > 150:
                st.warning("⚠️ High Pollution Alert! Consider wearing a mask and minimizing outdoor activity.")
            elif prediction > 300:
                st.error("🚨 Hazardous Conditions Alert! Stay indoors and use air purifiers if possible.")
            else:
                st.success("✅ Air quality is expected to be safe.")

    else:
        st.header("About the Project")
        st.write("""
        This system uses machine learning to forecast the Air Quality Index (AQI). 
        By analyzing historical data of various pollutants and weather conditions, 
        the model provides accurate predictions to help individuals and authorities 
        take proactive measures.
        
        **Model Used:** {}
        """.format(resource_data['model_name']))

else:
    st.error("Model or data files not found. Please run the training script first.")
    if st.button("Run Training"):
        os.system("python src/train_model.py")
        st.experimental_rerun()
