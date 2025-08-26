# app.py
# A Streamlit web application for visualizing flood risk at IARE, Dundigal.

# 1. Import necessary libraries: streamlit, requests, pandas, and folium (if needed for advanced maps).
import streamlit as st
import requests
import pandas as pd

# 2. Configure the Streamlit page with a title, icon, and layout.
st.set_page_config(page_title="IARE Flood Prediction", page_icon="🌧️", layout="wide")

# 3. Define the main title and a short description of the application on the page.
st.title("IARE Flood Risk Prediction")
st.write("Predict and visualize flood risk for key zones at IARE, Dundigal based on forecasted rainfall.")

# 4. Create a sidebar for user inputs.
st.sidebar.header("Input Parameters")
rainfall_mm = st.sidebar.slider("Forecasted Rainfall (in mm)", min_value=0.0, max_value=250.0, value=50.0, step=0.1)

# 5. Define the URL of your running FastAPI backend.
BACKEND_URL = "http://127.0.0.1:8000/predict"

# 6. Create a main section for displaying the results.
predict_btn = st.button("Predict")

if predict_btn:
    with st.spinner("Fetching predictions..."):
        payload = {"rainfall_mm": rainfall_mm}
        try:
            response = requests.post(BACKEND_URL, json=payload, timeout=10)
            if response.status_code == 200:
                results = response.json()
                df = pd.DataFrame(results)
                st.success("Prediction successful!")
                cols = st.columns(len(df))
                def get_color(risk):
                    return "red" if risk == "High" else "green"
                for i, row in df.iterrows():
                    cols[i].metric(
                        label=row["zone_name"],
                        value=row["risk_level"],
                        delta=f"Confidence: {row['confidence_score']}",
                        delta_color=get_color(row["risk_level"])
                    )
                # 8. (Optional but recommended) Add a map visualization.
                st.write("## Map of IARE Zones")
                st.map(pd.DataFrame({
                    "lat": [17.60, 17.601, 17.602],
                    "lon": [78.41, 78.411, 78.412]
                }))
            else:
                st.error(f"API Error: {response.status_code} - {response.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")
