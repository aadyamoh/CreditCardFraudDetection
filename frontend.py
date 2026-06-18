import streamlit as st
import requests

st.title("Transaction Fraud Detector Engine")

amt = st.number_input("Transaction Amount ($)", value=45.00, step=0.01)
city_pop = st.number_input("City Population", value=3500, step=1)
lat = st.number_input("Latitude", value=36.0788, step=0.0001, format="%.4f")
long = st.number_input("Longitude", value=-81.1781, step=0.0001, format="%.4f")
gender_label = st.selectbox("Gender", ["Male", "Female"])

gender = 0 if gender_label == "Male" else 1

if st.button("Analyze Transaction"):
    payload = {
        "amt": amt,
        "city_pop": city_pop,
        "lat": lat,
        "long": long,
        "gender": gender
    }
    
    try:
        response = requests.post("http://127.0.0.1:5000/predict", json=payload)
        data = response.json()
        
        if data["status"] == "success":
            if data["prediction"] == 1:
                st.error("Fraudulent Transaction Detected!")
            else:
                st.success("Normal Transaction")
        else:
            st.error(f"Error: {data['message']}")
    except Exception as e:
        st.error("Could not connect to the Backend server. Ensure app.py is running.")