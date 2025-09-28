import streamlit as st
import joblib
import pandas as pd

# Load the trained Decision Tree model
try:
    dt_model = joblib.load('decision_tree_model.joblib')
except FileNotFoundError:
    st.error("Model file 'decision_tree_model.joblib' not found. Please make sure you have trained and saved the model.")
    st.stop()

st.title("Crop Recommendation App")

st.write("Enter the environmental parameters to get a crop recommendation.")

# Create input fields for the features
N = st.number_input("Nitrogen (N)", min_value=0, max_value=140, value=50)
P = st.number_input("Phosphorus (P)", min_value=5, max_value=145, value=50)
K = st.number_input("Potassium (K)", min_value=5, max_value=205, value=50)
temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=100.0)


if st.button("Get Recommendation"):
    # Prepare the input data as a pandas DataFrame
    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                              columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])

    # Make a prediction
    prediction = dt_model.predict(input_data)

    st.success(f"The recommended crop is: {prediction[0]}")

st.markdown("""
**Instructions for deployment:**
1. Save the code above as `app.py` in the same directory where you saved `decision_tree_model.joblib` and `requirements.txt`.
2. Open your terminal or command prompt.
3. Navigate to the directory where you saved the files.
4. Run the command: `streamlit run app.py`
5. Your Streamlit app will open in your web browser.
""")
