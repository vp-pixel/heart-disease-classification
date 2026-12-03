
import streamlit as st
import pandas as pd
import joblib

model = joblib.load('classification_model.joblib')

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("Heart Disease Prediction")

st.write("BDA700 - Health Analytics")
st.write("Enter patient information to predict heart disease.")

st.divider()

col1, col2 = st.columns(2)

with col1:

    age = st.number_input('Age (years)', 18, 100, 55)

    sex = st.selectbox('Sex (0 = Female, 1 = Male)', [0, 1])

    cp = st.selectbox(
        'Chest Pain Type',
        [1, 2, 3, 4],
        help='1 = Typical angina, 2 = Atypical angina, 3 = Non-anginal pain, 4 = Asymptomatic'
    )

    trestbps = st.number_input(
        'Resting Blood Pressure (mmHg)', 70, 250, 130
    )

    chol = st.number_input(
        'Cholesterol (mg/dL)', 80, 700, 240
    )

    fbs = st.selectbox(
        'Fasting Blood Sugar above 120 mg/dL',
        [0, 1],
        help='0 = No, 1 = Yes'
    )

    restecg = st.selectbox(
        'Resting ECG Results',
        [0, 1, 2],
        help='0 = Normal, 1 = ST-T abnormality, 2 = Left ventricular hypertrophy'
    )

with col2:

    thalach = st.number_input(
        'Maximum Heart Rate (bpm)', 60, 220, 150
    )

    exang = st.selectbox(
        'Exercise Induced Angina',
        [0, 1],
        help='0 = No, 1 = Yes'
    )

    oldpeak = st.number_input(
        'ST Depression', 0.0, 7.0, 1.0
    )

    slope = st.selectbox(
        'ST Slope',
        [1, 2, 3],
        help='1 = Upsloping, 2 = Flat, 3 = Downsloping'
    )

    ca = st.selectbox(
        'Number of Major Vessels', [0, 1, 2, 3]
    )

    thal = st.selectbox(
        'Thal Test Result',
        [3, 6, 7],
        help='3 = Normal, 6 = Fixed defect, 7 = Reversible defect'
    )

st.divider()

if st.button('Predict Heart Disease', type='primary'):

    patient_data = pd.DataFrame({
        'age': [age],
        'sex': [sex],
        'cp': [cp],
        'trestbps': [trestbps],
        'chol': [chol],
        'fbs': [fbs],
        'restecg': [restecg],
        'thalach': [thalach],
        'exang': [exang],
        'oldpeak': [oldpeak],
        'slope': [slope],
        'ca': [ca],
        'thal': [thal]
    })

    prediction = model.predict(patient_data)

    if prediction[0] == 1:
        st.warning("Predicted Classification: Heart Disease Present")
    else:
        st.success("Predicted Classification: Heart Disease Absent")
