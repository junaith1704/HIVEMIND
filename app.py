import streamlit as st
import joblib
import numpy as np
import requests, csv, os

model = joblib.load(r'C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_models\model.pkl')

st.title("Heart Disease Prediction App")

age = st.number_input("Age", min_value=1, max_value=120)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Rest ECG", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved")
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Oldpeak")
slope = st.selectbox("Slope of ST segment", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thal", [0, 1, 2, 3])

if sex == "Male":
    sex = 1
else:
    sex = 0

features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                      thalach, exang, oldpeak, slope, ca, thal]])

if st.button("Predict"):
    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("⚠ The model predicts risk of heart disease.")
    else:
        st.success("No heart disease predicted.")

    new_row = [age, sex, cp, trestbps, chol, fbs, restecg,
               thalach, exang, oldpeak, slope, ca, thal, prediction[0]]

    csv_path = r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_data\new_data.csv"

    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["age","sex","cp","trestbps","chol","fbs","restecg",
                             "thalach","exang","oldpeak","slope","ca","thal","target"])
        writer.writerow(new_row)

    try:
        requests.post("http://localhost:5678/webhook/new-data", timeout=3)
        st.info("New data saved and retraining triggered.")
    except:
        st.info("New data saved.")