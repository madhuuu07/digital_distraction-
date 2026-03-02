import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("data.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LogisticRegression(max_iter=5000)
model.fit(X_scaled, y)

st.title("AI-Based Student Digital Distraction Predictor")

st.write("Enter student details below:")

screen_time = st.slider("Screen Time (hours)", 0, 15, 5)
social = st.slider("Social Media Hours", 0, 15, 3)
gaming = st.slider("Gaming Hours", 0, 10, 2)
study = st.slider("Study Hours", 0, 15, 5)
sleep = st.slider("Sleep Hours", 0, 12, 7)
notifications = st.slider("Notifications per day", 0, 200, 50)
stress = st.slider("Stress Level (1-5)", 1, 5, 3)
cgpa = st.slider("CGPA", 0.0, 10.0, 7.0)

if st.button("Predict Distraction Level"):

    input_data = np.array([[screen_time, social, gaming, study, sleep,
                            notifications, stress, cgpa]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    st.success(f"Predicted Distraction Level: {prediction[0]}")