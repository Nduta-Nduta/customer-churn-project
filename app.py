import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from io import BytesIO

# -------------------------------
# Page Title
# -------------------------------
st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("Customer Churn Prediction App")

# -------------------------------
# Sidebar: Model Info
# -------------------------------
st.sidebar.header("Model Info")
st.sidebar.write("Model: Logistic Regression")
st.sidebar.write("Trained on Telco Customer Churn dataset")
st.sidebar.subheader("Model Performance")
st.sidebar.write(f"Accuracy: 0.82")
st.sidebar.write(f"ROC AUC: 0.87")

# -------------------------------
# Load Pipeline
# -------------------------------
pipeline_path = "../models/churn_pipeline.pkl"

if not os.path.exists(pipeline_path):
    st.error(f"Pipeline not found at {pipeline_path}")
    st.stop()

pipeline = joblib.load(pipeline_path)

# -------------------------------
# Single Customer Prediction
# -------------------------------
st.header("Single Customer Prediction")

tenure = st.number_input("Tenure Months", 0, 100, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 10000.0, 70.5)
total_charges = st.number_input("Total Charges", 0.0, 100000.0, 846.0)

gender = st.selectbox("Gender", ["Male", "Female"])
senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

new_customer = pd.DataFrame({
    "Tenure_Months": [tenure],
    "Monthly_Charges": [monthly_charges],
    "Total_Charges": [total_charges],
    "Gender": [gender],
    "Senior_Citizen": [senior_citizen],
    "Partner": [partner],
    "Dependents": [dependents],
    "Internet_Service": [internet_service],
    "Contract": [contract]
})

if st.button("Predict Churn"):
    prediction = pipeline.predict(new_customer)
    probability = pipeline.predict_proba(new_customer)[:, 1][0]

    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{probability*100:.2f}%")

    if probability >= 0.75:
        st.error("High Risk Customer")
    elif probability >= 0.40:
        st.warning("Medium Risk Customer")
    else:
        st.success("Low Risk Customer")

# -------------------------------
# Batch Prediction
# -------------------------------
st.header("Batch Prediction")

st.info("CSV columns must match: 'Tenure_Months', 'Monthly_Charges', 'Total_Charges', "
        "'Gender', 'Senior_Citizen', 'Partner', 'Dependents', 'Internet_Service', 'Contract'")

uploaded_file = st.file_uploader("Upload a CSV file with multiple customers", type=["csv"])

if st.button("Download Sample CSV Template"):
    sample_df = pd.DataFrame({
        "Tenure_Months": [12, 24],
        "Monthly_Charges": [70.5, 85.0],
        "Total_Charges": [846.0, 2040.0],
        "Gender": ["Male", "Female"],
        "Senior_Citizen": ["No", "Yes"],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
        "Internet_Service": ["DSL", "Fiber optic"],
        "Contract": ["Month-to-month", "One year"]
    })
    sample_df.to_csv("sample_customer_template.csv", index=False)
    st.success("Sample CSV template saved as 'sample_customer_template.csv' in your project folder.")

if uploaded_file:
    batch_data = pd.read_csv(uploaded_file)
    st.write("Columns in uploaded file:", batch_data.columns.tolist())

    try:
        predictions = pipeline.predict(batch_data)
        probabilities = pipeline.predict_proba(batch_data)[:, 1]

        batch_data["Churn_Prediction"] = predictions
        batch_data["Churn_Probability"] = probabilities

        st.subheader("Batch Prediction Results")
        st.dataframe(batch_data)

        st.write("Summary of predictions:")
        st.write(batch_data["Churn_Prediction"].value_counts())

        # -------------------------------
        # Color-Coded Probability Histogram
        # -------------------------------
        st.subheader("Churn Probability Distribution")
        fig, ax = plt.subplots()
        ax.hist(probabilities, bins=10, color='skyblue', edgecolor='black')
        ax.set_xlabel("Churn Probability")
        ax.set_ylabel("Number of Customers")

        # Overlay colored lines for risk
        for p in probabilities:
            if p >= 0.75:
                ax.axvline(p, color='red', alpha=0.5)
            elif p >= 0.40:
                ax.axvline(p, color='orange', alpha=0.5)
            else:
                ax.axvline(p, color='green', alpha=0.5)

        st.pyplot(fig)

        # -------------------------------
        # Download Batch Predictions CSV
        # -------------------------------
        csv_buffer = BytesIO()
        batch_data.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download Batch Predictions CSV",
            data=csv_buffer,
            file_name="batch_churn_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")
        st.info("Make sure the CSV columns exactly match the feature names your model expects.")
