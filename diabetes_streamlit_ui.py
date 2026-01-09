
# diabetes_streamlit_ui.py
# Streamlit UI for diabetes prediction + GPT advice (styled)

import streamlit as st
import requests
import json

st.set_page_config(page_title="Diabetes Risk Advisor", layout="centered")
st.title("🩺 Diabetes Risk & LLM Advisor")
st.markdown("### Enter patient details to receive an AI-powered risk assessment and treatment suggestions.")

with st.form("patient_form"):
    st.subheader("🧍 Patient Demographics")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=45)
        pregnancies = st.number_input("Pregnancies", min_value=0, value=0)
        ethnicity = st.selectbox("Ethnicity", ["Unknown", "White", "African American", "Hispanic", "Asian", "Native American"])
        family_history = st.radio("Family History of Diabetes", ["Yes", "No"])

    with col2:
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
        glucose = st.number_input("Glucose (mg/dL)", min_value=50.0, max_value=300.0, value=100.0)
        insulin = st.number_input("Insulin (uU/mL)", min_value=0.0, max_value=900.0, value=80.0)
        bp = st.number_input("Blood Pressure (mmHg)", min_value=40.0, max_value=200.0, value=80.0)

    skin_thickness = st.slider("Skin Thickness (mm)", 5.0, 50.0, 20.0)
    dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)

    st.subheader("🧪 Symptoms & Lab Results")
    symptoms = st.multiselect("Symptoms", ["polyuria", "polydipsia", "polyphagia", "fatigue", "blurred vision", "tingling", "slow healing"])

    lab_col1, lab_col2, lab_col3 = st.columns(3)
    with lab_col1:
        a1c = st.number_input("A1C (%)", min_value=4.0, max_value=15.0, value=5.5)
    with lab_col2:
        hdl = st.number_input("HDL (mg/dL)", min_value=20.0, max_value=100.0, value=50.0)
    with lab_col3:
        tg = st.number_input("Triglycerides (mg/dL)", min_value=50.0, max_value=500.0, value=150.0)

    submitted = st.form_submit_button("🔍 Analyze")

if submitted:
    with st.spinner("Analyzing with machine learning model and GPT-4..."):
        payload = {
            "age": age,
            "bmi": bmi,
            "glucose": glucose,
            "insulin": insulin,
            "blood_pressure": bp,
            "skin_thickness": skin_thickness,
            "diabetes_pedigree": dpf,
            "pregnancies": pregnancies,
            "ethnicity": ethnicity,
            "family_history": family_history,
            "symptoms": symptoms,
            "lab_results": {
                "A1C": a1c,
                "HDL": hdl,
                "TG": tg
            }
        }

        try:
            response = requests.post("http://localhost:8000/analyze", json=payload)
            response.raise_for_status()
            result = response.json()

            st.success("✅ Analysis complete!")
            st.markdown(f"### 🧪 Prediction: **{result['model_prediction']}**")
            st.markdown(f"### 🔢 Risk Score: `{result['risk_score']}`")
            st.markdown("### 💬 GPT-4 Medical Advice")
            st.info(result['gpt_advice'])

            st.markdown("### 🔍 Top Risk Factors")
            for feature, weight in result['top_features']:
                st.write(f"- **{feature}**: `{weight:.2f}`")

        except requests.exceptions.RequestException as e:
            st.error(f"❌ Request failed: {e}")
            st.text("Request Payload:")
            st.code(json.dumps(payload, indent=2))
            if response is not None:
                st.text("Response Body:")
                st.text(response.text)
        except ValueError as e:
            st.error(f"❌ Failed to decode response: {e}")
            st.text("Raw Response:")
            st.text(response.text if response else "No response received")