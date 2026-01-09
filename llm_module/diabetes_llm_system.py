import openai
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import json
import os
from dotenv import load_dotenv

# Load environment variables
env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(env_path)

# Load OpenAI API key from environment variables
openai.api_key = os.getenv("OPENAI_API_KEY")

# Load model and scaler
try:
    model = joblib.load("local_model.joblib")
    scaler = joblib.load("scaler.joblib")
except Exception as e:
    raise RuntimeError(f"❌ Failed to load model or scaler: {e}")

# FastAPI app
app = FastAPI()

# Pydantic input model
class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

def generate_llm_explanation(probability: float, input_data: dict) -> str:
    """
    Generates a natural language explanation using OpenAI's GPT model.
    """
    # Prepare the prompt for LLM
    prompt = f"""
    Given the following diabetes prediction information:
    - Pregnancies: {input_data['Pregnancies']}
    - Glucose: {input_data['Glucose']}
    - BloodPressure: {input_data['BloodPressure']}
    - SkinThickness: {input_data['SkinThickness']}
    - Insulin: {input_data['Insulin']}
    - BMI: {input_data['BMI']}
    - DiabetesPedigreeFunction: {input_data['DiabetesPedigreeFunction']}
    - Age: {input_data['Age']}
    
    The model has predicted a diabetes risk probability of {probability * 100:.1f}%.

    Please provide a natural language explanation of this prediction, highlighting the key factors that contributed to the result, and offer advice for the person based on the risk level.
    """

    # Call OpenAI API to generate explanation
    try:
        response = openai.Completion.create(
            engine="text-davinci-003",  # Or use "gpt-3.5-turbo" for GPT-3.5 or any available model
            prompt=prompt,
            max_tokens=200,
            temperature=0.7
        )
        explanation = response.choices[0].text.strip()
        return explanation
    except Exception as e:
        return f"Error generating explanation: {e}"

@app.post("/predict")
def predict(input: DiabetesInput):
    try:
        input_data = input.dict()
        df = pd.DataFrame([input_data])
        df_scaled = scaler.transform(df)

        # Predict diabetes probability
        probability = model.predict_proba(df_scaled)[0][1]
        prediction = int(probability > 0.5)

        # Generate the explanation using LLM
        explanation = generate_llm_explanation(probability, input_data)

        return {
            "prediction": prediction,
            "probability": round(probability, 3),
            "explanation": explanation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

# To run: uvicorn diabetes_llm_system:app --reload
