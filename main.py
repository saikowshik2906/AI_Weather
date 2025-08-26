# main.py
# A FastAPI application for the IARE Dundigal Flood Risk Prediction system.

# 1. Import necessary libraries: FastAPI for the app, Pydantic's BaseModel for data validation,
#    joblib for loading the ML model, and typing for type hints (List).
#    Also import os to check for file existence.
import os
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib

# 2. Define Pydantic models for request and response to ensure data validation.
#    - Create an 'InputFeatures' model that accepts 'rainfall_mm' as a float.
#    - Create a 'PredictionOutput' model that will contain 'zone_name' (str), 
#      'risk_level' (str), and 'confidence_score' (float).
class InputFeatures(BaseModel):
    rainfall_mm: float

class PredictionOutput(BaseModel):
    zone_name: str
    risk_level: str
    confidence_score: float

# 3. Initialize the FastAPI application with a title and version.
app = FastAPI(title="IARE Flood Risk Prediction API", version="1.0")

# 4. Define a function to load the trained machine learning model.
#    - The function should load the model from 'models/flood_model_v1.pkl' using joblib.
#    - It should check if the file exists before loading. If not, it should raise a FileNotFoundError.
#    - Store the loaded model in a global variable so it's loaded only once at startup.
model = None

def load_model():
    global model
    model_path = os.path.join("models", "flood_model_v1.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model = joblib.load(model_path)

# 5. Create a root endpoint "/" with a GET method that returns a welcome message.
#    The message should introduce the API, for example: {"message": "IARE Flood Risk Prediction API"}
@app.get("/")
def root():
    return {"message": "IARE Flood Risk Prediction API"}

# 6. Create the main prediction endpoint at "/predict" using a POST method.
#    - This function should take the 'InputFeatures' model as its request body.
#    - Inside the function, prepare the features for the model. For now, we can use the input directly.
#      (In a real scenario, you would create all features like rolling averages here).
#    - Use the loaded model to predict the risk. Use model.predict() for the label and model.predict_proba() for the confidence.
#    - Implement dummy logic for now to return predictions for a few key zones around IARE.
#      Example zones: "IARE Main Gate", "Campus Sports Ground", "North Campus Hostels".
#    - Map the prediction output (e.g., 0 or 1) to a human-readable risk level ("Low", "High").
#    - Structure the final output as a list of 'PredictionOutput' Pydantic models.
#    - Return the list of predictions.
@app.post("/predict", response_model=List[PredictionOutput])
def predict(input: InputFeatures):
    # Dummy logic for demonstration
    zones = [
        "IARE Main Gate",
        "Campus Sports Ground",
        "North Campus Hostels"
    ]
    # If model is loaded, use it; else, use dummy logic
    if model:
        # Example: model expects [[rainfall_mm]]
        X = [[input.rainfall_mm]]
        preds = model.predict(X)
        confidences = model.predict_proba(X)
        # For demonstration, assume model returns one prediction per zone
        risk_map = {0: "Low", 1: "High"}
        results = []
        for i, zone in enumerate(zones):
            label = preds[0] if len(preds) == 1 else preds[i]
            conf = max(confidences[0]) if len(confidences) == 1 else max(confidences[i])
            results.append(PredictionOutput(
                zone_name=zone,
                risk_level=risk_map.get(label, "Unknown"),
                confidence_score=round(conf, 2)
            ))
        return results
    else:
        # Dummy logic: rainfall < 50 is Low, else High
        risk_level = "Low" if input.rainfall_mm < 50 else "High"
        confidence = 0.8 if risk_level == "Low" else 0.9
        return [
            PredictionOutput(zone_name=zone, risk_level=risk_level, confidence_score=confidence)
            for zone in zones
        ]

# 7. Add a startup event to the FastAPI app.
#    - This event will call the model loading function when the application starts.
#    - This is a best practice to ensure the model is ready before the first request arrives.
@app.on_event("startup")
def startup_event():
    try:
        load_model()
    except Exception as e:
        print(f"Model loading failed: {e}")
