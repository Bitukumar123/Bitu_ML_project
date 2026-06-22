from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import uvicorn

app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices based on various features",
    version="1.0.0"
)

# Load Model
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

# Input Schema
class HouseInput(BaseModel):
    furnishing: int
    bathrooms: int
    facing: int
    security_numeric: float
    built_up_area_numeric_in_sq_ft: float
    balcony_numeric: int
    floor_number: int
    total_floors: int
    age_numeric: float
    AC: int
    Bed: int
    CCTV: int
    Cupboard: int
    Fridge: int
    Geyser: int
    Intercom: int
    Microwave: int
    Sofa: int
    Stove: int
    TV: int
    Washing_Machine: int
    Garden: int
    Gas_Pipeline: int
    Gated_Community: int
    Gym: int
    Kids_Area: int
    Lift: int
    Parking: int
    Pet_Allowed: int
    Pool: int
    Power_Backup: int
    Sports_Facility: int
    Water_Supply: int


# Home Route
@app.get("/")
def home():
    return {
        "message": "Welcome to House Price Prediction API",
        "developer": "Bitu Kumar"
    }


# Health Check
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Prediction Route
@app.post("/predict")
def predict_house_price(data: HouseInput):

    features = np.array([[
        data.furnishing,
        data.bathrooms,
        data.facing,
        data.security_numeric,
        data.built_up_area_numeric_in_sq_ft,
        data.balcony_numeric,
        data.floor_number,
        data.total_floors,
        data.age_numeric,
        data.AC,
        data.Bed,
        data.CCTV,
        data.Cupboard,
        data.Fridge,
        data.Geyser,
        data.Intercom,
        data.Microwave,
        data.Sofa,
        data.Stove,
        data.TV,
        data.Washing_Machine,
        data.Garden,
        data.Gas_Pipeline,
        data.Gated_Community,
        data.Gym,
        data.Kids_Area,
        data.Lift,
        data.Parking,
        data.Pet_Allowed,
        data.Pool,
        data.Power_Backup,
        data.Sports_Facility,
        data.Water_Supply
    ]])

    prediction = model.predict(features)[0]

    return {
        "predicted_price": round(float(prediction), 2),
        "currency": "INR"
    }


# Model Info
@app.get("/model-info")
def model_info():
    return {
        "model_name": "House Price Prediction",
        "algorithm": "Linear Regression",
        "r2_score": 0.9333,
        "features": 33
    }


if __name__ == "__main__":
  uvicorn.run(app, host="0.0.0.0", port=8000)