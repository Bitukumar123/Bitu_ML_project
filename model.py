from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import uvicorn

app = FastAPI(
    title="Iris Flower Prediction API",
    description="Predict Iris flower species using Machine Learning",
    version="1.0.0"
)

# Load Model
with open("iris_model.pkl", "rb") as f:
    model = pickle.load(f)

# Input Schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Class Labels
species = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

# Home Route
@app.get("/")
def home():
    return {
        "message": "Welcome to Iris Prediction API",
        "developer": "Bitu Kumar"
    }

# Health Check
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Prediction Route
@app.post("/predict")
def predict_iris_species(input_data: IrisInput):

    features = np.array([[
        input_data.sepal_length,
        input_data.sepal_width,
        input_data.petal_length,
        input_data.petal_width
    ]])

    prediction = model.predict(features)[0]

    return {
        "prediction_id": int(prediction),
        "species": species[int(prediction)],
        "input": input_data.model_dump()
    }

# Model Info Route
@app.get("/model-info")
def model_info():
    return {
        "model_name": "Iris Classifier",
        "classes": ["Setosa", "Versicolor", "Virginica"]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)