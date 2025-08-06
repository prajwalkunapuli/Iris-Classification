# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

# Load model
with open("iris_model.pkl", "rb") as f:
    model = pickle.load(f)

# FastAPI app
app = FastAPI(title="Iris Classifier API")

# Species labels
species_names = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# Request body schema
class IrisRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Prediction endpoint
@app.post("/predict")
def predict_iris(data: IrisRequest):
    input_data = np.array([[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]])
    prediction = model.predict(input_data)[0]
    species = species_names[prediction]
    return {
        "predicted_class": int(prediction),
        "species_name": species
    }
