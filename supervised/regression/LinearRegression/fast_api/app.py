from fastapi import FastAPI
from joblib import load
import pandas as pd
from student_data import StudentClass


app = FastAPI(
    title="Linear Regression API",
    version="1.0"
)

model = load("../saved_model/model.pkl")
scaler = load("../saved_model/scaler.pkl")


@app.get("/")
def get_root():
    return {"message": "Ml is running :)"}


@app.post("/predict")
def predict(data:StudentClass):
    input_data = pd.DataFrame({
        "Hours Studied": [data.Hours_Studied],
        "Previous Scores": [data.Previous_Scores],
        "Sleep Hours": [data.Sleep_Hours],
        "Sample Question Papers Practiced": [data.Sample_Question_Papers_Practiced],
        "Extracurricular Activities": [data.Extracurricular_Activities]
    })

    input_data = input_data[scaler.feature_names_in_]

    X_scaled = scaler.transform(input_data)
    y = model.predict(X_scaled)

    return {
        "prediction: " : float(y[0])
    }