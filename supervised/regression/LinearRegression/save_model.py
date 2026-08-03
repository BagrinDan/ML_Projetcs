from sklearn.preprocessing import StandardScaler
from joblib import dump, load
from model import linear_regression_model
import pandas as pd
from helper import get_dataset



def save_model():
    model, scaler = linear_regression_model()

    dump(scaler, "scaler.pkl")
    dump(model, "model.pkl")


def get_saved_model():
    model = load("saved_model/model.pkl")
    scaler = load("saved_model/scaler.pkl")

    print("Expected features:", scaler.feature_names_in_)

    data = pd.DataFrame({
        "Hours Studied": [7],
        "Previous Scores": [99],
        "Sleep Hours": [9],
        "Sample Question Papers Practiced": [1],
        "Extracurricular Activities": [1]
    })

    X = scaler.transform(data)

    predict = model.predict(X)

    print(predict)

#save_model()
get_saved_model()