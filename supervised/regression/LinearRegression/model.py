import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from helper import get_dataset
from helper import get_base_coef
from helper import get_permutation_coef

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



# Preprocess data to split into tran/test/validation (70/15/15) ratio and scaling it
def preprocess_data(df):
    # Split Train 70% / Test 15% / Validation 15%
    X = df.drop(columns=["Performance Index"])
    y = df["Performance Index"]

    X = pd.get_dummies(X, drop_first=True)
    X = X.rename(columns={'Extracurricular Activities_Yes': 'Extracurricular Activities'})

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.176, random_state=42
    )

    # Scaling Data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return (
            X_train_scaled, 
            X_val_scaled, 
            X_test_scaled, 
            y_train, 
            y_val, 
            y_test,
            scaler
    ) 


# Train model using gradient
def train_by_gradient(df):
    (
        X_train_scaled, 
        X_val_scaled, 
        _, 
        y_train, 
        y_val,
        _,
        scaler    
    ) = preprocess_data(df)

    model = SGDRegressor(
        max_iter=1000,
        learning_rate='optimal',
        random_state=42)
    
    model.fit(
        X_train_scaled, 
        y_train
    )

    return model, X_val_scaled, y_val, scaler


# Train model using method equation
def train_by_method_equation(df):
    (
        X_train_scaled, 
        X_val_scaled, 
        _, 
        y_train, 
        y_val, 
        _,
        scaler
    ) = preprocess_data(df)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    return (
        model,
        scaler,
        X_val_scaled,
        y_val
    )


# Evaluate model using mae, rmse, r^2
def evaluate_model(model, X, y):
    y_pred = model.predict(X)

    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, y_pred)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")

    return {"mae": mae, "rmse": rmse, "r2": r2, "y_pred": y_pred}


# Model
def showcast_models():
    df = get_dataset()

    # I choosed Equation Method because it's shows better results, even if the difference
    # is minimal. Also this method is faster and much effective when we have an simple dataset
    print('-- Method equation --')
    model, X_val_scaled, y_val = train_by_method_equation(df)

    get_base_coef(df, model)
    get_permutation_coef(df, X_val_scaled, y_val,model)

    evaluate_model(model, X_val_scaled, y_val)

    print('-- Gradient --')
    model, X_val_scaled, y_val = train_by_gradient(df)

    get_base_coef(df, model)
    get_permutation_coef(df, X_val_scaled, y_val,model)

    evaluate_model(model, X_val_scaled, y_val)


# Function to pack model and scaler for deploy
def linear_regression_model():
    df = get_dataset()

    model, scaler, _, _, = train_by_method_equation(df)
    
    return model, scaler


if __name__ == "__main__":
    showcast_models()