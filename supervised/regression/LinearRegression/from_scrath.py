import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from helper import get_dataset 





# Preprocessing data for model
def preprocess_data(df):
    df_encoded = pd.get_dummies(df, drop_first=True, dtype=int) # drop_first
    df_encoded = df_encoded.rename(columns={'Extracurricular Activities_Yes': 'Extracurricular Activities'})
    
    target = 'Performance Index'
    y = df_encoded[target].values
    X = df_encoded.drop(columns=[target]).values.astype(float)

    X = np.hstack((np.ones((X.shape[0], 1)), X))
    X[:, 1:] = (X[:, 1:] - X[:, 1:].mean(axis=0)) / X[:, 1:].std(axis=0)

    return X, y


# Function of lost
def mse(y_true, y_pred):
    return ((y_true - y_pred) ** 2).mean()


# Train model by gradient
def train_by_gradient(X, y, lr=0.01, n_iter=1000):
    w = np.zeros(X.shape[1])
    losses = []

    for _ in range(n_iter):
        y_pred = X @ w
        losses.append(mse(y, y_pred))
        grad = (2 / len(y)) * X.T @ (y_pred - y)
        w -= lr * grad
    
    return w, losses


# Train model by normal equation
def train_by_normal_equation(X, y, lr=0.01, n_iter=1000):
    pass


# Main function
def linear_regression():
    # 1. get data
    df = get_dataset()
    
    # 2. Preprocessing data with train/test split
    X, y = preprocess_data(df)
    
    # 3. Train model by gradient
    # 4. Tran model by normal_equation
    # 5. Gets Metrics
    # 6. (Optional) Regulerization

    pass


# ==========================
# -- Optimization methods --
# ==========================

def optimize_by_normal_equation():
    pass

def optimize_by_gradient():
    pass

# =====================
# -- Quality Metrics --
# =====================

def mae():
    pass

def rmse():
    pass

def rsquare():
    pass

# ====================
# -- Regulerization --
# ====================

def ridge():
    pass

def lasso():
    pass