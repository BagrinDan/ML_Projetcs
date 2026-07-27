import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

path = '/datasets/Student_Performance.csv'

# Get dataset in raw form datasets folder
def get_dataset():
    df = pd.read_csv(path)
    return df

# Preprocessing data for model
def preprocess_data():
    pass

# Function of lost
def mse():
    pass

# Main function
def linear_regression():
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