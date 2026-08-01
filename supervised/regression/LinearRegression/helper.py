
import pandas as pd


path = '../../../datasets/Student_Performance.csv'

# Get dataset in raw form datasets folder
def get_dataset():
    df = pd.read_csv(path)
    return df

# Get