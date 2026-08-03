
import pandas as pd
import seaborn as sb
from sklearn.inspection import permutation_importance

path = '../../../datasets/Student_Performance.csv'

# Get dataset in raw form datasets folder
def get_dataset():
    df = pd.read_csv(path)
    return df


# Get coef
def get_base_coef(df, model):
    print('\n-- Get Base Coefficient --\n')
    X_feature = df.drop(columns=["Performance Index"]).columns

    coef_df = pd.DataFrame({
        "feature": X_feature,
        "coefficient": model.coef_.flatten()
    }).sort_values(by="coefficient", key=abs, ascending=False)

    print(coef_df)


# Get permutation
def get_permutation_coef(df, X_val_scaled, y_val, model):
    print('\n-- Get Permutation Coefficient --\n')

    X = df.drop(columns=["Performance Index"]).columns

    result = permutation_importance(
        model, 
        X_val_scaled, 
        y_val, 
        n_repeats=10, 
        random_state=42, 
        scoring='r2'
    )

    importance_df = pd.DataFrame({
        "feature": X,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values(
        by="importance_mean", 
        ascending=False
    )

    print(importance_df)