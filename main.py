"""
Filename: main.py
Author: Thomas Medina
Date: 2024-12-5
Description: Machine Learning Models for Cardiovascular Disease Prediction
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def load_data():
    path = "csv/cardio.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(f"The file at {path} does not exist.")
    df = pd.read_csv(path)
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Loaded data is not a pandas DataFrame.")
    return df

#returns sets split by medical and lifestyle features and combined, along with the target variable
def get_feature_sets(df):
    medical_features = [
        "age", "gender", "height", "weight",
        "ap_hi", "ap_lo", "cholesterol", "gluc",
        "bmi",
    ]

    lifestyle_features = [
        "smoke", "alco", "active"
    ]

    target = "cardio"

    X_medical = df[medical_features].values
    X_lifestyle = df[lifestyle_features].values
    X_combined = df[medical_features + lifestyle_features].values
    y = df[target].values

    if not (isinstance(X_medical, np.ndarray) and isinstance(X_lifestyle, np.ndarray) and isinstance(X_combined, np.ndarray) and isinstance(y, np.ndarray)):
        raise ValueError("One of the feature sets or target variable is not a numpy array.")

    return X_medical, X_lifestyle, X_combined, y

#returns train and test sets
def split(X, y, train_size=0.8, random_state=42):
    rng = np.random.RandomState(random_state)

    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    rng.shuffle(idx_0)
    rng.shuffle(idx_1)

    split_0 = int(len(idx_0) * train_size)
    split_1 = int(len(idx_1) * train_size)

    train_idx = np.concatenate([idx_0[:split_0], idx_1[:split_1]])
    test_idx  = np.concatenate([idx_0[split_0:], idx_1[split_1:]])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    X_trn = X[train_idx]
    X_tst = X[test_idx]
    y_trn = y[train_idx]
    y_tst = y[test_idx]

    return X_trn, X_tst, y_trn, y_tst

#fits and predicts using the model, returns evaluation metrics
def eval_model(name, model, X, y):
    if model == "KNN":
        model = KNeighborsClassifier(n_neighbors=7)
    else:
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear"
        )

    X_trn, X_tst, y_trn, y_tst = split(X, y)

    scaler = StandardScaler()
    X_trn = scaler.fit_transform(X_trn)
    X_tst = scaler.transform(X_tst)

    model.fit(X_trn, y_trn)
    y_hat = model.predict(X_tst)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_tst)[:, 1]
        auc = roc_auc_score(y_tst, y_prob)
    else:
        auc = np.nan

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_tst, y_hat),
        "Precision": precision_score(y_tst, y_hat),
        "Recall": recall_score(y_tst, y_hat),
        "F1": f1_score(y_tst, y_hat),
        "ROC_AUC": auc,
        "Confusion Matrix": confusion_matrix(y_tst, y_hat)
    }

    return results

def basic_analysis(df):
    X_medical, X_lifestyle, X_combined, y = get_feature_sets(df)

    print(f"Medical Features Shape: {X_medical.shape}")
    print(f"Lifestyle Features Shape: {X_lifestyle.shape}")
    print(f"Combined Features Shape: {X_combined.shape}")
    print(f"Target Variable Shape: {y.shape}")

    logistic_model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear"
    )
    knn_model = KNeighborsClassifier(n_neighbors=7, weights='distance')

    # Evaluate sets with logistic regression

    logistic_results_medical = eval_model("Logistic Regression (Medical)", logistic_model, X_medical, y)
    logistic_results_lifestyle = eval_model("Logistic Regression (Lifestyle)", logistic_model, X_lifestyle, y)
    logistic_results_combined = eval_model("Logistic Regression (Combined)", logistic_model, X_combined, y)

    # Evaluate sets with K-NN
    knn_results_medical = eval_model("K-NN (Medical)", knn_model, X_medical, y)
    knn_results_lifestyle = eval_model("K-NN (Lifestyle)", knn_model, X_lifestyle, y)
    knn_results_combined = eval_model("K-NN (Combined)", knn_model, X_combined, y)

    all_results = [
        logistic_results_medical,
        logistic_results_lifestyle,
        logistic_results_combined,
        knn_results_medical,
        knn_results_lifestyle,
        knn_results_combined
    ]

    for r in all_results:
        print("\n==============================")
        print("Model:", r["Model"])
        print("Accuracy:", round(r["Accuracy"], 4))
        print("Precision:", round(r["Precision"], 4))
        print("Recall:", round(r["Recall"], 4))
        print("F1:", round(r["F1"], 4))
        print("ROC AUC:", round(r["ROC_AUC"], 4))
        print("Confusion Matrix:\n", r["Confusion Matrix"])

def age_stratified_analysis(df):
    age_groups = ['<50', '50-60', '60+']
    df['age_group'] = pd.cut(df['age'], bins=[0, 50, 60, 100], labels=age_groups)

    all_results = {}

    for group in age_groups:
        print(f"\nAge Group: {group}")
        group_df = df[df['age_group'] == group]
        
        X_medical, X_lifestyle, X_combined, y = get_feature_sets(group_df)

        logistic_results_medical = eval_model(f"Logistic Regression (Medical) - Age {group}", "Logistic", X_medical, y)
        logistic_results_lifestyle = eval_model(f"Logistic Regression (Lifestyle) - Age {group}", "Logistic", X_lifestyle, y)
        logistic_results_combined = eval_model(f"Logistic Regression (Combined) - Age {group}", "Logistic", X_combined, y)

        all_results[group] = [
            logistic_results_medical,
            logistic_results_lifestyle,
            logistic_results_combined,
        ]
    
        for r in all_results[group]:
            print("\n==============================")
            print("Model:", r["Model"])
            print("Accuracy:", round(r["Accuracy"], 4))
            print("Precision:", round(r["Precision"], 4))
            print("Recall:", round(r["Recall"], 4))
            print("F1:", round(r["F1"], 4))
            print("ROC AUC:", round(r["ROC_AUC"], 4))
            print("Confusion Matrix:\n", r["Confusion Matrix"])


def main():
    df = load_data()

    # Data Preprocessing
    df = df.drop(columns=['id'])
    df['age'] = (df['age'] / 365.25).astype(int)

    # Basic Analysis
    print("=== Basic Analysis ===")
    basic_analysis(df)

    # Age-based Analysis
    print("\n\n=== Age-Stratified Analysis ===")
    age_stratified_analysis(df)

if __name__ == "__main__":
    main()