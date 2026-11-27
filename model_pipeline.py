"""Fonctions modulaires du pipeline ML."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
DROP_COLS = ["RowNumber", "CustomerId", "Surname"]


def prepare_data(path="Churn_Modelling.csv", test_size=0.2, seed=42):
    """Charge et prétraite les données, retourne X_train, X_test, y_train, y_test."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col])
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def train_model(X_train, y_train):
    """Entraîne un RandomForest."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et retourne l'accuracy."""
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))
    return acc


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)
