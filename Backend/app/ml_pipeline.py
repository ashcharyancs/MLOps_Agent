
import os
import joblib
import mlflow
import mlflow.sklearn

import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")


def generate_data(n_samples=5000, random_state=42):

    X, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=2,
        weights=[0.75, 0.25],
        random_state=random_state
    )

    columns = [
        "tenure",
        "monthly_charges",
        "support_calls",
        "contract_type",
        "payment_delay",
        "usage"
    ]

    df = pd.DataFrame(X, columns=columns)

    # Convert synthetic features into interpretable ranges.
    df["tenure"] = np.clip(
        (df["tenure"] + 3) * 12, 1, 72
    )

    df["monthly_charges"] = np.clip(
        (df["monthly_charges"] + 3) * 25, 10, 150
    )

    df["support_calls"] = np.clip(
        (df["support_calls"] + 3) * 2, 0, 15
    )

    df["contract_type"] = np.clip(
        (df["contract_type"] + 3) / 6, 0, 1
    )

    df["payment_delay"] = np.clip(
        (df["payment_delay"] + 3) * 5, 0, 30
    )

    df["usage"] = np.clip(
        (df["usage"] + 3) * 20, 0, 100
    )

    df["churn"] = y

    return df


def validate_data(df):

    required_columns = [
        "tenure",
        "monthly_charges",
        "support_calls",
        "contract_type",
        "payment_delay",
        "usage",
        "churn"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values")

    if df.empty:
        raise ValueError("Dataset is empty")

    return True


def train_model(df):

    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        )
    }

    joblib.dump(model, MODEL_PATH)

    # Record the experiment in MLflow.
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Churn Baseline")

    with mlflow.start_run():
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("training_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model,
            artifact_path="churn_model"
        )

    return model, metrics, X_test, y_test

