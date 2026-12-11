
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score


FEATURES = [
    "tenure",
    "monthly_charges",
    "support_calls",
    "contract_type",
    "payment_delay",
    "usage"
]


def generate_incoming_data(n_samples=1000):

    X, y = __import__(
        "sklearn.datasets",
        fromlist=["make_classification"]
    ).make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=2,
        weights=[0.55, 0.45],
        random_state=99
    )

    df = pd.DataFrame(X, columns=FEATURES)

    df["tenure"] = np.clip((df["tenure"] + 3) * 12, 1, 72)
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
    df["usage"] = np.clip((df["usage"] + 3) * 20, 0, 100)

    df["churn"] = y

    # Simulate a change in incoming customer data.
    df["monthly_charges"] = np.clip(
        df["monthly_charges"] * 1.8, 10, 250
    )

    return df


def detect_drift(reference_data, incoming_data):

    drift_scores = {}

    for column in FEATURES:

        reference_mean = reference_data[column].mean()
        incoming_mean = incoming_data[column].mean()

        reference_std = reference_data[column].std()

        if reference_std == 0:
            score = 0.0
        else:
            score = abs(
                incoming_mean - reference_mean
            ) / reference_std

        drift_scores[column] = float(score)

    max_drift = max(drift_scores.values())

    return {
        "drift_detected": max_drift > 0.5,
        "max_drift_score": max_drift,
        "feature_scores": drift_scores
    }


def evaluate_incoming_data(model, incoming_data):

    X = incoming_data.drop(columns=["churn"])
    y = incoming_data["churn"]

    predictions = model.predict(X)

    score = f1_score(
        y,
        predictions,
        zero_division=0
    )

    return float(score)
