
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


MODEL_PATH = Path("models/random_forest_nids.joblib")


def load_detection_model():
    """Load the trained Random Forest model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Train the model first."
        )

    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    features = saved_data["features"]

    return model, features


def predict_traffic(data):
    """Classify network traffic as BENIGN or ATTACK."""

    model, features = load_detection_model()

    # Clean column names
    data = data.copy()
    data.columns = data.columns.str.strip()

    # Remove target column if it exists in the uploaded CSV
    if "Label" in data.columns:
        data = data.drop(columns=["Label"])

    # Check required features
    missing_columns = [
        column for column in features
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Keep the same feature order used during training
    X = data[features].copy()

    # Convert features to numeric values
    X = X.apply(pd.to_numeric, errors="coerce")

    # Check invalid values
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isnull().any().any():
        raise ValueError(
            "Uploaded data contains missing or invalid values. "
            "Please clean the CSV before prediction."
        )

    # Predict traffic
    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    attack_index = list(model.classes_).index(1)

    # Create results
    results = data.copy()

    results["Prediction"] = [
        "ATTACK" if prediction == 1 else "BENIGN"
        for prediction in predictions
    ]

    results["Attack_Probability"] = (
        probabilities[:, attack_index] * 100
    ).round(2)

    return results

