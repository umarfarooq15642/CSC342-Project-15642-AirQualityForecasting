"""Compare LSTM against a simple persistence forecasting baseline."""

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.preprocessing import load_and_prepare_data


data = load_and_prepare_data()
scalers = joblib.load("models/scalers.joblib")

feature_scaler = scalers["feature_scaler"]
target_scaler = scalers["target_scaler"]

results = []

for split in ["val", "test"]:

    X = data[f"X_{split}"]
    y_scaled = data[f"y_{split}"]

    # Actual target values in original measurement units.
    actual = target_scaler.inverse_transform(
        y_scaled.reshape(-1, 1)
    ).ravel()

    # The first feature is C6H6(GT).
    # Use its most recent historical observation.
    last_scaled = X[:, -1, 0]

    last_observed = (
        last_scaled * feature_scaler.scale_[0]
        + feature_scaler.mean_[0]
    )

    mae = mean_absolute_error(actual, last_observed)
    mse = mean_squared_error(actual, last_observed)
    rmse = np.sqrt(mse)

    results.append({
        "Dataset": split.upper(),
        "Method": "Persistence baseline",
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
    })

    print(f"\n{split.upper()} PERSISTENCE BASELINE")
    print(f"MAE:  {mae:.6f} µg/m³")
    print(f"MSE:  {mse:.6f} (µg/m³)²")
    print(f"RMSE: {rmse:.6f} µg/m³")


pd.DataFrame(results).to_csv(
    "results/persistence_baseline.csv",
    index=False,
)

print("\nSaved: results/persistence_baseline.csv")
