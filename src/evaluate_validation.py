"""Compare saved LSTM models using validation data only."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

from src.preprocessing import load_and_prepare_data


os.makedirs("results", exist_ok=True)

data = load_and_prepare_data()
scalers = joblib.load("models/scalers.joblib")

target_scaler = scalers["target_scaler"]

y_true = target_scaler.inverse_transform(
    data["y_val"].reshape(-1, 1)
).ravel()

results = []

for config_name in ["config_a", "config_b"]:

    print(f"\nEvaluating {config_name.upper()} on validation data...")

    model = load_model(f"models/lstm_{config_name}.keras")

    predictions_scaled = model.predict(
        data["X_val"],
        verbose=0,
    ).reshape(-1, 1)

    y_pred = target_scaler.inverse_transform(
        predictions_scaled
    ).ravel()

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    results.append({
        "Configuration": config_name.upper(),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
    })

    pd.DataFrame({
        "Datetime": data["val_times"],
        "Actual_C6H6": y_true,
        "Predicted_C6H6": y_pred,
    }).to_csv(
        f"results/validation_predictions_{config_name}.csv",
        index=False,
    )

    print(f"MAE:  {mae:.6f} µg/m³")
    print(f"MSE:  {mse:.6f} (µg/m³)²")
    print(f"RMSE: {rmse:.6f} µg/m³")


comparison = pd.DataFrame(results)

comparison.to_csv(
    "results/validation_comparison.csv",
    index=False,
)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

winner = comparison.loc[comparison["RMSE"].idxmin(), "Configuration"]

print("\nLower validation RMSE:", winner)
print("Comparison saved to results/validation_comparison.csv")
print("\nThe test set has NOT been evaluated.")
