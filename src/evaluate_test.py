"""Final evaluation of the validation-selected LSTM on test data."""

import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

from src.preprocessing import load_and_prepare_data


os.makedirs("results", exist_ok=True)

# Recreate the exact preprocessing pipeline.
data = load_and_prepare_data()

# Load the model selected using validation performance.
model = load_model("models/lstm_config_a.keras")

scalers = joblib.load("models/scalers.joblib")
target_scaler = scalers["target_scaler"]

# Predict the test set.
predictions_scaled = model.predict(
    data["X_test"],
    verbose=0,
).reshape(-1, 1)

# Convert predictions and actual values to original units.
y_pred = target_scaler.inverse_transform(
    predictions_scaled
).ravel()

y_true = target_scaler.inverse_transform(
    data["y_test"].reshape(-1, 1)
).ravel()

# Calculate final test metrics.
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)

print("\n========== FINAL TEST RESULTS ==========")
print("Selected model: CONFIG_A")
print("Test sequences:", len(y_true))
print(f"MAE:  {mae:.6f} µg/m³")
print(f"MSE:  {mse:.6f} (µg/m³)²")
print(f"RMSE: {rmse:.6f} µg/m³")

# Save actual and predicted values.
predictions_df = pd.DataFrame({
    "Datetime": data["test_times"],
    "Actual_C6H6": y_true,
    "Predicted_C6H6": y_pred,
})

predictions_df.to_csv(
    "results/test_predictions.csv",
    index=False,
)

# Save final metrics.
metrics_df = pd.DataFrame([{
    "Selected_Model": "CONFIG_A",
    "Test_Sequences": len(y_true),
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
}])

metrics_df.to_csv(
    "results/final_test_metrics.csv",
    index=False,
)

# Plot actual vs predicted measurements over time.
plt.figure(figsize=(15, 6))

plt.plot(
    data["test_times"],
    y_true,
    label="Actual C6H6",
    linewidth=1.2,
)

plt.plot(
    data["test_times"],
    y_pred,
    label="Predicted C6H6",
    linewidth=1.2,
    alpha=0.85,
)

plt.title("Actual vs Predicted Benzene Concentration — Test Set")
plt.xlabel("Date")
plt.ylabel("C6H6 Concentration (µg/m³)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "results/actual_vs_predicted_test.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# Plot a focused sample for easier visual inspection.
sample_size = min(200, len(y_true))

plt.figure(figsize=(15, 6))

plt.plot(
    range(sample_size),
    y_true[:sample_size],
    label="Actual C6H6",
    marker=".",
    linewidth=1.2,
)

plt.plot(
    range(sample_size),
    y_pred[:sample_size],
    label="Predicted C6H6",
    marker=".",
    linewidth=1.2,
)

plt.title("Actual vs Predicted Benzene — First 200 Test Samples")
plt.xlabel("Test sample")
plt.ylabel("C6H6 Concentration (µg/m³)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "results/actual_vs_predicted_sample.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("\n========== SAVED FILES ==========")
print("results/test_predictions.csv")
print("results/final_test_metrics.csv")
print("results/actual_vs_predicted_test.png")
print("results/actual_vs_predicted_sample.png")

print("\nFINAL TEST EVALUATION COMPLETED.")
