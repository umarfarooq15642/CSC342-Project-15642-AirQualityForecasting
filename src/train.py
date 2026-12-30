"""Train and save two multivariate LSTM configurations."""

import json
import os

import joblib
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from src.preprocessing import load_and_prepare_data


# Reproducibility
SEED = 42
tf.keras.utils.set_random_seed(SEED)

# Project directories
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load preprocessed sequences
data = load_and_prepare_data()

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

# Save training-only fitted scalers and feature information.
joblib.dump(
    {
        "feature_scaler": data["feature_scaler"],
        "target_scaler": data["target_scaler"],
        "feature_names": data["feature_names"],
        "target_name": data["target_name"],
        "lookback": data["lookback"],
    },
    "models/scalers.joblib",
)

# Two configurations for a fair comparison.
CONFIGURATIONS = {
    "config_a": {
        "units": 32,
        "dropout": 0.0,
        "learning_rate": 0.001,
    },
    "config_b": {
        "units": 64,
        "dropout": 0.2,
        "learning_rate": 0.001,
    },
}


def build_model(units, dropout, learning_rate):
    """Build a single-layer LSTM forecasting model."""

    model = Sequential([
        Input(shape=(data["lookback"], len(data["feature_names"]))),
        LSTM(units=units),
        Dropout(rate=dropout),
        Dense(1),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="mse",
        metrics=["mae"],
    )

    return model


all_results = {}

for config_name, config in CONFIGURATIONS.items():

    print("\n" + "=" * 60)
    print(f"TRAINING {config_name.upper()}")
    print("=" * 60)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    model = build_model(**config)

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=0.00001,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        shuffle=False,
        callbacks=callbacks,
        verbose=1,
    )

    # Save the trained model.
    model_path = f"models/lstm_{config_name}.keras"
    model.save(model_path)

    # Save training history for plots and comparison.
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(
        f"results/history_{config_name}.csv",
        index=False,
    )

    best_epoch = int(history_df["val_loss"].idxmin()) + 1
    best_val_loss = float(history_df["val_loss"].min())
    best_val_mae = float(history_df["val_mae"].min())

    all_results[config_name] = {
        "configuration": config,
        "epochs_completed": len(history_df),
        "best_epoch": best_epoch,
        "best_validation_loss_scaled": best_val_loss,
        "best_validation_mae_scaled": best_val_mae,
        "model_path": model_path,
    }

    print(f"\n{config_name.upper()} TRAINING COMPLETED")
    print("Epochs completed:", len(history_df))
    print("Best epoch:", best_epoch)
    print("Best validation loss (scaled):", best_val_loss)
    print("Best validation MAE (scaled):", best_val_mae)
    print("Saved model:", model_path)


# Save experiment details.
with open("results/training_summary.json", "w") as file:
    json.dump(all_results, file, indent=4)

print("\n" + "=" * 60)
print("BOTH LSTM CONFIGURATIONS COMPLETED")
print("=" * 60)
print("Training summary: results/training_summary.json")
print("Scaler file: models/scalers.joblib")
