"""Preprocessing pipeline for multivariate air-quality forecasting."""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


FEATURES = [
    "C6H6(GT)",
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]

TARGET = "C6H6(GT)"


def load_and_prepare_data(
    csv_path="dataset/original/AirQualityUCI.csv",
    lookback=24,
    train_ratio=0.70,
    validation_ratio=0.15,
):
    """Load data, split chronologically, scale and create valid sequences."""

    if lookback < 1:
        raise ValueError("lookback must be at least 1.")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError("Training and validation ratios must sum to less than 1.")

    # Load original data.
    df = pd.read_csv(csv_path, sep=";", decimal=",")

    # Remove completely empty columns and rows without timestamps.
    df = df.dropna(axis=1, how="all")
    df = df.dropna(subset=["Date", "Time"]).copy()

    # Parse and order timestamps.
    df["Datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H.%M.%S",
        errors="coerce",
    )

    df = df.dropna(subset=["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    # Convert the dataset's missing-value marker into NaN.
    df[FEATURES] = df[FEATURES].replace(-200, np.nan)

    # A complete row must contain all nine features.
    values = df[FEATURES].to_numpy(dtype=np.float64)
    valid_rows = np.isfinite(values).all(axis=1)

    n = len(df)
    train_end = int(n * train_ratio)
    validation_end = int(n * (train_ratio + validation_ratio))

    # Fit scalers using training observations only.
    training_values = values[:train_end]
    training_valid = np.isfinite(training_values).all(axis=1)

    if training_valid.sum() == 0:
        raise ValueError("No complete training observations available.")

    feature_scaler = StandardScaler()
    feature_scaler.fit(training_values[training_valid])

    target_scaler = StandardScaler()
    target_training = values[:train_end, FEATURES.index(TARGET)]
    target_training = target_training[np.isfinite(target_training)]

    target_scaler.fit(target_training.reshape(-1, 1))

    # Scale only complete rows; missing rows remain NaN.
    scaled_features = np.full(values.shape, np.nan, dtype=np.float64)
    scaled_features[valid_rows] = feature_scaler.transform(
        values[valid_rows]
    )

    scaled_target = np.full(n, np.nan, dtype=np.float64)
    target_values = values[:, FEATURES.index(TARGET)]
    target_valid = np.isfinite(target_values)

    scaled_target[target_valid] = target_scaler.transform(
        target_values[target_valid].reshape(-1, 1)
    ).ravel()

    def create_sequences(start, end):
        """Create sequences whose target belongs to [start, end)."""

        X, y, timestamps = [], [], []

        first_target = max(lookback, start)

        for target_idx in range(first_target, end):
            start_idx = target_idx - lookback

            # Require all historical input rows and the target to be valid.
            if not valid_rows[start_idx:target_idx + 1].all():
                continue

            X.append(scaled_features[start_idx:target_idx])
            y.append(scaled_target[target_idx])
            timestamps.append(df["Datetime"].iloc[target_idx])

        if not X:
            return (
                np.empty((0, lookback, len(FEATURES))),
                np.empty((0,)),
                pd.DatetimeIndex([]),
            )

        return (
            np.asarray(X, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
            pd.DatetimeIndex(timestamps),
        )

    X_train, y_train, train_times = create_sequences(0, train_end)

    X_val, y_val, val_times = create_sequences(
        train_end, validation_end
    )

    X_test, y_test, test_times = create_sequences(
        validation_end, n
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_times": train_times,
        "val_times": val_times,
        "test_times": test_times,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "feature_names": FEATURES.copy(),
        "target_name": TARGET,
        "lookback": lookback,
        "train_end": train_end,
        "validation_end": validation_end,
        "total_rows": n,
        "valid_rows": int(valid_rows.sum()),
    }
