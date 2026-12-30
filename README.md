# Air Quality Forecasting Using LSTM

**Student:** UMAR FAROOQ  
**Student ID:** 15642  
**Degree:** BS Artificial Intelligence  
**Institution:** CUSIT Peshawar

## 1. Project Overview

This project develops a multivariate time-series forecasting model using Long Short-Term Memory (LSTM) neural networks to predict benzene concentration one hour ahead from historical air-quality measurements.

The project uses the UCI Air Quality dataset to investigate whether historical pollutant sensor readings and environmental measurements can help forecast the next hourly benzene concentration.

- **Target variable:** `C6H6(GT)` — Benzene concentration
- **Target unit:** µg/m³
- **Forecast horizon:** One hour ahead
- **Historical lookback:** Previous 24 hours
- **Model type:** Multivariate LSTM

This project forecasts benzene concentration, not the Air Quality Index (AQI).

## 2. Dataset

**Dataset:** UCI Air Quality Dataset  
**Source:** https://archive.ics.uci.edu/dataset/360/air+quality

The dataset contains hourly air-quality measurements collected from an urban monitoring station.

- Start date: 10 March 2004
- End date: 4 April 2005
- Original CSV rows: 9,471
- Timestamped observations: 9,357
- Valid complete observations for selected features: 8,991

### Selected Features

1. `C6H6(GT)` — Benzene concentration
2. `PT08.S1(CO)` — Carbon monoxide sensor response
3. `PT08.S2(NMHC)` — Non-methane hydrocarbons sensor response
4. `PT08.S3(NOx)` — Nitrogen oxides sensor response
5. `PT08.S4(NO2)` — Nitrogen dioxide sensor response
6. `PT08.S5(O3)` — Ozone sensor response
7. `T` — Temperature
8. `RH` — Relative humidity
9. `AH` — Absolute humidity

`NMHC(GT)` was excluded because approximately 90% of its observations are missing or invalid.

## 3. Data Preprocessing

The preprocessing pipeline performs the following operations:

1. Loads the original semicolon-separated CSV using comma decimal notation.
2. Removes completely empty columns and rows without valid timestamps.
3. Combines date and time into a datetime index.
4. Sorts observations chronologically.
5. Replaces the dataset's `-200` missing-value marker with NaN.
6. Selects the nine input features.
7. Uses complete valid observations for sequence construction.
8. Splits the data chronologically into training, validation, and testing sets.
9. Fits feature and target StandardScaler objects using training-period observations only.
10. Constructs sliding-window sequences using the previous 24 hours to predict the next hour.

### Data Split

| Partition | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The data is not randomly shuffled during splitting. This preserves chronological order and helps prevent future observations from leaking into model training.

### Sequence Dimensions

| Dataset | Number of sequences | Input shape |
|---|---:|---|
| Training | 6,160 | (6160, 24, 9) |
| Validation | 1,167 | (1167, 24, 9) |
| Testing | 1,279 | (1279, 24, 9) |

Each sequence contains 24 hourly observations and nine features.

## 4. LSTM Model Development

Two LSTM configurations were trained and compared.

### Model Architecture

Input Layer → LSTM Layer → Dropout Layer (where configured) → Dense Output Layer

The output layer predicts one scaled benzene concentration value, which is converted back into the original unit using the training-fitted target scaler.

### Model Configurations

| Parameter | CONFIG_A | CONFIG_B |
|---|---:|---:|
| LSTM units | 32 | 64 |
| Dropout | 0.0 | 0.2 |
| Learning rate | 0.001 | 0.001 |
| Trainable parameters | 5,409 | 19,009 |

### Training Settings

- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Additional metric: Mean Absolute Error (MAE)
- Maximum epochs: 50
- Batch size: 32
- Random seed: 42
- Training shuffle: Disabled
- Early stopping: Patience of 8 epochs
- Learning-rate reduction: Factor 0.5, patience 4

Early stopping restores the weights from the best validation-loss epoch.

## 5. Validation Results

Both configurations were evaluated on the validation dataset. Predictions were converted back to the original measurement scale before calculating evaluation metrics.

| Metric | CONFIG_A | CONFIG_B |
|---|---:|---:|
| MAE (µg/m³) | 2.157953 | 2.203192 |
| MSE ((µg/m³)²) | 9.680617 | 10.138155 |
| RMSE (µg/m³) | 3.111369 | 3.184047 |

CONFIG_A achieved lower validation MAE, MSE, and RMSE. Therefore, CONFIG_A was selected for final testing.

## 6. Final Test Results

The selected CONFIG_A model was evaluated on the held-out test dataset.

- **Number of test sequences:** 1,279

| Metric | CONFIG_A Test Result |
|---|---:|
| MAE | 2.102770 µg/m³ |
| MSE | 9.402920 (µg/m³)² |
| RMSE | 3.066418 µg/m³ |

The test set was reserved for final evaluation after model selection using validation results.

### Persistence Baseline Comparison

A persistence baseline predicts that the next-hour benzene concentration will equal the most recently observed concentration.

| Dataset | Model | MAE | MSE | RMSE |
|---|---|---:|---:|---:|
| Validation | LSTM CONFIG_A | 2.157953 | 9.680617 | 3.111369 |
| Validation | Persistence | 2.321251 | 13.125031 | 3.622848 |
| Testing | LSTM CONFIG_A | 2.102770 | 9.402920 | 3.066418 |
| Testing | Persistence | 2.298749 | 13.924558 | 3.731562 |

The selected LSTM model achieved lower errors than the persistence baseline on both validation and test datasets.

## 7. Results and Visualizations

Generated visualizations and result files are stored in the `results/` directory.

| File | Description |
|---|---|
| `actual_vs_predicted_test.png` | Actual versus predicted values across the test dataset |
| `actual_vs_predicted_sample.png` | Actual versus predicted values for a sample of test observations |
| `training_validation_loss.png` | Training and validation loss curves |
| `test_predictions.csv` | Actual and predicted test observations |
| `final_test_metrics.csv` | Final test evaluation metrics |
| `validation_comparison.csv` | Comparison of the two LSTM configurations |
| `persistence_baseline.csv` | Persistence baseline evaluation |
| `training_summary.json` | Training configuration and summary |

## 8. Limitations

The results should be interpreted with the following limitations:

1. The dataset covers a historical period from 2004 to 2005 and may not represent current air-quality conditions.
2. The forecasting horizon is limited to one hour ahead.
3. The model can struggle with sudden changes and extreme concentration peaks.
4. The average prediction bias on the test set is approximately +0.8719 µg/m³, indicating some overprediction.
5. The model produced a minimum predicted value of approximately -1.121 µg/m³, which is physically invalid for a concentration measurement.
6. The project has not been connected to live sensors or a real-time monitoring system.

The model is an academic forecasting experiment, not a validated public-health or operational air-quality monitoring system.

## 9. Project Structure

```text
Project/
├── dataset/original/
├── models/
├── notebooks/
├── results/
├── src/
├── requirements.txt
└── README.md
```

## 10. Installation

1. Clone or download this project.
2. Create and activate a Python virtual environment.
3. Install the required packages:

```bash
python -m pip install -r requirements.txt
```

For Ubuntu, the virtual environment can be created with:

```bash
python3 -m venv airquality_env
source airquality_env/bin/activate
```

## 11. Running the Project

Run the following commands from the project root after activating the virtual environment:

```bash
python -m src.train
python -m src.evaluate_validation
python -m src.evaluate_baseline
python -m src.evaluate_test
python -m src.plot_training_history
```

The training command trains both LSTM configurations. The evaluation commands compare the models, evaluate the persistence baseline, and test the selected model. The plotting command generates the training and validation loss visualization.

## 12. Academic Purpose

This project was developed as an undergraduate academic project for the BS Artificial Intelligence program. It demonstrates time-series preprocessing, sliding-window sequence generation, LSTM model development, chronological evaluation, and performance comparison.
