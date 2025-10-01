# forecasting_eval_fixed_v2.py
import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
import sys

# ---------- CONFIG ----------
FILE_PATH = "data/simulated_medical_store_data_updated.csv"  # change if needed
HORIZON = 30
MA_WINDOW = 7
DATE_COL = None
SALES_COL = None
PLOT = True
# ----------------------------

# Load data
df = pd.read_csv(FILE_PATH)
print("Columns in CSV:", df.columns.tolist())

# Auto-detect date/sales columns
if DATE_COL is None:
    date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
    DATE_COL = date_cols[0] if date_cols else None

if SALES_COL is None:
    sales_cols = [c for c in df.columns if "sale" in c.lower() or "amount" in c.lower() or "qty" in c.lower() or "price" in c.lower()]
    SALES_COL = sales_cols[0] if sales_cols else None

if DATE_COL is None or SALES_COL is None:
    raise ValueError("Cannot detect date or sales columns. Set DATE_COL and SALES_COL manually.")

print(f"Using date column: {DATE_COL}, sales column: {SALES_COL}")

# Prepare data
df = df[[DATE_COL, SALES_COL]].rename(columns={DATE_COL: "ds", SALES_COL: "y"})
df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
df["y"] = pd.to_numeric(df["y"], errors="coerce")
df = df.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)

# Train/test split
if len(df) <= HORIZON:
    raise ValueError(f"Dataset too small ({len(df)} rows) for horizon={HORIZON}.")

train = df.iloc[:-HORIZON].copy()
test  = df.iloc[-HORIZON:].copy()

# Baseline forecasts
naive_pred = np.repeat(train["y"].iloc[-1], HORIZON)
ma_pred = np.repeat(train["y"].iloc[-MA_WINDOW:].mean(), HORIZON)

# Prophet model
model = Prophet(yearly_seasonality=True, daily_seasonality=True)
model.fit(train)
forecast = model.predict(test)
prophet_pred = forecast["yhat"].values

# Metrics function
def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = ~np.isnan(y_true)
    y_true, y_pred = y_true[mask], y_pred[mask]
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    eps = np.finfo(float).eps
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100
    return mae, rmse, mape

# Compute metrics
y_true = test["y"].values
naive_metrics = compute_metrics(y_true, naive_pred)
ma_metrics = compute_metrics(y_true, ma_pred)
prophet_metrics = compute_metrics(y_true, prophet_pred)

# Print results
print("\n--- Forecasting Results ---")
print("Model       MAE      RMSE     MAPE(%)")
print(f"Naive    : {naive_metrics[0]:8.3f} {naive_metrics[1]:8.3f} {naive_metrics[2]:8.2f}")
print(f"MA       : {ma_metrics[0]:8.3f} {ma_metrics[1]:8.3f} {ma_metrics[2]:8.2f}")
print(f"Prophet  : {prophet_metrics[0]:8.3f} {prophet_metrics[1]:8.3f} {prophet_metrics[2]:8.2f}")

# Plot
if PLOT:
    plt.figure(figsize=(10,4))
    plt.plot(train["ds"].values[-(MA_WINDOW*4):], train["y"].values[-(MA_WINDOW*4):], label="Train (recent)")
    plt.plot(test["ds"].values, y_true, 'o', label="Actual")
    plt.plot(test["ds"].values, prophet_pred, 'x', label="Prophet")
    plt.plot(test["ds"].values, naive_pred, '--', label="Naive")
    plt.plot(test["ds"].values, ma_pred, ':', label=f"MA (window={MA_WINDOW})")
    plt.xticks(rotation=25)
    plt.legend()
    plt.tight_layout()
    plt.show()
