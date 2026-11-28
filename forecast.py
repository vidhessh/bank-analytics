"""Forecast monthly transaction volume.

Idea: forecast the volume PER OPEN ACCOUNT with a Linear Regression, then multiply
by the number of accounts. (Forecasting the raw total fails because it grows when
new accounts open, and that growth stopped in Dec 1997.)

Backtest: train on all usable months before the final calendar year, then predict
the 12 months in the final calendar year. With the shifted data this is train
2021-2024 and test 2025. Each month uses only earlier actual months.

Input:  monthly_data.csv  (from export_monthly.py)
Output: models/forecast_model.pkl, models/forecast_backtest.csv, models/forecast_result.json
Run:    python forecast.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

# ---------- 1. Load the data ----------
df = pd.read_csv("monthly_data.csv")
df["month"] = pd.to_datetime(df["month"])

# ---------- 2. Features (only past values) ----------
df["lag1"] = df["volume_per_account"].shift(1)    # last month
df["lag2"] = df["volume_per_account"].shift(2)    # 2 months ago
df["lag3"] = df["volume_per_account"].shift(3)    # 3 months ago
df["lag12"] = df["volume_per_account"].shift(12)  # same month last year
df["avg3"] = df["volume_per_account"].shift(1).rolling(3).mean()  # average of the last 3 months
df["month_no"] = df["month"].dt.month
features = ["lag1", "lag2", "lag3", "lag12", "avg3", "month_no"]

data = df.dropna().reset_index(drop=True)   # the first 12 months have no lag12
print(f"Usable months: {len(data)} ({data['month'].iloc[0]:%Y-%m} to {data['month'].iloc[-1]:%Y-%m})")

# ---------- 3. Train / test split by time ----------
test_year = int(df["month"].dt.year.max())
cutoff = pd.Timestamp(year=test_year, month=1, day=1)
train = data[data["month"] < cutoff]
test = data[data["month"] >= cutoff]
if train.empty or test.empty:
    raise ValueError("Not enough monthly history for a final-year backtest.")
print(f"Train: {len(train)} months (before {test_year}) | Test: {len(test)} months ({test_year})\n")

actual = test["volume"].values   # actual total volume in the held-out year


def show(name, per_account_pred):
    """Turn per-account predictions into total volume and print the errors."""
    total_pred = per_account_pred * test["accounts"].values
    mape = np.mean(np.abs((actual - total_pred) / actual)) * 100
    mae = np.mean(np.abs(actual - total_pred))
    print(f"{name:<20} MAPE {mape:5.1f}%   MAE Kc {mae / 1e6:5.1f} M")
    return total_pred, mape, mae


# ---------- 4. Linear regression (the model used in the app) ----------
lin_model = LinearRegression()
lin_model.fit(train[features], train["volume_per_account"])
lin_pred, lin_mape, lin_mae = show("Linear regression", lin_model.predict(test[features]))

# ---------- 5. Ridge ----------
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(train[features], train["volume_per_account"])
show("Ridge", ridge_model.predict(test[features]))

# ---------- 6. Random forest ----------
rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
rf_model.fit(train[features], train["volume_per_account"])
show("Random forest", rf_model.predict(test[features]))

# ---------- 7. Gradient boosting ----------
gb_model = GradientBoostingRegressor(random_state=42)
gb_model.fit(train[features], train["volume_per_account"])
show("Gradient boosting", gb_model.predict(test[features]))

# ---------- 8. Backtest table for the linear regression ----------
backtest = pd.DataFrame({
    "month": test["month"].dt.strftime("%Y-%m-%d").values,
    "actual": actual.round(0),
    "predicted": lin_pred.round(0),
})
backtest["error_pct"] = ((backtest["predicted"] - backtest["actual"]) / backtest["actual"] * 100).round(1)
print(f"\\nBacktest {test_year} (linear regression, total volume):")
print(backtest.to_string(index=False))

# ---------- 9. Final model: train on ALL months, forecast the next month ----------
final_model = LinearRegression()
final_model.fit(data[features], data["volume_per_account"])

vpa = df["volume_per_account"]   # the last known values
next_month = df["month"].iloc[-1] + pd.DateOffset(months=1)
next_row = pd.DataFrame([{
    "lag1": vpa.iloc[-1],
    "lag2": vpa.iloc[-2],
    "lag3": vpa.iloc[-3],
    "lag12": vpa.iloc[-12],
    "avg3": vpa.iloc[-3:].mean(),
    "month_no": next_month.month,
}])
accounts_next = int(df["accounts"].iloc[-1])   # assume no new accounts (all 4,500 are open)
forecast = final_model.predict(next_row[features])[0] * accounts_next

# likely range: +/- 1.96 x the typical error measured in the held-out-year backtest
rmse = np.sqrt(np.mean((actual - lin_pred) ** 2))
low, high = forecast - 1.96 * rmse, forecast + 1.96 * rmse
print(f"\nForecast for {next_month:%B %Y}: Kc {forecast / 1e6:.1f} M "
      f"(likely range Kc {low / 1e6:.1f} M to {high / 1e6:.1f} M)")

# ---------- 10. Save ----------
os.makedirs("models", exist_ok=True)
joblib.dump({"model": final_model, "features": features}, "models/forecast_model.pkl")
backtest.to_csv("models/forecast_backtest.csv", index=False)
result = {
    "forecast_month": next_month.strftime("%Y-%m-%d"),
    "forecast": round(float(forecast)),
    "low": round(float(low)),
    "high": round(float(high)),
    "accounts_assumed": accounts_next,
    "backtest_year": test_year,
    "train_start": train["month"].min().strftime("%Y-%m-%d"),
    "train_end": train["month"].max().strftime("%Y-%m-%d"),
    "backtest_mape_pct": round(float(lin_mape), 1),
    "backtest_mae": round(float(lin_mae)),
    "backtest_rmse": round(float(rmse)),
}
with open("models/forecast_result.json", "w") as f:
    json.dump(result, f, indent=2)
print("Saved models/forecast_model.pkl, forecast_backtest.csv and forecast_result.json")
