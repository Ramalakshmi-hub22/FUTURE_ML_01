import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "sales_forecast_model.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "forecast_monthly.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "future_sales_forecast.csv"

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)
df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

future_dates = pd.date_range(
    start=df["Month"].max() + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

future = pd.DataFrame({"Month": future_dates})

future["Year"] = future["Month"].dt.year
future["Month_Number"] = future["Month"].dt.month
future["Quarter"] = future["Month"].dt.quarter
future["Trend"] = np.arange(len(df) + 1, len(df) + 7)

future["Month_Sin"] = np.sin(
    2 * np.pi * future["Month_Number"] / 12
)
future["Month_Cos"] = np.cos(
    2 * np.pi * future["Month_Number"] / 12
)

features = [
    "Year",
    "Month_Number",
    "Quarter",
    "Trend",
    "Month_Sin",
    "Month_Cos"
]

future["Predicted_Net_Sales"] = model.predict(future[features])
future["Predicted_Net_Sales"] = future["Predicted_Net_Sales"].round(2)

future[["Month", "Predicted_Net_Sales"]].to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nFUTURE SALES FORECAST COMPLETED")
print("--------------------------------")
print(future[["Month", "Predicted_Net_Sales"]].to_string(index=False))
print("\nSaved:", OUTPUT_PATH)
