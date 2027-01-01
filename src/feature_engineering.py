import pandas as pd
import numpy as np

INPUT_FILE = "data/processed/monthly_sales.csv"
OUTPUT_FILE = "data/processed/monthly_features.csv"

df = pd.read_csv(INPUT_FILE)

df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

df["Year"] = df["Month"].dt.year
df["Month_Number"] = df["Month"].dt.month
df["Quarter"] = df["Month"].dt.quarter
df["Trend"] = np.arange(1, len(df) + 1)

df["Month_Sin"] = np.sin(2 * np.pi * df["Month_Number"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month_Number"] / 12)

df["Lag_1"] = df["Net_Sales"].shift(1)
df["Lag_12"] = df["Net_Sales"].shift(12)
df["Rolling_Mean_3"] = df["Net_Sales"].shift(1).rolling(window=3).mean()

df.to_csv(OUTPUT_FILE, index=False)

print("Feature engineering completed successfully!")
print("Dataset shape:", df.shape)
print("Saved:", OUTPUT_FILE)
