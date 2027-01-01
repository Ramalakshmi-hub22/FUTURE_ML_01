import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "forecast_monthly.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

features = [
    "Year",
    "Month_Number",
    "Quarter",
    "Trend",
    "Month_Sin",
    "Month_Cos"
]
target = "Net_Sales"

X = df[features]
y = df[target]

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

results = pd.DataFrame({
    "Month": df["Month"].iloc[split_index:].values,
    "Actual_Net_Sales": y_test.values,
    "Predicted_Net_Sales": predictions
})

results.to_csv(OUTPUT_DIR / "model_evaluation.csv", index=False)
joblib.dump(model, MODEL_DIR / "sales_forecast_model.pkl")

print("\nMODEL TRAINING COMPLETED")
print("------------------------")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")
print("\nTest predictions:")
print(results.to_string(index=False))
print("\nSaved: outputs/model_evaluation.csv")
print("Saved: models/sales_forecast_model.pkl")
