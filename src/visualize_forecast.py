import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

history_path = BASE_DIR / "data" / "processed" / "forecast_monthly.csv"
forecast_path = BASE_DIR / "outputs" / "future_sales_forecast.csv"
figure_dir = BASE_DIR / "outputs" / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

history = pd.read_csv(history_path)
forecast = pd.read_csv(forecast_path)

history["Month"] = pd.to_datetime(history["Month"])
forecast["Month"] = pd.to_datetime(forecast["Month"])

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    history["Month"],
    history["Net_Sales"],
    marker="o",
    label="Historical Actual Sales"
)

ax.plot(
    forecast["Month"],
    forecast["Predicted_Net_Sales"],
    marker="o",
    linestyle="--",
    label="Future Forecast"
)

ax.axvline(
    forecast["Month"].iloc[0],
    linestyle=":",
    alpha=0.7,
    label="Forecast Starts"
)

ax.set_title("Historical Sales and 6-Month Forecast", fontsize=15)
ax.set_xlabel("Month")
ax.set_ylabel("Net Sales")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.tick_params(axis="x", rotation=35)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

output_path = figure_dir / "future_sales_forecast.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Future forecast graph created successfully!")
print("Saved:", output_path)
