import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "model_evaluation.csv"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["Month"] = pd.to_datetime(df["Month"])

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    df["Month"],
    df["Actual_Net_Sales"],
    marker="o",
    linewidth=2,
    label="Actual Sales"
)

ax.plot(
    df["Month"],
    df["Predicted_Net_Sales"],
    marker="o",
    linestyle="--",
    linewidth=2,
    label="Predicted Sales"
)

ax.set_title("Actual vs Predicted Monthly Sales", fontsize=15)
ax.set_xlabel("Month")
ax.set_ylabel("Net Sales")

ax.set_xticks(df["Month"])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

plt.xticks(rotation=30, ha="right")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

output_path = FIGURE_DIR / "actual_vs_predicted.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Professional visualization updated successfully!")
print("Saved:", output_path)
