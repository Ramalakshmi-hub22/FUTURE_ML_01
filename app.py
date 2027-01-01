import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Sales Forecasting & Demand Analysis")
st.caption("Future Interns | Machine Learning Internship | Task 1")

history_path = BASE_DIR / "data" / "processed" / "forecast_monthly.csv"
evaluation_path = BASE_DIR / "outputs" / "model_evaluation.csv"
forecast_path = BASE_DIR / "outputs" / "future_sales_forecast.csv"

history = pd.read_csv(history_path)
evaluation = pd.read_csv(evaluation_path)
forecast = pd.read_csv(forecast_path)

history["Month"] = pd.to_datetime(history["Month"])
evaluation["Month"] = pd.to_datetime(evaluation["Month"])
forecast["Month"] = pd.to_datetime(forecast["Month"])

st.header("Sales Overview")

total_sales = history["Net_Sales"].sum()
average_sales = history["Net_Sales"].mean()
highest_sales = history["Net_Sales"].max()
next_month_forecast = forecast["Predicted_Net_Sales"].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Historical Net Sales", f"{total_sales:,.0f}")
col2.metric("Average Monthly Sales", f"{average_sales:,.0f}")
col3.metric("Highest Monthly Sales", f"{highest_sales:,.0f}")
col4.metric("Next Month Forecast", f"{next_month_forecast:,.0f}")

st.divider()

st.header("Historical Monthly Sales")

fig1, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(
    history["Month"],
    history["Net_Sales"],
    marker="o",
    label="Net Sales"
)
ax1.set_title("Monthly Historical Net Sales")
ax1.set_xlabel("Month")
ax1.set_ylabel("Net Sales")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax1.tick_params(axis="x", rotation=35)
ax1.grid(alpha=0.3)
ax1.legend()
fig1.tight_layout()
st.pyplot(fig1)
plt.close(fig1)

st.divider()

st.header("Model Evaluation")

mae = (evaluation["Actual_Net_Sales"] - evaluation["Predicted_Net_Sales"]).abs().mean()
rmse = (
    ((evaluation["Actual_Net_Sales"] - evaluation["Predicted_Net_Sales"]) ** 2).mean()
) ** 0.5

from sklearn.metrics import r2_score
r2 = r2_score(
    evaluation["Actual_Net_Sales"],
    evaluation["Predicted_Net_Sales"]
)

m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{mae:,.2f}")
m2.metric("RMSE", f"{rmse:,.2f}")
m3.metric("R² Score", f"{r2:.4f}")

fig2, ax2 = plt.subplots(figsize=(12, 5))
ax2.plot(
    evaluation["Month"],
    evaluation["Actual_Net_Sales"],
    marker="o",
    label="Actual Sales"
)
ax2.plot(
    evaluation["Month"],
    evaluation["Predicted_Net_Sales"],
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)
ax2.set_title("Actual vs Predicted Monthly Sales")
ax2.set_xlabel("Month")
ax2.set_ylabel("Net Sales")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax2.tick_params(axis="x", rotation=35)
ax2.legend()
ax2.grid(alpha=0.3)
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

st.subheader("Model Evaluation Details")
st.dataframe(evaluation, use_container_width=True)

st.divider()

st.header("Future 6-Month Sales Forecast")

fig3, ax3 = plt.subplots(figsize=(12, 5))
ax3.plot(
    history["Month"],
    history["Net_Sales"],
    marker="o",
    label="Historical Actual Sales"
)
ax3.plot(
    forecast["Month"],
    forecast["Predicted_Net_Sales"],
    marker="o",
    linestyle="--",
    label="Future Forecast"
)
ax3.axvline(
    forecast["Month"].iloc[0],
    linestyle=":",
    label="Forecast Starts"
)
ax3.set_title("Historical Sales and 6-Month Forecast")
ax3.set_xlabel("Month")
ax3.set_ylabel("Net Sales")
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax3.tick_params(axis="x", rotation=35)
ax3.legend()
ax3.grid(alpha=0.3)
fig3.tight_layout()
st.pyplot(fig3)
plt.close(fig3)

st.subheader("Forecast Details")
st.dataframe(forecast, use_container_width=True)

st.download_button(
    label="Download Future Sales Forecast CSV",
    data=forecast.to_csv(index=False).encode("utf-8"),
    file_name="future_sales_forecast.csv",
    mime="text/csv"
)

st.info(
    "Note: Forecasts are estimates from a baseline Linear Regression model. "
    "Actual sales may differ, especially during seasonal demand changes."
)
