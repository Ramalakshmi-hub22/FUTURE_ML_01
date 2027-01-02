# Sales Forecasting & Demand Analysis

Future Interns | Machine Learning Internship | Task 1

## Project Overview

An end-to-end retail sales forecasting project using Python, Linear Regression and Streamlit.

## Dataset

Online Retail II - UCI Machine Learning Repository.

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Statsmodels
- Streamlit
- Openpyxl

## Workflow

1. Data cleaning and preprocessing
2. Monthly sales aggregation
3. Time-based feature engineering
4. Linear Regression model training
5. Model evaluation
6. Six-month sales forecasting
7. Interactive Streamlit dashboard

## Model Evaluation

- MAE: 170303.78
- RMSE: 217794.47
- R2 Score: 0.4105
- Training records: 19 months
- Testing records: 5 months

## Dashboard Features

- Historical sales overview
- Actual vs Predicted visualization
- Model evaluation metrics
- Six-month future sales forecast
- CSV download

## Run the Project

1. Activate the future_ml_01 Conda environment.
2. Install dependencies using pip install -r requirements.txt.
3. Run python -m streamlit run app.py.

## Limitations

The model uses limited monthly observations and may not capture sudden sales spikes. Forecast values are estimates.

## Visualizations

### Actual vs Predicted Sales

![Actual vs Predicted Sales](outputs/figures/actual_vs_predicted.png)

### Future 6-Month Sales Forecast

![Future Sales Forecast](outputs/figures/future_sales_forecast.png)
