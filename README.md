# Sparkling Wine Sales — Time Series Forecasting

Forecasting monthly unit sales of the "Sparkling" wine brand for ABC Estate Wines using classical time series methods.

## Problem Statement

ABC Estate Wines wants to analyse and forecast sales of its "Sparkling" wine brand. Monthly unit sales for 15 years (1980–1995) are used to build and compare forecasting models, then generate a 12-month forecast.

## What This Project Does

1. Reads the data as a time series and plots it
2. Performs EDA (yearly/monthly boxplots, average-by-month) and seasonal decomposition (additive & multiplicative)
3. Splits data into train/test (test set starts January 1991)
4. Builds and evaluates multiple forecasting models on the test set using RMSE:
   - Linear Regression
   - Naive forecast
   - Simple Average
   - Trailing Moving Averages (2, 4, 6, 9-point)
   - Simple Exponential Smoothing (optimized + grid search)
   - Double Exponential Smoothing (optimized + grid search)
   - Triple Exponential Smoothing, incl. damped trend (optimized + grid search)
5. Checks stationarity with the Augmented Dickey-Fuller test (alpha = 0.05) and differences the series if needed
6. Builds automated ARIMA and SARIMA models, selecting parameters via lowest AIC
7. Consolidates all models into a single RMSE comparison table
8. Refits the best model on the full dataset and forecasts the next 12 months with 95% confidence intervals
9. Prints findings and business recommendations

## Dataset

Expects a `Sparkling.csv` file with columns:
- `YearMonth` — date of the observation
- `Sparkling` — monthly unit sales

If `Sparkling.csv` is not found in the working directory, the script automatically generates synthetic data with similar statistical properties (mean ~2402, range 1070–7242, monthly seasonality, 187 monthly records from Jan 1980) so the pipeline can still be run end-to-end for demonstration.

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

## Usage

Place `Sparkling.csv` in the project folder, then run:

```bash
python sparkling_forecasting.py
```

## Outputs

The script saves the following to the working directory:

| File | Description |
|---|---|
| `01_time_series_plot.png` | Raw time series plot |
| `02_yearly_boxplot.png` | Sales spread by year |
| `03_monthly_boxplot.png` | Sales spread by month |
| `04_avg_sales_by_month.png` | Average sales per calendar month |
| `05_decomposition_additive.png` | Additive decomposition |
| `06_decomposition_multiplicative.png` | Multiplicative decomposition |
| `07_train_test_split.png` | Train/test split visualization |
| `08_ets_models_comparison.png` | Best exponential smoothing model vs. actuals |
| `09_model_comparison.csv` | RMSE table for every model built |
| `10_future_forecast.csv` | 12-month forecast with 95% CI |
| `11_final_forecast.png` | Forecast plot with confidence band |

## Tech Stack

Python, pandas, NumPy, matplotlib, scikit-learn, statsmodels

## License

MIT
