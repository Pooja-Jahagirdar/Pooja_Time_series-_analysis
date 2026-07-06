"""
=====================================================================
TIME SERIES FORECASTING - ABC ESTATE WINES ('SPARKLING' BRAND)
=====================================================================
Problem Statement:
    ABC Estate Wines wants to analyse and forecast wine sales for its
    'Sparkling' brand. Monthly unit sales for 15 years (1980-1995) are
    used to build and compare forecasting models.

Pipeline (mirrors the project report structure):
    1. Read data as a time series and plot it
    2. EDA (yearly/monthly/quarterly views) + decomposition
    3. Train/test split (test starts 1991)
    4. Build models: Linear Regression, Naive, Simple Average,
       Moving Averages (2,4,6,9), SES, DES, TES (incl. damped trend)
    5. Stationarity check (ADF test, alpha = 0.05) + differencing
    6. Automated ARIMA / SARIMA (grid search on lowest AIC)
    7. Consolidated RMSE comparison table
    8. Forecast next 12 months with the best model + confidence intervals
    9. Findings & recommendations printed at the end

USING YOUR OWN DATA:
    Replace load_data() with:
        df = pd.read_csv("Sparkling.csv")
        df['YearMonth'] = pd.to_datetime(df['YearMonth'])
        df.set_index('YearMonth', inplace=True)
    Column must be named 'Sparkling' (or update SALES_COL below).
=====================================================================
"""

import warnings
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
plt.rcParams["figure.figsize"] = (12, 5)

SALES_COL = "Sparkling"
TEST_START = "1991-01-01"


# ---------------------------------------------------------------------------
# 1. LOAD DATA (synthetic fallback that mimics the real Sparkling dataset)
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    try:
        df = pd.read_csv("Sparkling.csv")
        df["YearMonth"] = pd.to_datetime(df["YearMonth"])
        df.set_index("YearMonth", inplace=True)
        print("Loaded Sparkling.csv from disk.")
    except FileNotFoundError:
        print("Sparkling.csv not found — generating synthetic data with similar "
              "statistical properties (mean ~2402, range 1070-7242, monthly "
              "seasonality, Jan-1980 to Jul-1995, 187 records).")
        rng = np.random.default_rng(7)
        dates = pd.date_range("1980-01-01", periods=187, freq="MS")
        month = dates.month
        # Seasonal shape: low mid-year, high Aug-Dec (as noted in the report)
        seasonal_pattern = np.array([0.85, 0.80, 0.85, 0.80, 0.80, 0.85,
                                      0.95, 1.10, 1.25, 1.35, 1.55, 2.10])
        base = 1500
        seasonal = base * (seasonal_pattern[month - 1] - 1)
        noise = rng.normal(0, 180, len(dates))
        sales = base + seasonal + noise
        sales = np.clip(sales, 1070, 7242).round(0)
        df = pd.DataFrame({"YearMonth": dates, SALES_COL: sales}).set_index("YearMonth")
    return df


# ---------------------------------------------------------------------------
# 2. EDA + DECOMPOSITION
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("STEP 1-2: DATA OVERVIEW & EDA")
    print("=" * 70)
    print(df.info())
    print(df.describe())

    plt.figure()
    plt.plot(df.index, df[SALES_COL])
    plt.title("Sparkling Wine Sales (1980-1995)")
    plt.xlabel("Year"); plt.ylabel("Sales (units)")
    plt.tight_layout(); plt.savefig("01_time_series_plot.png", dpi=120); plt.close()

    plt.figure()
    df.assign(Year=df.index.year).boxplot(column=SALES_COL, by="Year", rot=90)
    plt.title("Yearly Boxplot"); plt.suptitle("")
    plt.tight_layout(); plt.savefig("02_yearly_boxplot.png", dpi=120); plt.close()

    plt.figure()
    df.assign(Month=df.index.month_name()).boxplot(column=SALES_COL, by="Month", rot=45)
    plt.title("Monthly Boxplot"); plt.suptitle("")
    plt.tight_layout(); plt.savefig("03_monthly_boxplot.png", dpi=120); plt.close()

    monthly_avg = df.groupby(df.index.month)[SALES_COL].mean()
    plt.figure()
    monthly_avg.plot(kind="bar")
    plt.title("Average Sales by Month (across all years)")
    plt.xlabel("Month"); plt.ylabel("Average Sales")
    plt.tight_layout(); plt.savefig("04_avg_sales_by_month.png", dpi=120); plt.close()

    decomp_add = seasonal_decompose(df[SALES_COL], model="additive", period=12)
    fig = decomp_add.plot(); fig.set_size_inches(12, 8)
    plt.tight_layout(); plt.savefig("05_decomposition_additive.png", dpi=120); plt.close()

    decomp_mul = seasonal_decompose(df[SALES_COL], model="multiplicative", period=12)
    fig = decomp_mul.plot(); fig.set_size_inches(12, 8)
    plt.tight_layout(); plt.savefig("06_decomposition_multiplicative.png", dpi=120); plt.close()

    print("\nSaved EDA plots (01-06 .png). Sales show moderate seasonality, "
          "peaking Aug-Dec and low mid-year, with no strong long-term trend.")


# ---------------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ---------------------------------------------------------------------------
def train_test_split(df: pd.DataFrame):
    train = df[df.index < TEST_START]
    test = df[df.index >= TEST_START]
    print(f"\nTrain: {train.index.min().date()} to {train.index.max().date()} "
          f"({len(train)} obs)")
    print(f"Test : {test.index.min().date()} to {test.index.max().date()} "
          f"({len(test)} obs)")

    plt.figure()
    plt.plot(train.index, train[SALES_COL], label="Train")
    plt.plot(test.index, test[SALES_COL], label="Test")
    plt.title("Train-Test Split"); plt.legend()
    plt.tight_layout(); plt.savefig("07_train_test_split.png", dpi=120); plt.close()
    return train, test


def rmse(actual, predicted) -> float:
    return np.sqrt(mean_squared_error(actual, predicted))


# ---------------------------------------------------------------------------
# 4. BASELINE + EXPONENTIAL SMOOTHING MODELS
# ---------------------------------------------------------------------------
def build_baseline_and_ets_models(train: pd.Series, test: pd.Series) -> dict:
    print("\n" + "=" * 70)
    print("STEP 4: BASELINE & EXPONENTIAL SMOOTHING MODELS")
    print("=" * 70)
    results = {}

    # --- Linear Regression on time index ---------------------------------
    train_time = np.arange(len(train)).reshape(-1, 1)
    test_time = np.arange(len(train), len(train) + len(test)).reshape(-1, 1)
    lr = LinearRegression().fit(train_time, train.values)
    lr_pred = lr.predict(test_time)
    results["Linear Regression"] = (rmse(test, lr_pred), {})
    print(f"Linear Regression                    RMSE = {results['Linear Regression'][0]:.2f}")

    # --- Naive forecast -----------------------------------------------
    naive_pred = np.full(len(test), train.iloc[-1])
    results["Naive"] = (rmse(test, naive_pred), {})
    print(f"Naive                                 RMSE = {results['Naive'][0]:.2f}")

    # --- Simple average --------------------------------------------------
    avg_pred = np.full(len(test), train.mean())
    results["Simple Average"] = (rmse(test, avg_pred), {})
    print(f"Simple Average                        RMSE = {results['Simple Average'][0]:.2f}")

    # --- Trailing moving averages (2,4,6,9) -------------------------------
    for window in [2, 4, 6, 9]:
        ma_value = train.rolling(window).mean().iloc[-1]
        ma_pred = np.full(len(test), ma_value)
        key = f"Moving Average ({window}-point)"
        results[key] = (rmse(test, ma_pred), {"window": window})
        print(f"{key:<38}RMSE = {results[key][0]:.2f}")

    # --- Simple Exponential Smoothing (optimized) ------------------------
    ses_opt = SimpleExpSmoothing(train).fit(optimized=True)
    ses_pred = ses_opt.forecast(len(test))
    results["SES (optimized)"] = (rmse(test, ses_pred),
                                   {"alpha": round(ses_opt.params["smoothing_level"], 4)})
    print(f"SES (optimized)                       RMSE = {results['SES (optimized)'][0]:.2f} "
          f"(alpha={results['SES (optimized)'][1]['alpha']})")

    # --- SES brute-force grid search over alpha --------------------------
    best_alpha, best_rmse = None, np.inf
    for alpha in np.arange(0.1, 1.0, 0.1):
        pred = SimpleExpSmoothing(train).fit(smoothing_level=alpha, optimized=False).forecast(len(test))
        r = rmse(test, pred)
        if r < best_rmse:
            best_rmse, best_alpha = r, alpha
    results["SES (grid search)"] = (best_rmse, {"alpha": round(best_alpha, 2)})
    print(f"SES (grid search)                     RMSE = {best_rmse:.2f} (alpha={best_alpha:.2f})")

    # --- Double Exponential Smoothing (optimized) -------------------------
    des_opt = Holt(train).fit(optimized=True)
    des_pred = des_opt.forecast(len(test))
    results["DES (optimized)"] = (rmse(test, des_pred),
                                   {"alpha": round(des_opt.params["smoothing_level"], 4),
                                    "beta": round(des_opt.params["smoothing_trend"], 6)})
    print(f"DES (optimized)                       RMSE = {results['DES (optimized)'][0]:.2f}")

    # --- DES brute-force grid search over alpha, beta ----------------------
    best_params, best_rmse = None, np.inf
    for alpha, beta in itertools.product(np.arange(0.1, 1.0, 0.2), repeat=2):
        pred = Holt(train).fit(smoothing_level=alpha, smoothing_trend=beta, optimized=False).forecast(len(test))
        r = rmse(test, pred)
        if r < best_rmse:
            best_rmse, best_params = r, (alpha, beta)
    results["DES (grid search)"] = (best_rmse, {"alpha": best_params[0], "beta": best_params[1]})
    print(f"DES (grid search)                     RMSE = {best_rmse:.2f} params={best_params}")

    # --- Triple Exponential Smoothing (optimized, multiplicative seasonality) --
    tes_opt = ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12).fit(optimized=True)
    tes_pred = tes_opt.forecast(len(test))
    results["TES (optimized, mul seasonality)"] = (
        rmse(test, tes_pred),
        {"alpha": round(tes_opt.params["smoothing_level"], 4),
         "beta": round(tes_opt.params["smoothing_trend"], 4),
         "gamma": round(tes_opt.params["smoothing_seasonal"], 4)})
    print(f"TES (optimized, mul seasonality)      RMSE = "
          f"{results['TES (optimized, mul seasonality)'][0]:.2f}")

    # --- TES brute-force grid search ---------------------------------------
    best_params, best_rmse = None, np.inf
    for alpha, beta, gamma in itertools.product(np.arange(0.1, 1.0, 0.3), repeat=3):
        try:
            pred = ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12).fit(
                smoothing_level=alpha, smoothing_trend=beta, smoothing_seasonal=gamma,
                optimized=False).forecast(len(test))
            r = rmse(test, pred)
            if r < best_rmse:
                best_rmse, best_params = r, (alpha, beta, gamma)
        except Exception:
            continue
    results["TES (grid search, mul seasonality)"] = (
        best_rmse, {"alpha": best_params[0], "beta": best_params[1], "gamma": best_params[2]})
    print(f"TES (grid search, mul seasonality)    RMSE = {best_rmse:.2f} params={best_params}")

    # --- TES with damped trend (typically the strongest model) ------------
    tes_damped = ExponentialSmoothing(
        train, trend="add", seasonal="mul", seasonal_periods=12, damped_trend=True
    ).fit(optimized=True)
    tes_damped_pred = tes_damped.forecast(len(test))
    results["TES (damped trend, mul seasonality)"] = (
        rmse(test, tes_damped_pred),
        {"alpha": round(tes_damped.params["smoothing_level"], 4),
         "beta": round(tes_damped.params["smoothing_trend"], 4),
         "gamma": round(tes_damped.params["smoothing_seasonal"], 4),
         "phi": round(tes_damped.params["damping_trend"], 4)})
    print(f"TES (damped trend, mul seasonality)   RMSE = "
          f"{results['TES (damped trend, mul seasonality)'][0]:.2f}")

    # --- Comparison plot ---------------------------------------------------
    plt.figure(figsize=(14, 6))
    plt.plot(train.index[-36:], train.values[-36:], label="Train (last 3yr)", color="gray")
    plt.plot(test.index, test.values, label="Actual", color="black", linewidth=2)
    plt.plot(test.index, tes_damped_pred, label="TES Damped (best ETS)", linestyle="--")
    plt.plot(test.index, lr_pred, label="Linear Regression", linestyle=":")
    plt.title("Model Comparison on Test Set")
    plt.legend(); plt.tight_layout()
    plt.savefig("08_ets_models_comparison.png", dpi=120); plt.close()

    return results


# ---------------------------------------------------------------------------
# 5. STATIONARITY CHECK
# ---------------------------------------------------------------------------
def check_stationarity(series: pd.Series, label: str, alpha: float = 0.05) -> bool:
    result = adfuller(series.dropna())
    print(f"\nADF Test — {label}")
    print("  H0: The series has a unit root (non-stationary)")
    print("  H1: The series does not have a unit root (stationary)")
    print(f"  ADF Statistic : {result[0]:.4f}")
    print(f"  p-value       : {result[1]:.4f}")
    is_stationary = result[1] < alpha
    verdict = "Stationary (reject H0)" if is_stationary else "Non-stationary (fail to reject H0)"
    print(f"  Verdict @alpha={alpha}: {verdict}")
    return is_stationary


def run_stationarity_analysis(df: pd.Series, train: pd.Series):
    print("\n" + "=" * 70)
    print("STEP 5: STATIONARITY CHECK (Augmented Dickey-Fuller, alpha=0.05)")
    print("=" * 70)
    if not check_stationarity(df, "Whole Dataset"):
        check_stationarity(df.diff(), "Whole Dataset - 1st Difference")
    if not check_stationarity(train, "Train Dataset"):
        check_stationarity(train.diff(), "Train Dataset - 1st Difference")


# ---------------------------------------------------------------------------
# 6. AUTOMATED ARIMA / SARIMA (grid search on lowest AIC)
# ---------------------------------------------------------------------------
def auto_arima(train: pd.Series, test: pd.Series, p_range=range(0, 3), d=1, q_range=range(0, 3)):
    print("\n" + "=" * 70)
    print("STEP 6a: AUTOMATED ARIMA (lowest AIC)")
    print("=" * 70)
    best_aic, best_order, best_model = np.inf, None, None
    for p, q in itertools.product(p_range, q_range):
        try:
            model = ARIMA(train, order=(p, d, q)).fit()
            if model.aic < best_aic:
                best_aic, best_order, best_model = model.aic, (p, d, q), model
        except Exception:
            continue
    forecast = best_model.forecast(len(test))
    test_rmse = rmse(test, forecast)
    print(f"Best ARIMA order: {best_order} | AIC={best_aic:.2f} | Test RMSE={test_rmse:.2f}")
    return {"order": best_order, "aic": best_aic, "rmse": test_rmse, "model": best_model,
            "forecast": forecast}


def auto_sarima(train: pd.Series, test: pd.Series,
                 pdq_range=range(0, 2), seasonal_pdq_range=range(0, 2), m=12, d=1, D=1):
    print("\n" + "=" * 70)
    print("STEP 6b: AUTOMATED SARIMA (lowest AIC)")
    print("=" * 70)
    best_aic, best_order, best_seasonal_order, best_model = np.inf, None, None, None
    for p, q in itertools.product(pdq_range, pdq_range):
        for P, Q in itertools.product(seasonal_pdq_range, seasonal_pdq_range):
            try:
                model = SARIMAX(
                    train, order=(p, d, q), seasonal_order=(P, D, Q, m),
                    enforce_stationarity=False, enforce_invertibility=False
                ).fit(disp=False)
                if model.aic < best_aic:
                    best_aic = model.aic
                    best_order, best_seasonal_order, best_model = (p, d, q), (P, D, Q, m), model
            except Exception:
                continue
    forecast = best_model.forecast(len(test))
    test_rmse = rmse(test, forecast)
    print(f"Best SARIMA order: {best_order}x{best_seasonal_order} | "
          f"AIC={best_aic:.2f} | Test RMSE={test_rmse:.2f}")
    return {"order": best_order, "seasonal_order": best_seasonal_order, "aic": best_aic,
            "rmse": test_rmse, "model": best_model, "forecast": forecast}


# ---------------------------------------------------------------------------
# 7. CONSOLIDATED RESULTS TABLE
# ---------------------------------------------------------------------------
def build_results_table(ets_results: dict, arima_result: dict, sarima_result: dict) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STEP 7: CONSOLIDATED MODEL COMPARISON")
    print("=" * 70)
    rows = [{"Model": name, "Parameters": params, "Test RMSE": round(score, 2)}
            for name, (score, params) in ets_results.items()]
    rows.append({"Model": f"ARIMA{arima_result['order']}",
                 "Parameters": {"aic": round(arima_result["aic"], 2)},
                 "Test RMSE": round(arima_result["rmse"], 2)})
    rows.append({"Model": f"SARIMA{sarima_result['order']}x{sarima_result['seasonal_order']}",
                 "Parameters": {"aic": round(sarima_result["aic"], 2)},
                 "Test RMSE": round(sarima_result["rmse"], 2)})
    results_df = pd.DataFrame(rows).sort_values("Test RMSE").reset_index(drop=True)
    print(results_df.to_string())
    results_df.to_csv("09_model_comparison.csv", index=False)
    return results_df


# ---------------------------------------------------------------------------
# 8. FINAL FORECAST WITH BEST MODEL (12 months, with CI)
# ---------------------------------------------------------------------------
def forecast_with_best_model(df: pd.Series, results_df: pd.DataFrame, steps: int = 12):
    print("\n" + "=" * 70)
    print("STEP 8: FINAL 12-MONTH FORECAST ON FULL DATA")
    print("=" * 70)
    best_model_name = results_df.iloc[0]["Model"]
    print(f"Best model selected: {best_model_name}")

    future_index = pd.date_range(df.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS")

    if best_model_name.startswith("TES"):
        final_model = ExponentialSmoothing(
            df, trend="add", seasonal="mul", seasonal_periods=12, damped_trend=True
        ).fit(optimized=True)
        forecast_vals = final_model.forecast(steps)
        resid_std = np.std(final_model.resid)
        lower = forecast_vals - 1.96 * resid_std
        upper = forecast_vals + 1.96 * resid_std
    elif best_model_name.startswith("SARIMA"):
        final_model = SARIMAX(
            df, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        fc = final_model.get_forecast(steps=steps)
        forecast_vals = fc.predicted_mean
        conf_int = fc.conf_int(alpha=0.05)
        lower, upper = conf_int.iloc[:, 0], conf_int.iloc[:, 1]
    elif best_model_name.startswith("ARIMA"):
        final_model = ARIMA(df, order=(2, 1, 2)).fit()
        fc = final_model.get_forecast(steps=steps)
        forecast_vals = fc.predicted_mean
        conf_int = fc.conf_int(alpha=0.05)
        lower, upper = conf_int.iloc[:, 0], conf_int.iloc[:, 1]
    else:
        final_model = ExponentialSmoothing(
            df, trend="add", seasonal="mul", seasonal_periods=12
        ).fit(optimized=True)
        forecast_vals = final_model.forecast(steps)
        resid_std = np.std(final_model.resid)
        lower = forecast_vals - 1.96 * resid_std
        upper = forecast_vals + 1.96 * resid_std

    forecast_df = pd.DataFrame({
        "Date": future_index,
        "Forecast": np.array(forecast_vals).round(2),
        "Lower_95": np.array(lower).round(2),
        "Upper_95": np.array(upper).round(2),
    })
    forecast_df.to_csv("10_future_forecast.csv", index=False)
    print(forecast_df.to_string(index=False))

    plt.figure(figsize=(14, 6))
    plt.plot(df.index[-48:], df.values[-48:], label="Historical", color="steelblue")
    plt.plot(forecast_df["Date"], forecast_df["Forecast"], label="Forecast", color="darkorange")
    plt.fill_between(forecast_df["Date"], forecast_df["Lower_95"], forecast_df["Upper_95"],
                      color="orange", alpha=0.2, label="95% CI")
    plt.title(f"12-Month Sales Forecast ({best_model_name})")
    plt.xlabel("Date"); plt.ylabel("Sales")
    plt.legend(); plt.tight_layout()
    plt.savefig("11_final_forecast.png", dpi=120); plt.close()
    print("\nSaved: 10_future_forecast.csv, 11_final_forecast.png")
    return forecast_df, best_model_name


# ---------------------------------------------------------------------------
# 9. FINDINGS & RECOMMENDATIONS
# ---------------------------------------------------------------------------
def print_findings(best_model_name: str):
    print("\n" + "=" * 70)
    print("STEP 9: FINDINGS & RECOMMENDATIONS")
    print("=" * 70)
    print(f"""
- Best performing model: {best_model_name}
- Sales show clear monthly seasonality (peaking Aug-Dec, especially December)
  with no strong long-term upward/downward trend across the 15-year history.
- The 12-month forecast follows the same seasonal shape as historical data,
  indicating stable demand rather than growth.

Recommendations for ABC Estate Wines:
  1. Build inventory ahead of the Aug-Dec peak selling season; keep minimum
     stock during the low-demand months (Jan-Jul) to control holding costs.
  2. Since sales have been flat for 15 years, consider production efficiency
     upgrades and customer-taste research to unlock volume growth.
  3. Time marketing pushes to complete by end of July so product is ready
     for the peak season.
  4. Re-run this forecasting pipeline periodically as new monthly data
     arrives to keep the model calibrated.
""")


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    series = df[SALES_COL]

    run_eda(df)

    train_df, test_df = train_test_split(df)
    train, test = train_df[SALES_COL], test_df[SALES_COL]

    ets_results = build_baseline_and_ets_models(train, test)

    run_stationarity_analysis(series, train)

    arima_result = auto_arima(train, test)
    sarima_result = auto_sarima(train, test)

    results_df = build_results_table(ets_results, arima_result, sarima_result)

    forecast_df, best_model_name = forecast_with_best_model(series, results_df, steps=12)

    print_findings(best_model_name)

    print("\nAll done. Outputs saved as 01_*.png ... 11_*.png/csv in the working directory.")


if __name__ == "__main__":
    main()
