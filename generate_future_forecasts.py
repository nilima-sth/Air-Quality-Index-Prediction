"""
Generate probabilistic PM2.5 forecasts for 2026-2030 using quantile XGBoost.
Outputs median forecast and 5-95% uncertainty bounds for Beijing, New Delhi, and Kathmandu.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

print("=" * 90)
print("GENERATING PROBABILISTIC PM2.5 FORECASTS (2026-2030) USING QUANTILE XGBOOST")
print("=" * 90)

TRAIN_END_DATE = "2025-03-31"
LAGS = [1, 2, 3, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]


def create_temporal_features(df):
    """Create calendar + cyclical features aligned with training script."""
    df = df.copy()
    df["Month"] = df["Date"].dt.month
    df["DayOfYear"] = df["Date"].dt.dayofyear
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["Quarter"] = df["Date"].dt.quarter

    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["DayOfYear_sin"] = np.sin(2 * np.pi * df["DayOfYear"] / 365.25)
    df["DayOfYear_cos"] = np.cos(2 * np.pi * df["DayOfYear"] / 365.25)
    return df


def create_lag_features(df):
    """Create PM2.5 lag features."""
    df = df.copy()
    for lag in LAGS:
        df[f"pm25_lag_{lag}"] = df["pm25"].shift(lag)
    return df


def create_rolling_features(df):
    """Create rolling statistics using names aligned with training pipeline."""
    df = df.copy()
    for window in ROLLING_WINDOWS:
        shifted = df["pm25"].shift(1)
        df[f"pm25_rolling_mean_{window}"] = shifted.rolling(window=window, min_periods=1).mean()
        df[f"pm25_rolling_std_{window}"] = shifted.rolling(window=window, min_periods=1).std()
        df[f"pm25_rolling_min_{window}"] = shifted.rolling(window=window, min_periods=1).min()
        df[f"pm25_rolling_max_{window}"] = shifted.rolling(window=window, min_periods=1).max()
    return df


def get_feature_columns():
    """Return aligned XGBoost feature schema."""
    feature_cols = [
        "Temp",
        "Wind",
        "Humidity",
        "Precip",
        "Month",
        "DayOfYear",
        "Month_sin",
        "Month_cos",
        "DayOfYear_sin",
        "DayOfYear_cos",
        "Quarter",
        "DayOfWeek",
    ]

    feature_cols += [f"pm25_lag_{lag}" for lag in LAGS]
    feature_cols += [f"pm25_rolling_mean_{w}" for w in ROLLING_WINDOWS]
    feature_cols += [f"pm25_rolling_std_{w}" for w in ROLLING_WINDOWS]
    feature_cols += [f"pm25_rolling_min_{w}" for w in ROLLING_WINDOWS]
    feature_cols += [f"pm25_rolling_max_{w}" for w in ROLLING_WINDOWS]
    return feature_cols


def prepare_historical_training_data(city):
    """Load and build model-ready historical table through cutoff date."""
    print(f"\nPreparing historical data for {city}...")
    df = pd.read_csv(f"Data/{city}_Ready.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    df = df[df["Date"] <= TRAIN_END_DATE].copy()

    df = create_temporal_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    # Keep chronology strict: do not backward-fill lag/rolling terms.
    feature_cols = get_feature_columns()
    df = df.dropna(subset=feature_cols + ["pm25"]).reset_index(drop=True)
    return df


def train_quantile_models(train_df, feature_cols, city):
    """Train 5th, 50th and 95th quantile XGBoost models."""
    print(f"Training quantile models for {city}...")
    X_train = train_df[feature_cols].values
    y_train = train_df["pm25"].values

    base_params = dict(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    model_low = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.05, **base_params)
    model_med = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.50, **base_params)
    model_high = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.95, **base_params)

    model_low.fit(X_train, y_train)
    model_med.fit(X_train, y_train)
    model_high.fit(X_train, y_train)

    return model_low, model_med, model_high


def load_future_weather(city):
    """Load and normalize future weather data."""
    future_data = pd.read_csv(f"Data/Prediction_files/{city}_Future_Weather_2026_2030.csv")

    if "date" in future_data.columns:
        future_data = future_data.rename(columns={"date": "Date"})

    if "Date" in future_data.columns:
        future_data["Date"] = pd.to_datetime(future_data["Date"], format="mixed", errors="coerce")
    elif "YEAR" in future_data.columns and "DOY" in future_data.columns:
        future_data["Date"] = pd.to_datetime(
            future_data["YEAR"].astype(str) + "-" + future_data["DOY"].astype(str), format="%Y-%j"
        )
    else:
        raise ValueError(f"{city}: Future weather file missing Date or YEAR/DOY columns.")

    future_data = future_data.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    return create_temporal_features(future_data)


def build_recursive_row(idx, history_pm25, future_data, historical_data):
    """Build one recursive feature row."""
    row = {}

    for lag in LAGS:
        if len(history_pm25) >= lag:
            row[f"pm25_lag_{lag}"] = history_pm25[-lag]
        else:
            row[f"pm25_lag_{lag}"] = historical_data["pm25"].mean()

    hist_series = pd.Series(history_pm25, dtype=float)
    for window in ROLLING_WINDOWS:
        if len(hist_series) >= window:
            tail = hist_series.tail(window)
            row[f"pm25_rolling_mean_{window}"] = tail.mean()
            row[f"pm25_rolling_std_{window}"] = tail.std()
            row[f"pm25_rolling_min_{window}"] = tail.min()
            row[f"pm25_rolling_max_{window}"] = tail.max()
        else:
            row[f"pm25_rolling_mean_{window}"] = historical_data["pm25"].mean()
            row[f"pm25_rolling_std_{window}"] = historical_data["pm25"].std()
            row[f"pm25_rolling_min_{window}"] = historical_data["pm25"].min()
            row[f"pm25_rolling_max_{window}"] = historical_data["pm25"].max()

    for col in [
        "Temp",
        "Wind",
        "Humidity",
        "Precip",
        "Month",
        "DayOfYear",
        "Month_sin",
        "Month_cos",
        "DayOfYear_sin",
        "DayOfYear_cos",
        "Quarter",
        "DayOfWeek",
    ]:
        row[col] = future_data.iloc[idx][col]

    return row


def generate_probabilistic_future_predictions(city, models, feature_cols, historical_data):
    """Generate median + uncertainty forecasts with recursive quantile inference."""
    print(f"Generating probabilistic forecasts for {city}...")

    model_low, model_med, model_high = models
    future_data = load_future_weather(city)

    pred_low, pred_med, pred_high = [], [], []

    base_history = historical_data["pm25"].tail(30).tolist()

    for idx in range(len(future_data)):
        if idx == 0:
            history_pm25 = base_history.copy()
        else:
            history_pm25 = (base_history + pred_med)[-30:]

        row = build_recursive_row(idx, history_pm25, future_data, historical_data)
        X_pred = pd.DataFrame([row])[feature_cols]

        p_low = max(0.0, float(model_low.predict(X_pred)[0]))
        p_med = max(0.0, float(model_med.predict(X_pred)[0]))
        p_high = max(0.0, float(model_high.predict(X_pred)[0]))

        if p_low > p_med:
            p_low = p_med
        if p_high < p_med:
            p_high = p_med

        pred_low.append(p_low)
        pred_med.append(p_med)
        pred_high.append(p_high)

    future_data["pm25_lower_bound"] = pred_low
    future_data["pm25_forecast"] = pred_med
    future_data["pm25_upper_bound"] = pred_high

    print(f"  Mean PM2.5 (Median): {future_data['pm25_forecast'].mean():.2f} ug/m3")
    print(f"  Max PM2.5 (Median): {future_data['pm25_forecast'].max():.2f} ug/m3")
    return future_data


def plot_long_term(all_forecasts):
    """Plot all-city long-term median trajectories with uncertainty shading."""
    print("\nCreating long-term trend plot with confidence bands...")
    fig, ax = plt.subplots(figsize=(16, 8))

    colors = {"Beijing": "#2E86AB", "NewDelhi": "#A23B72", "Kathmandu": "#F18F01"}
    labels = {"Beijing": "Beijing", "NewDelhi": "New Delhi", "Kathmandu": "Kathmandu"}

    for city in ["Beijing", "NewDelhi", "Kathmandu"]:
        forecast = all_forecasts[city]
        ax.plot(
            forecast["Date"],
            forecast["pm25_forecast"],
            linewidth=2.2,
            label=labels[city],
            color=colors[city],
        )
        ax.fill_between(
            forecast["Date"],
            forecast["pm25_lower_bound"],
            forecast["pm25_upper_bound"],
            color=colors[city],
            alpha=0.15,
        )

    ax.set_title(
        "PM2.5 Long-Term Probabilistic Forecast (2026-2030)\nXGBoost Quantile Median with 5-95% Bands",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Date", fontsize=13, fontweight="bold")
    ax.set_ylabel("PM2.5 (ug/m3)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=12, loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")

    output_path = "Results/Forecast_2026_2030_LongTerm.png"
    plt.savefig(output_path, dpi=500, bbox_inches="tight", facecolor="white")
    print(f"Saved: {output_path}")
    plt.close()


def plot_annual_city_forecasts(all_forecasts):
    """Create year-by-year probabilistic plots per city."""
    years = [2026, 2027, 2028, 2029, 2030]
    colors = {"Beijing": "#2E86AB", "NewDelhi": "#A23B72", "Kathmandu": "#F18F01"}
    labels = {"Beijing": "Beijing", "NewDelhi": "New Delhi", "Kathmandu": "Kathmandu"}

    for city in ["Beijing", "NewDelhi", "Kathmandu"]:
        print(f"\nCreating annual probabilistic plots for {labels[city]}...")
        forecast = all_forecasts[city]

        fig, axes = plt.subplots(5, 1, figsize=(16, 20), sharex=False)
        fig.suptitle(
            f"{labels[city]} - Annual PM2.5 Forecasts (2026-2030)\nXGBoost Quantile Median with 5-95% Bounds",
            fontsize=18,
            fontweight="bold",
            y=0.995,
        )

        for idx, year in enumerate(years):
            ax = axes[idx]
            year_data = forecast[forecast["Date"].dt.year == year].copy()

            ax.plot(
                year_data["Date"],
                year_data["pm25_forecast"],
                color=colors[city],
                linewidth=2,
            )
            ax.fill_between(
                year_data["Date"],
                year_data["pm25_lower_bound"],
                year_data["pm25_upper_bound"],
                color=colors[city],
                alpha=0.18,
                label="5-95% interval",
            )

            mean_val = year_data["pm25_forecast"].mean()
            ax.axhline(
                y=mean_val,
                color="red",
                linestyle="--",
                linewidth=1.8,
                label=f"Median mean: {mean_val:.2f} ug/m3",
            )

            ax.set_title(f"{year} Forecast", fontsize=14, fontweight="bold", pad=10)
            ax.set_ylabel("PM2.5 (ug/m3)", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=10, loc="upper right")
            if idx == 4:
                ax.set_xlabel("Date", fontsize=12, fontweight="bold")

        plt.tight_layout()
        output_path = f"Results/{city}_Annual_Forecasts_2026_2030.png"
        plt.savefig(output_path, dpi=500, bbox_inches="tight", facecolor="white")
        print(f"Saved: {output_path}")
        plt.close()


def save_forecast_csvs(all_forecasts):
    """Save forecast outputs for each city."""
    print("\nSaving probabilistic forecast CSV files...")
    for city in ["Beijing", "NewDelhi", "Kathmandu"]:
        forecast = all_forecasts[city]
        output_csv = f"Results/{city}_Forecast_2026_2030.csv"
        cols = [
            "Date",
            "pm25_lower_bound",
            "pm25_forecast",
            "pm25_upper_bound",
            "Temp",
            "Wind",
            "Humidity",
            "Precip",
        ]
        forecast[cols].to_csv(output_csv, index=False)
        print(f"Saved: {output_csv}")


def create_annual_forecast_plots():
    """Main entrypoint for all-city probabilistic forecasting."""
    feature_cols = get_feature_columns()
    all_forecasts = {}

    for city in ["Beijing", "NewDelhi", "Kathmandu"]:
        historical_data = prepare_historical_training_data(city)
        models = train_quantile_models(historical_data, feature_cols, city)
        forecast = generate_probabilistic_future_predictions(city, models, feature_cols, historical_data)
        all_forecasts[city] = forecast

    plot_long_term(all_forecasts)
    plot_annual_city_forecasts(all_forecasts)
    save_forecast_csvs(all_forecasts)

    print("\n" + "=" * 90)
    print("ALL PROBABILISTIC FORECASTS AND PLOTS CREATED SUCCESSFULLY")
    print("=" * 90)


if __name__ == "__main__":
    create_annual_forecast_plots()
    print("\nForecasting complete!")
