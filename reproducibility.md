# Reproducibility Guide (Reviewer Version)

This document gives the exact command order and expected artifacts to reproduce the revised (leakage-safe) results.

## Environment

- OS used in development: Windows (PowerShell)
- Python: 3.10+ (project README mentions 3.13)
- Virtual environment path: `.venv`

## 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Expected:
- `pip` installs `torch`, `xgboost`, `statsmodels`, `shap`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.

## 2. Rebuild modeling datasets (cutoff at 2025-03-31)

```powershell
python prepare_data_march2025.py
```

Expected output files:
- `Data/Beijing_Ready.csv`
- `Data/NewDelhi_Ready.csv`
- `Data/Kathmandu_Ready.csv`

Expected behavior:
- Daily continuity through 2025-03-31
- Required core columns include `Date`, `pm25`, `Temp`, `Wind`, `Humidity`, `Precip`

## 3. Train/evaluate models on validation window

```powershell
python pm25_forecasting_pytorch.py
```

Expected primary outputs:
- `Results/Model_Comparison_PyTorch.csv`
- `Results/Beijing_Predictions_PyTorch.png`
- `Results/New Delhi_Predictions_PyTorch.png`
- `Results/Kathmandu_Predictions_PyTorch.png`
- `Results/Metrics/Beijing_SHAP_Compact.csv`
- `Results/Metrics/NewDelhi_SHAP_Compact.csv`
- `Results/Metrics/Kathmandu_SHAP_Compact.csv`

Expected validation-window metrics (reference, small floating-point drift is acceptable):

| City | Model | RMSE | MAE | R2 |
|---|---|---:|---:|---:|
| Beijing | XGBoost | 28.84 | 22.82 | 0.579 |
| New Delhi | XGBoost | 36.83 | 25.05 | 0.770 |
| Kathmandu | XGBoost | 13.70 | 10.26 | 0.914 |

## 4. Generate 2026-2030 probabilistic forecasts

```powershell
python generate_future_forecasts.py
```

Expected primary outputs:
- `Results/Forecast_2026_2030_LongTerm.png`
- `Results/Beijing_Annual_Forecasts_2026_2030.png`
- `Results/NewDelhi_Annual_Forecasts_2026_2030.png`
- `Results/Kathmandu_Annual_Forecasts_2026_2030.png`
- `Results/Beijing_Forecast_2026_2030.csv`
- `Results/NewDelhi_Forecast_2026_2030.csv`
- `Results/Kathmandu_Forecast_2026_2030.csv`

Expected forecast summary (median path):

| City | Mean PM2.5 (2026-2030) | Peak PM2.5 |
|---|---:|---:|
| Beijing | 114.49 | 166.34 |
| New Delhi | 200.08 | 353.75 |
| Kathmandu | 101.24 | 168.62 |

Each forecast CSV should include:
- `pm25_lower_bound` (5th quantile)
- `pm25_forecast` (50th quantile)
- `pm25_upper_bound` (95th quantile)

## 5. Optional visualization dashboards

```powershell
python view_results_pytorch.py
python create_comprehensive_plots.py
```

Expected outputs:
- `Results/PyTorch_Dashboard.png`
- `Results/Comprehensive_Analysis_PyTorch.png`
- Additional summary plots/tables in `Results/`

## 6. Consistency checks reviewers can run

1. Confirm no obvious data leakage:
- Deep models scale features using train-only fit.
- Lag/rolling rows are dropped when undefined instead of backward-filling future values.

2. Confirm SHAP tables are present:
- `Results/Metrics/*_SHAP_Compact.csv`

3. Confirm model ranking:
- XGBoost should be best RMSE in all three cities.

## Notes

- SARIMAX may emit convergence warnings from `statsmodels`; this is expected and does not block output generation.
- Minor numeric differences are possible across CPU/BLAS/library versions; ranking and trend-level conclusions should remain stable.
