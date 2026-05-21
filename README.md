# PM2.5 Air Quality Forecasting

**Long-Term PM2.5 Prediction for Beijing, New Delhi, and Kathmandu (2017-2030)**

[![Status](https://img.shields.io/badge)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-red)]()
[![XGBoost](https://img.shields.io/badge/XGBoost-brightgreen)]()

---

##  Project Summary

This project forecasts PM2.5 air pollution levels using machine learning. We compared four models across three cities and generated predictions through 2030.

**Key Result**: **XGBoost won decisively**, achieving about 19-45% better RMSE than deep learning alternatives.

### Quick Stats

| Metric | Value |
|--------|-------|
| **Cities** | Beijing, New Delhi, Kathmandu |
| **Historical Data** | 2017-2025 (8+ years) |
| **Test Period** | Jan 2024 - March 2025 |
| **Forecast Period** | 2026-2030 |
| **Models Compared** | XGBoost, LSTM, iTransformer, SARIMAX |
| **Best Model** | XGBoost (RMSE: 13.7-36.8 μg/m³) |

---

##  Repository Structure

```
DataAnalysis/
â”œâ”€â”€ documentation.md              
â”œâ”€â”€ README.md                     
â”œâ”€â”€ requirements.txt
â”‚
â”œâ”€â”€ Data/                         # Prepared datasets
â”‚   â”œâ”€â”€ Beijing_Ready.csv
â”‚   â”œâ”€â”€ NewDelhi_Ready.csv
â”‚   â””â”€â”€ Kathmandu_Ready.csv
â”‚
â”œâ”€â”€ 01_Data/01_Raw/              # Original + future weather
â”‚   â””â”€â”€ Prediction_files/        # 2026-2030 scenarios
â”‚
â”œâ”€â”€ Results/                      # All outputs
â”‚   â”œâ”€â”€ Model_Comparison_PyTorch.csv
â”‚   â”œâ”€â”€ PyTorch_Dashboard.png
â”‚   â”œâ”€â”€ Comprehensive_Analysis_PyTorch.png
â”‚   â”œâ”€â”€ [City]_Annual_Forecasts_2026_2030.png
â”‚   â””â”€â”€ Forecast_2026_2030_LongTerm.png
â”‚                
â”œâ”€â”€ pm25_forecasting_pytorch.py     # Python code
â”œâ”€â”€ generate_future_forecasts.py
â”œâ”€â”€ prepare_data_march2025.py
â”œâ”€â”€ view_results_pytorch.py
â””â”€â”€ create_comprehensive_plots.py
```

---

##  Quick Start

### 1. Setup Environment

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Run Analysis

```bash
# Data preparation
python prepare_data_march2025.py

# Model training & validation (2024-2025)
python pm25_forecasting_pytorch.py

# Future forecasting (2026-2030)
python generate_future_forecasts.py

# View results
python view_results_pytorch.py
```

---

## ðŸ“Š Results at a Glance

### Model Performance (Test Set: 2024-2025)

| City | XGBoost | LSTM | iTransformer | SARIMAX |
|------|---------|------|--------------|---------|
| **Beijing** | **28.84** ⭐ | 41.80 | 44.69 | 108.62 |
| **New Delhi** | **36.83** ⭐ | 45.62 | 50.51 | 166.99 |
| **Kathmandu** | **13.70** ⭐ | 24.82 | 29.32 | 35.44 |

*RMSE values in μg/m³. Lower is better.*

### 2026-2030 Forecasts

| City | Predicted Mean PM2.5 | Peak Level | Trend |
|------|---------------------|------------|-------|
| Beijing | 114.49 μg/m³ | 166.34 μg/m³ | Stable-to-slight decline |
| New Delhi | 200.08 μg/m³ | 353.75 μg/m³ | Persistently high |
| Kathmandu | 101.24 μg/m³ | 168.62 μg/m³ | Moderate decline with seasonal spikes |

---

##  Methodology

**Training**: 2017-2023 (7 years)  
**Testing**: 2024-March 2025 (15 months)  
**Features**: Weather (Temp, Wind, Humidity, Precip) + Temporal encoding + Lag features

### Models

1. **XGBoost**: 500 trees, 30 features (weather + lags + rolling stats)
2. **LSTM**: 3-layer PyTorch model, 30-day lookback
3. **iTransformer**: 2-layer transformer with attention, 30-day lookback
4. **SARIMAX**: Seasonal ARIMA with exogenous weather variables

---

##  Documentation

**For complete details, see [final_documentation.md](Documentation/final_documentation.md)**

The full documentation includes:
- Detailed methodology
- Data preprocessing steps
- Model architectures
- Performance analysis
- Forecasting interpretation
- Limitations and caveats
- Future recommendations
- Reviewer runbook: [reproducibility.md](reproducibility.md)

---

## Key Visualizations

All plots are in the `Results/` folder:

- **PyTorch_Dashboard.png**: 3Ã—3 grid showing performance + test data
- **Comprehensive_Analysis_PyTorch.png**: Full multi-panel comparison
- **[City]_Annual_Forecasts_2026_2030.png**: Year-by-year breakdowns
- **Forecast_2026_2030_LongTerm.png**: 5-year trend for all cities
- **Results/Metrics/*_SHAP_Compact.csv**: compact feature attribution tables (mean absolute SHAP)

---

## Tech Stack

- **Python 3.13**
- **PyTorch 2.9** (LSTM, iTransformer)
- **XGBoost 2.0+**
- **statsmodels** (SARIMAX)
- **pandas, numpy, matplotlib, seaborn**

---

## Key Findings

1. **XGBoost dominates** all cities by about 19-45% versus deep-learning alternatives
2. **Lag features matter most**: Yesterday's pollution is the best predictor
3. **Deep learning underperformed**: LSTM/iTransformer good but not better than XGBoost
4. **SARIMAX underperformed**: about 2.6-4.5x worse RMSE than XGBoost
5. **Seasonal patterns preserved**: Winter spikes and summer troughs correctly forecast

---

## Contributors

- Nilima Shrestha - [nili373ma@gmail.com](mailto:nili373ma@gmail.com)
- Aayush Acharya - [acharyaaayush2k4@gmail.com](mailto:acharyaaayush2k4@gmail.com)

---

## ðŸ“„ License

This project is for educational and research purposes.

---

## ðŸ”— Repository

**GitHub**: [nilima-sth/AQI-Prediction](https://github.com/nilima-sth/AQI-Prediction)

---

## Important Note

**March 2025 Cutoff**: Test data limited to March 31, 2025 due to Kathmandu data quality constraints. This ensures scientific integrity across all cities.

---

**Last Updated**: May 21, 2026  
**Recommended Model**: XGBoost with lag features


# Models Directory

Contains trained model weights, checkpoints, and configurations.

## Subdirectories:
- `weights/` - Final trained model files (.h5, .pkl, .json)
- `training_checkpoints/` - Intermediate checkpoints during training

## Models:
1. XGBoost - Gradient boosting for non-linear patterns
2. ARIMA/SARIMA - Statistical baseline with seasonality
3. Bi-LSTM - Recurrent neural network for sequences
4. iTransformer - Transformer architecture for multivariate time series

