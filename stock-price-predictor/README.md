# 📈 Stock Price Predictor (Next-Day Close)

## Task Objective
Use historical stock data to predict the next day’s closing price.

## Dataset
- Yahoo Finance stock data via `yfinance`

## Models Applied
- Linear Regression
- Random Forest Regressor

## Evaluation Metrics
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

## Key Results & Findings
- Random Forest typically yields better R² than Linear Regression.
- Lagged close prices and moving averages are strong predictors.
- Predictions are uncertain — **for educational use only**.

## Files
- `Stock_Price_Predictor.ipynb` — Full notebook with feature engineering, training, and evaluation.