## Store Sales - Time Series Forecasting

## Context
Forecasts aren’t just for meteorologists. Governments forecast economic growth. Scientists attempt to predict the future population. And businesses forecast product demand—a common task of professional data scientists. Forecasts are especially relevant to brick-and-mortar grocery stores, which must dance delicately with how much inventory to buy. Predict a little over, and grocers are stuck with overstocked, perishable goods. Guess a little under, and popular items quickly sell out, leading to lost revenue and upset customers. More accurate forecasting, thanks to machine learning, could help ensure retailers please customers by having just enough of the right products at the right time.

## Comprehensive forecasting pipeline featuring:

- Lag features & rolling statistics
- Store-family level aggregations
- LightGBM with Optuna hyperparameter tuning
- Prophet for seasonal patterns
- Intelligent model blending

## Technology stack

- Python 3.10
- pandas, numpy
- scikit-learn
- lightgbm 4.6.0

## Installation
1. Clone the repository
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `source venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
4. Install the dependencies: `pip install -r requirements.txt`

## Data

The main dataset is too large for GitHub (>100MB).

Kaggle Dataset: [(https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)]

## Author

Asya, [(https://www.kaggle.com/asyaaatru)], nastyatru@mail.ru
