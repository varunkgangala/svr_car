# Car Price Prediction Using SVR

A Streamlit web application that predicts the selling price of used cars using Support Vector Regression (SVR).

## Features

- Data preprocessing and feature engineering
- Exploratory Data Analysis (EDA)
- Support Vector Regression model
- Hyperparameter tuning with GridSearchCV
- Model evaluation using MAE, MSE, RMSE and R² Score
- Interactive Streamlit dashboard
- Real-time car price prediction

## Dataset

Dataset: CAR_DETAILS_FROM_CAR_DEKHO.csv

Features:
- name
- year
- km_driven
- fuel
- seller_type
- transmission
- owner

Target:
- selling_price

## Project Structure

```text
car_price_svr/
│
├── app.py
├── data/
├── models/
├── src/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app.py
```

## Model

- Algorithm: Support Vector Regression (SVR)
- Kernel: RBF
- Feature Scaling: StandardScaler
- Hyperparameter Tuning: GridSearchCV

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit

## Author

Varun Kumar