# Elite Sports Cars Price Prediction

A machine learning project that predicts the price of elite sports cars using regression models, based on a dataset of 5,000 vehicles with 27 features including brand, engine specs, performance metrics, and market data.

## Overview

This project explores a sports car dataset through exploratory data analysis (EDA) and compares three regression algorithms — Linear Regression, Decision Tree, and Random Forest — to predict car prices based on technical and market attributes.

## Dataset

**`Elite Sports Cars in Data.csv`** — 5,000 rows × 27 columns, including:

- **Identity:** Brand, Model, Year, Country, Condition
- **Performance:** Engine_Size, Horsepower, Torque, Weight, Top_Speed, Acceleration_0_100
- **Specs:** Fuel_Type, Drivetrain, Transmission, Fuel_Efficiency, CO2_Emissions
- **Market:** Price, Mileage, Popularity, Safety_Rating, Number_of_Owners, Market_Demand, Insurance_Cost, Production_Units
- **Engineered:** Log_Price, Log_Mileage, Modification

**Target variable:** `Price`

## Project Structure

```
ELITE-SPORTS-CARS-PRICE-PREDICTION/
├── Elite Sports Cars in Data.csv     # Dataset (5,000 rows)
├── EDA_Main.py                       # Exploratory data analysis & visualizations
├── Linear.py                         # Linear Regression model
├── Decision.py                       # Decision Tree Regressor
├── Random_forest.py                  # Random Forest Regressor
└── 3_models_Comparision.py           # Side-by-side comparison of all three models
```

## Tech Stack

- **Language:** Python 3
- **Data handling:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Machine learning:** scikit-learn (Linear Regression, Decision Tree, Random Forest)

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Running the Scripts

Each script is standalone and reads directly from the CSV in the same directory. Run them individually:

```bash
# Exploratory Data Analysis — distributions, correlations, outliers
python EDA_Main.py

# Individual models
python Linear.py
python Decision.py
python Random_forest.py

# Compare all three models side-by-side
python 3_models_Comparision.py
```

Each script will print evaluation metrics to the console and display plots interactively (matplotlib windows). If running in a headless environment, use a Jupyter notebook or add `plt.savefig(...)` calls to export plots instead of `plt.show()`.

## Methodology

1. **Preprocessing:** Categorical features are one-hot encoded (`pd.get_dummies`); the dataset is split 75/25 into train/test sets (`random_state=42` for reproducibility).
2. **Modeling:** Three regressors are trained and evaluated independently:
   - **Linear Regression** — baseline model with coefficient-based feature importance
   - **Decision Tree** (`max_depth=8`) — captures non-linear relationships
   - **Random Forest** (`n_estimators=200`, `max_depth=10`) — ensemble method for improved accuracy
3. **Evaluation metrics:** R² score, RMSE, and MAE for each model
4. **Visualizations:** Actual vs. predicted price plots, residual distributions, feature importance rankings, and a final model comparison chart

## Results

Run `3_models_Comparision.py` to generate a side-by-side comparison table and bar charts of R², RMSE, and MAE across all three models on your machine.

## License

This project is available for personal and educational use. Add a license of your choice (e.g. MIT) if you plan to open-source it.
