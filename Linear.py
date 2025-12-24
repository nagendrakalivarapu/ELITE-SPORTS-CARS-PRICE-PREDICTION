import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Load data
df = pd.read_csv("Elite Sports Cars in Data.csv")

print("First 5 rows:")
print(df.head())
print("\nColumns:")
print(df.columns)

# 2. Target column
TARGET = "Price"

# 3. Features / target split
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# 4. One-Hot Encode categorical features
X = pd.get_dummies(X, drop_first=True)
print("\nShape of features after encoding:", X.shape)

# 5. Train–test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 6. Define & train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# 7. Predictions
y_pred = lr.predict(X_test)

# 8. Metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n=== LINEAR REGRESSION RESULTS ===")
print(f"R²   : {r2:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")

#============================================================ Visualizations ===================================================

plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7)
# =============================== 1.Actual vs Predicted ======================
# Regression line
m, b = np.polyfit(y_test, y_pred, 1)
x_line = np.linspace(y_test.min(), y_test.max(), 100)
y_line = m * x_line + b
plt.plot(x_line, y_line, linewidth=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Linear Regression - Actual vs Predicted Price")
plt.tight_layout()
plt.show()

#================================== 2.Scatterplot ======================================
# Residuals
residuals = y_test - y_pred

plt.figure(figsize=(7,5))
sns.scatterplot(x=y_pred, y=residuals, alpha=0.7)
plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Predicted Price")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()

#====================================3.Histogram =======================================
plt.figure(figsize=(7,5))
sns.histplot(residuals, bins=30, kde=True)

plt.title("Residual Error Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

#================================== 4.Line chart ========================================
# Sort for visualization
sorted_idx = np.argsort(y_test.values)
y_test_sorted = y_test.values[sorted_idx]
y_pred_sorted = y_pred[sorted_idx]

plt.figure(figsize=(9,5))
plt.plot(y_test_sorted, label="Actual Price", linewidth=2)
plt.plot(y_pred_sorted, label="Predicted Price", linestyle="--")

plt.title("Actual vs Predicted Price (Sorted)")
plt.xlabel("Sample Index")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

#================================== 5.Bar chart ========================================
# Coefficients (importance)
coefficients = pd.Series(lr.coef_, index=X.columns)
important_features = coefficients.abs().sort_values(ascending=False).head(15)

plt.figure(figsize=(9,6))
sns.barplot(x=important_features.values, y=important_features.index, palette="coolwarm")
plt.title("Top 15 Important Features (Linear Regression Coefficients)")
plt.xlabel("Coefficient Magnitude")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
#-------------------------------Detailed-----------------------------------
# Visualization	                              Purpose
# Scatter + Regression line	Model             fit
# Residual plot	                              Error pattern
# Error histogram	                          Bias detection
# Actual vs predicted line	                  Trend
# Feature importance	                      Explainable AI