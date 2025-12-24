import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sns.set(style="whitegrid")  # nice clean style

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

# 6. Define & train Random Forest Regressor
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,     # you can tune this
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# 7. Predictions
y_pred = rf.predict(X_test)

# 8. Metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n=== RANDOM FOREST REGRESSOR RESULTS ===")
print(f"R²   : {r2:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
#============================================== Visualizations =================================

#============================================== Actual vs Predicted ============================
#ScatterPlot
plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest Regressor - Actual vs Predicted Price")
plt.tight_layout()
plt.show()

# =========================================== Feature importance (top 15) ========================
# BarPlot
feature_importances = pd.Series(rf.feature_importances_, index=X.columns)
feature_importances = feature_importances.sort_values(ascending=False)[:15]

plt.figure(figsize=(8,6))
sns.barplot(x=feature_importances.values, y=feature_importances.index, palette="coolwarm")
plt.title("Random Forest - Top 15 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ============================================ Distribution of Car Prices ==========================
#Histplot
plt.figure(figsize=(7,5))
sns.histplot(y, bins=30, kde=True, color="purple")
plt.title("Distribution of Car Prices")
plt.xlabel("Price")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# ============================================ Residuals (Errors) Distribution ======================
#Hist
errors = y_test - y_pred

plt.figure(figsize=(7,5))
sns.histplot(errors, bins=30, kde=True, color="orange")
plt.title("Residual (Error) Distribution")
plt.xlabel("Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ============================================== Errors vs Actual Price ===============================
#scatterplot
plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=errors, alpha=0.7, color="teal")
plt.axhline(0, color="red", linestyle="--")
plt.title("Prediction Errors vs Actual Price")
plt.xlabel("Actual Price")
plt.ylabel("Error")
plt.tight_layout()
plt.show()

# =============================================== Hexbin Density: Actual vs Predicted ====================
plt.figure(figsize=(7,5))
plt.hexbin(y_test, y_pred, gridsize=30, cmap="viridis")
plt.colorbar(label="Density")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="red", linestyle="--")
plt.title("Actual vs Predicted Price (Density View)")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.tight_layout()
plt.show()

# ===================================================== Model Performance Bar Chart ======================
#Barplot
metrics_df = pd.DataFrame({
    "Metric": ["R²", "RMSE", "MAE"],
    "Value": [r2, rmse, mae]
})

plt.figure(figsize=(6,5))
sns.barplot(x="Metric", y="Value", data=metrics_df, palette="magma")
plt.title("Random Forest - Performance Metrics")
plt.tight_layout()
plt.show()

# 16. Average Price by Brand (if Brand column exists)
if "Brand" in df.columns:
    plt.figure(figsize=(10,5))
    brand_avg = df.groupby("Brand")["Price"].mean().sort_values(ascending=False)
    sns.barplot(x=brand_avg.index, y=brand_avg.values, palette="coolwarm")
    plt.xticks(rotation=45, ha="right")
    plt.title("Average Car Price by Brand")
    plt.xlabel("Brand")
    plt.ylabel("Average Price")
    plt.tight_layout()
    plt.show()
