import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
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

# 6. Define & train Decision Tree Regressor
dt = DecisionTreeRegressor(
    max_depth=8,         # you can change / tune this
    random_state=42
)
dt.fit(X_train, y_train)

# 7. Predictions
y_pred = dt.predict(X_test)

# 8. Metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n=== DECISION TREE REGRESSOR RESULTS ===")
print(f"R²   : {r2:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")

# ==============================================VISUALIZATION===============================================================
sns.set(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (8,5)

# ================== 1. PRICE DISTRIBUTION ==================
plt.figure()
sns.histplot(y, bins=30, kde=True, color="purple")
plt.title("Distribution of Car Prices")
plt.xlabel("Price")
plt.ylabel("Count")
plt.show()
plt.figure()
sns.boxplot(x=y, color="skyblue")
plt.title("Car Price Distribution (Box Plot)")
plt.xlabel("Price")
plt.show()


# ================== 2. ACTUAL vs PREDICTED ==================
#scatter
plt.figure()
sns.scatterplot(x=y_test, y=y_pred, color="blue", alpha=0.7)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="red", linestyle="--")   # perfect prediction line
plt.title("Actual vs Predicted Price")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()
#scatter
errors = y_test - y_pred

plt.figure()
plt.scatter(y_test, errors, color="orange", alpha=0.7)
plt.axhline(0, color='black', linestyle='--')
plt.title("Prediction Errors vs Actual Price")
plt.xlabel("Actual Price")
plt.ylabel("Error")
plt.show()
#Bubble
errors = abs(y_test - y_pred)

plt.figure()
plt.scatter(y_test, y_pred, s=errors/1000, alpha=0.6, c=errors, cmap="coolwarm")
plt.colorbar(label="Magnitude of Error")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="black", linestyle="--")
plt.title("Bubble Chart: Prediction Error Magnitude")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()

# ================== 3. ERROR DISTRIBUTION ==================
#Histogram
errors = y_test - y_pred

plt.figure()
sns.histplot(errors, bins=30, kde=True, color="orange")
plt.title("Prediction Error Distribution")
plt.xlabel("Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.show()

