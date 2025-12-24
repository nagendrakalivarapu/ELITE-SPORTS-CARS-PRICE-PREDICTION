import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# 1. Load data
df = pd.read_csv("Elite Sports Cars in Data.csv")

print("First 5 rows:")
print(df.head())
print("\nColumns:")
print(df.columns)

# 2. Set target column (Price)
TARGET = "Price"

# 3. Split features and target
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# 4. Encode categorical features using One-Hot Encoding

X = pd.get_dummies(X, drop_first=True)

print("\nShape of features after encoding:", X.shape)

# 5. Train–test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 6. Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,        # you can tune this
        random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,   # number of trees
        max_depth=10,       # you can tune this
        random_state=42
    )
}

results = []

# 7. Train, predict, and evaluate each model
for name, model in models.items():
    print("\n============================")
    print(f"Training Model: {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"{name} - R²:  {r2:.4f}")
    print(f"{name} - RMSE: {rmse:.4f}")
    print(f"{name} - MAE:  {mae:.4f}")

    results.append({
        "Model": name,
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae
    })

# 8. Summary table
results_df = pd.DataFrame(results)
print("\n\n=== MODEL COMPARISON ===")
print(results_df)

# 9. Simple visualization of R² scores

plt.figure(figsize=(8,5))
sns.barplot(data=results_df, x="Model", y="R2", palette="viridis")

plt.title("Model Comparison - R² Score")
plt.ylabel("R²")
plt.ylim(0, 1)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


# 10. Optional: visualize RMSE

plt.figure(figsize=(8,5))
sns.barplot(data=results_df, x="Model", y="RMSE", palette="magma")

plt.title("Model Comparison - RMSE")
plt.ylabel("RMSE")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


# 11. Optional: visualize MAE

plt.figure(figsize=(8,5))
sns.barplot(data=results_df, x="Model", y="MAE", palette="coolwarm")

plt.title("Model Comparison - MAE")
plt.ylabel("MAE")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
