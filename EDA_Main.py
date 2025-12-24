import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 1. Load Data
# ==============================
df = pd.read_csv("Elite Sports Cars in Data.csv")

print(" Shape of Dataset:", df.shape)
print("\n Columns:\n", df.columns)
print("\n First 5 Rows:")
print(df.head())

# ==============================
# 2. Basic Info
# ==============================
print("\n Dataset Info:")
print(df.info())

print("\n Missing Values:")
print(df.isnull().sum())

# ==============================
# 3. Descriptive Statistics
# ==============================
print("\n Statistical Summary:")
print(df.describe(include='all'))

# Extra statistical functions
print("\n Mean:\n", df.select_dtypes(include=np.number).mean())
print("\n Median:\n", df.select_dtypes(include=np.number).median())
print("\n Mode:\n", df.mode().iloc[0])
print("\n Skewness:\n", df.select_dtypes(include=np.number).skew())
print("\n Kurtosis:\n", df.select_dtypes(include=np.number).kurt())

# ==============================
# 4. Color Theme
# ==============================
sns.set_palette("viridis")
plt.style.use("ggplot")

# ==============================
# 5. Visualizations
# ==============================

# Numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns

# --- Distribution Plots ---
for col in numeric_cols:
    plt.figure(figsize=(8,5))
    sns.histplot(df[col], kde=True, color="purple")
    plt.title(f"Distribution of {col}", fontsize=15)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

# --- Count Plots for Categorical Columns ---
cat_cols = df.select_dtypes(include=['object']).columns

for col in cat_cols:
    plt.figure(figsize=(8,5))
    sns.countplot(x=df[col], palette="viridis")
    plt.title(f"Count Plot of {col}", fontsize=15)
    plt.xticks(rotation=45)
    plt.show()

# ==============================
# 6. Correlation Heatmap (Fixed)
# ==============================
numeric_data = df.select_dtypes(include=[np.number])

plt.figure(figsize=(10,6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", linewidths=.5)
plt.title("Correlation Heatmap", fontsize=16)
plt.show()


# ==============================
# 7. Boxplots for Outliers
# ==============================
for col in numeric_cols:
    plt.figure(figsize=(7,3))
    sns.boxplot(data=df, x=col, color="teal")
    plt.title(f"Boxplot of {col} (Outliers Check)")
    plt.show()
