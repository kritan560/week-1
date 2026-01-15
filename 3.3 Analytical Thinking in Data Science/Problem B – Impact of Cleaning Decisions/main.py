import pandas as pd
import numpy as np
import os

# ---------------------------------------
# Load dataset safely
# ---------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "assets", "Titanic.csv")

df = pd.read_csv(file_path)

print("======================================")
print("MISSING VALUE STRATEGY COMPARISON: AGE")
print("======================================\n")

# ---------------------------------------
# Strategy 1: Drop rows with missing Age
# ---------------------------------------
df_dropped = df.dropna(subset=["Age"])
mean_survival_drop = df_dropped["Survived"].mean()

print("1. Strategy: Drop Missing Age Rows")
print(f"Total rows after dropping: {len(df_dropped)}")
print(f"Mean Survival Rate: {mean_survival_drop:.4f}\n")

# ---------------------------------------
# Strategy 2: Impute missing Age with median
# ---------------------------------------
df_imputed = df.copy()
median_age = df_imputed["Age"].median()
df_imputed["Age"] = df_imputed["Age"].fillna(median_age)

mean_survival_impute = df_imputed["Survived"].mean()

print("2. Strategy: Median Imputation for Age")
print(f"Median Age Used: {median_age}")
print(f"Total rows after imputation: {len(df_imputed)}")
print(f"Mean Survival Rate: {mean_survival_impute:.4f}\n")

# ---------------------------------------
# Comparison
# ---------------------------------------
print("======================================")
print("COMPARISON OF RESULTS")
print("======================================")

difference = abs(mean_survival_drop - mean_survival_impute)

print(f"Survival Rate (Dropped):  {mean_survival_drop:.4f}")
print(f"Survival Rate (Imputed):  {mean_survival_impute:.4f}")
print(f"Absolute Difference:      {difference:.4f}\n")

# ---------------------------------------
# Interpretation
# ---------------------------------------
print("======================================")
print("INTERPRETATION")
print("======================================")

print("Dropping rows assumes missing Age values are random and unbiased.")
print("Median imputation assumes missing values resemble the typical passenger.")
print("Imputation preserves dataset size; dropping reduces it.\n")

print("Analysis Completed.")
