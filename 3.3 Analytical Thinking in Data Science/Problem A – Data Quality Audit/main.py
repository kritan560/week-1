import pandas as pd
import numpy as np
import os
import logging

# --------------------------------------------------
# Configure logging
# --------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.join(script_dir, 'assets')
os.makedirs(assets_dir, exist_ok=True)  # Ensure folder exists

log_path = os.path.join(assets_dir, "analysis.log")

logging.basicConfig(
    filename=log_path,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("===== DATA QUALITY AUDIT STARTED =====")

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
file_path = os.path.join(assets_dir, 'Titanic.csv')
df = pd.read_csv(file_path)

logging.info("Dataset loaded successfully")

print("======================================")
print("DATA QUALITY AUDIT: TITANIC DATASET")
print("======================================\n")

# --------------------------------------
# 1. Identify Missing Values
# --------------------------------------
print("1. Columns with Missing Values:")
missing = df.isnull().sum()
missing_cols = missing[missing > 0]

if len(missing_cols) == 0:
    print("No missing values found.\n")
    logging.info("No missing values found.")
else:
    print(missing_cols)
    logging.info("Missing values found:")
    for col, val in missing_cols.items():
        logging.info(f"{col}: {val}")
    print()

# --------------------------------------
# 2. Detect Suspicious / Extreme Values
# --------------------------------------
print("2. Suspicious or Extreme Values (Using IQR Method):")

numeric_cols = df.select_dtypes(include=[np.number]).columns

def detect_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = series[(series < lower) | (series > upper)]
    return outliers

outlier_report = {}

for col in numeric_cols:
    outliers = detect_outliers_iqr(df[col].dropna())
    if len(outliers) > 0:
        outlier_report[col] = len(outliers)

if len(outlier_report) == 0:
    print("No suspicious numeric outliers detected.\n")
    logging.info("No suspicious numeric outliers detected.")
else:
    for col, count in outlier_report.items():
        print(f"{col}: {count} potential outliers")
        logging.info(f"{col}: {count} potential outliers")
    print()

# --------------------------------------
# 3. Check Data Type Issues
# --------------------------------------
print("3. Data Type Check:")
print(df.dtypes)
logging.info("Column Data Types:")
for col, dtype in df.dtypes.items():
    logging.info(f"{col}: {dtype}")

print()

print("Possible Data Type Issues:")
for col in df.columns:
    if df[col].dtype == 'object':
        try:
            pd.to_numeric(df[col])
            msg = f"Column '{col}' looks numeric but is stored as object."
            print(f"⚠️ {msg}")
            logging.warning(msg)
        except:
            pass

print()

# --------------------------------------
# 4. Summary of Issues
# --------------------------------------
print("======================================")
print("SUMMARY OF IDENTIFIED ISSUES")
print("======================================")

logging.info("===== SUMMARY =====")

if len(missing_cols) > 0:
    print("\nMissing Values:")
    print(missing_cols)
    logging.info("Missing values summary:")
    for col, val in missing_cols.items():
        logging.info(f"{col}: {val}")

if len(outlier_report) > 0:
    print("\nPotential Outliers:")
    logging.info("Outlier summary:")
    for col, count in outlier_report.items():
        print(f"{col}: {count} values")
        logging.info(f"{col}: {count} values")

print("\nAudit Completed.")
logging.info("===== DATA QUALITY AUDIT COMPLETED =====")
