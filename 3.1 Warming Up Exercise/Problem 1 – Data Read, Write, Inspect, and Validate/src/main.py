import pandas as pd
from pathlib import Path

# ==================================================
# Locate project root
# ==================================================
ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / "assets"

if not ASSETS_DIR.exists():
    raise FileNotFoundError(f"'assets' folder not found at {ASSETS_DIR}")

# ==================================================
# Auto-detect CSV file
# ==================================================
csv_files = list(ASSETS_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV file found inside {ASSETS_DIR}")

CSV_PATH = csv_files[0]  # pick the first CSV found
print(f"Using dataset: {CSV_PATH.name}\n")

# ==================================================
# 1. Load dataset
# ==================================================
df = pd.read_csv(CSV_PATH)
print("Dataset loaded successfully.\n")

# ==================================================
# 2. Inspect DataFrame
# ==================================================
print("========== DATAFRAME INFO ==========")
df.info()
print("\n")

# (a) Object-type columns
object_columns = df.select_dtypes(include="object").columns.tolist()
print("Object-type columns:")
print(object_columns)
print("\n")

# (b) Object column analysis
print("========== OBJECT COLUMN ANALYSIS ==========")
for col in object_columns:
    print(f"Column: {col}")
    print(f"  Unique values: {df[col].nunique()}")
    print("  Top 3 most frequent values:")
    print(df[col].value_counts().head(3))
    print("-" * 45)

# (c) Missing values count
print("\n========== MISSING VALUES (COUNT) ==========")
print(df.isna().sum())

# (d) Missing values percentage
print("\n========== MISSING VALUES (PERCENTAGE) ==========")
print((df.isna().mean() * 100).round(2))

# ==================================================
# 3. Drop object columns
# ==================================================
df_numeric = df.drop(columns=object_columns)

OUTPUT_PATH = ASSETS_DIR / "bank_numericdata.csv"
df_numeric.to_csv(OUTPUT_PATH, index=False)

print(f"\nNumeric-only dataset saved as: {OUTPUT_PATH}")

# Verify no object columns
print("\n========== DATA TYPES (NUMERIC DATASET) ==========")
print(df_numeric.dtypes)

# ==================================================
# 4. Reload numeric dataset & stats
# ==================================================
df_numeric_loaded = pd.read_csv(OUTPUT_PATH)

print("\n========== SUMMARY STATISTICS ==========")
print(df_numeric_loaded.describe())

rows, cols = df_numeric_loaded.shape
print(f"\nNumber of rows: {rows}")
print(f"Number of columns: {cols}")

zero_variance_columns = df_numeric_loaded.columns[
    df_numeric_loaded.nunique() == 1
].tolist()

print("\n========== ZERO VARIANCE COLUMNS ==========")
if zero_variance_columns:
    print(zero_variance_columns)
else:
    print("No zero-variance columns found.")

print("\n✅ ALL TASKS COMPLETED SUCCESSFULLY")
