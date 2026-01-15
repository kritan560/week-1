# import pandas as pd
# from pathlib import Path
# import os

# # Load dataset
# script_dir = os.path.dirname(os.path.abspath(__file__))
# file_path = os.path.join(script_dir, 'assets', 'Titanic.csv')

# df = pd.read_csv(file_path)

# # 1. Number of null values in Age column
# age_null_count = df['Age'].isna().sum()
# print(f"Number of missing values in Age column: {age_null_count}")

# # 2. Drop rows with missing Age values
# rows_before = len(df)
# df_age_dropped = df.dropna(subset=['Age'])
# rows_after = len(df_age_dropped)

# # 3. Reporting
# percentage_removed = ((rows_before - rows_after) / rows_before) * 100

# print("\n--- Data Removal Summary ---")
# print(f"Rows before dropping missing Age values: {rows_before}")
# print(f"Rows after dropping missing Age values: {rows_after}")
# print(f"Percentage of data removed: {percentage_removed:.2f}%")


import pandas as pd
import os
import logging

# --------------------------------------------------
# Configure logging
# --------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
log_path = os.path.join(script_dir, 'assets', "analysis.log")

logging.basicConfig(
    filename=log_path,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
file_path = os.path.join(script_dir, 'assets', 'Titanic.csv')
df = pd.read_csv(file_path)

# --------------------------------------------------
# 1. Number of null values in Age column
# --------------------------------------------------
age_null_count = df['Age'].isna().sum()
message = f"Number of missing values in Age column: {age_null_count}"
print(message)
logging.info(message)

# --------------------------------------------------
# 2. Drop rows with missing Age values
# --------------------------------------------------
rows_before = len(df)
df_age_dropped = df.dropna(subset=['Age'])
rows_after = len(df_age_dropped)

# --------------------------------------------------
# 3. Reporting
# --------------------------------------------------
percentage_removed = ((rows_before - rows_after) / rows_before) * 100

print("\n--- Data Removal Summary ---")
logging.info("--- Data Removal Summary ---")

print(f"Rows before dropping missing Age values: {rows_before}")
logging.info(f"Rows before dropping missing Age values: {rows_before}")

print(f"Rows after dropping missing Age values: {rows_after}")
logging.info(f"Rows after dropping missing Age values: {rows_after}")

print(f"Percentage of data removed: {percentage_removed:.2f}%")
logging.info(f"Percentage of data removed: {percentage_removed:.2f}%")
