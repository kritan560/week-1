import pandas as pd
import numpy as np
import os

# Load the dataset
# Assuming file structure: project/assets/medical_student.csv
try:
    # df = pd.read_csv('C:\\Users\\krita\\OneDrive\\Documents\\MScIT\\Courses\\6th Session\\AIM 601 Data Science\\Lab\\week 1\\Problem 2 – Data Imputation and Data Integrity\\assets\\medical_students_dataset.csv')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, 'assets', 'medical_students_dataset.csv')
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    # Try alternative path if file not found
    df = pd.read_csv('medical_student.csv')
    print("Dataset loaded from current directory!")

# 1. Inspect dataset structure
print("\n" + "="*60)
print("1. DATASET STRUCTURE")
print("="*60)

print(f"Dataset shape: {df.shape}")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset info:")
print(df.info())
print("\nColumn names:")
print(df.columns.tolist())
print("\nSummary statistics:")
print(df.describe(include='all'))

# 2. Identify columns with missing values
print("\n" + "="*60)
print("2. MISSING VALUES ANALYSIS")
print("="*60)

# Calculate missing values
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100

# Create a summary DataFrame
missing_summary = pd.DataFrame({
    'Missing_Count': missing_values,
    'Missing_Percentage': missing_percentage
})

# Filter only columns with missing values
missing_summary = missing_summary[missing_summary['Missing_Count'] > 0]

print("Columns with missing values:")
if len(missing_summary) > 0:
    print(missing_summary.sort_values('Missing_Percentage', ascending=False))
    print(f"\nTotal missing values in entire dataset: {df.isnull().sum().sum()}")
    
    # Visual representation
    print("\nMissing values heatmap (True = missing):")
    # Print first 20 rows for visualization
    missing_heatmap = df.isnull().head(20)
    for col in missing_heatmap.columns:
        if missing_heatmap[col].any():
            print(f"{col}: " + "".join(["█" if x else "░" for x in missing_heatmap[col].values]))
else:
    print("No missing values found in the dataset!")

# 3. Handle missing values using different imputation strategies
print("\n" + "="*60)
print("3. HANDLING MISSING VALUES")
print("="*60)

# Create a copy for each imputation strategy
df_mean_median = df.copy()
df_ffill_bfill = df.copy()
df_constant = df.copy()

# Analyze column types to decide imputation methods
print("Column data types and unique values:")
for column in df.columns:
    print(f"{column}:")
    print(f"  Data type: {df[column].dtype}")
    print(f"  Unique values: {df[column].nunique()}")
    if df[column].dtype in ['int64', 'float64']:
        print(f"  Range: {df[column].min():.2f} to {df[column].max():.2f}")
    print()

# Apply different imputation strategies
for column in df.columns:
    if df[column].isnull().sum() > 0:
        print(f"\n--- Handling missing values in '{column}' ---")
        
        # STRATEGY 1: Mean/Median/Mode imputation
        if df[column].dtype in ['int64', 'float64']:
            # For numerical columns, use median if skewed, mean if normal
            if abs(df[column].skew()) > 1:  # If skewed
                impute_value = df[column].median()
                method = "median (skewed data)"
            else:
                impute_value = df[column].mean()
                method = "mean (normal distribution)"
            df_mean_median[column] = df_mean_median[column].fillna(impute_value)
            print(f"Strategy 1: Filled with {method}: {impute_value:.2f}")
        else:
            # For categorical columns, use mode
            impute_value = df[column].mode()[0] if not df[column].mode().empty else 'Unknown'
            df_mean_median[column] = df_mean_median[column].fillna(impute_value)
            print(f"Strategy 1: Filled with mode: '{impute_value}'")
        
        # STRATEGY 2: Forward-fill/Backward-fill
        # Use forward-fill first, then backward-fill for remaining
        df_ffill_bfill[column] = df_ffill_bfill[column].ffill().bfill()
        print(f"Strategy 2: Used forward-fill then backward-fill")
        
        # STRATEGY 3: Constant value imputation
        if df[column].dtype in ['int64', 'float64']:
            constant_value = -1  # Special value for numerical
            justification = "Special marker for missing numerical data"
        elif df[column].dtype == 'object':
            constant_value = 'Not Available'
            justification = "Clear indicator of missing categorical data"
        else:
            constant_value = 'Unknown'
            justification = "Generic placeholder for missing data"
        
        df_constant[column] = df_constant[column].fillna(constant_value)
        print(f"Strategy 3: Filled with constant: '{constant_value}'")
        print(f"  Justification: {justification}")

# 4. Check for duplicate rows
print("\n" + "="*60)
print("4. DUPLICATE ROWS ANALYSIS")
print("="*60)

duplicate_count = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicate_count}")

if duplicate_count > 0:
    print("\nSample duplicate rows (first 5):")
    duplicates = df[df.duplicated(keep=False)]
    print(duplicates.head())
    
    # Remove duplicates (keeping first occurrence)
    df_clean = df_mean_median.drop_duplicates()  # Using mean/median imputed version
    
    print(f"\nAfter removing duplicates:")
    print(f"Rows before: {df_mean_median.shape[0]}")
    print(f"Rows after: {df_clean.shape[0]}")
    print(f"Duplicates removed: {df_mean_median.shape[0] - df_clean.shape[0]}")
else:
    df_clean = df_mean_median.copy()
    print("No duplicate rows found.")

# 5. Final verification and reporting
print("\n" + "="*60)
print("5. FINAL DATASET STATUS")
print("="*60)

# Check if missing values remain
remaining_missing = df_clean.isnull().sum().sum()
if remaining_missing == 0:
    print("✓ No missing values remain in the cleaned dataset.")
else:
    print(f"⚠ Warning: {remaining_missing} missing values still exist.")
    missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
    print(f"  Columns with missing values: {missing_cols}")

# Report final shape
print(f"\nFinal dataset shape: {df_clean.shape}")
print(f"Number of rows: {df_clean.shape[0]}")
print(f"Number of columns: {df_clean.shape[1]}")

# Summary of cleaning process
print("\n" + "="*60)
print("CLEANING PROCESS SUMMARY")
print("="*60)

initial_shape = df.shape
final_shape = df_clean.shape

print(f"Initial dataset: {initial_shape[0]} rows, {initial_shape[1]} columns")
print(f"Final dataset: {final_shape[0]} rows, {final_shape[1]} columns")
print(f"Total missing values handled: {df.isnull().sum().sum()}")
print(f"Duplicate rows removed: {initial_shape[0] - final_shape[0]}")

# Save cleaned dataset (optional)
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, 'assets', 'medical_students_cleaned_dataset.csv')
df_clean.to_csv(file_path, index=False)
print(f"\n✓ Cleaned dataset saved as '{file_path}'")

# Compare different imputation strategies
print("\n" + "="*60)
print("IMPUTATION STRATEGIES COMPARISON")
print("="*60)

print("Summary of different approaches:")
print("1. Mean/Median/Mode Imputation:")
print("   - Used for: df_mean_median")
print("   - Pros: Maintains overall distribution for numerical data")
print("   - Cons: May reduce variance in the data")

print("\n2. Forward-fill/Backward-fill:")
print("   - Used for: df_ffill_bfill")
print("   - Pros: Good for time-series or ordered data")
print("   - Cons: May introduce temporal bias")

print("\n3. Constant Value Imputation:")
print("   - Used for: df_constant")
print("   - Pros: Clearly identifies imputed values")
print("   - Cons: May create artificial patterns")

# Display final dataset sample
print("\n" + "="*60)
print("SAMPLE OF CLEANED DATASET")
print("="*60)
print(df_clean.head(10))