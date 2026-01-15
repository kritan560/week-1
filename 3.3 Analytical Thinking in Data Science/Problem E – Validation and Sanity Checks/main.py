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
print("VALIDATION OF ANALYTICAL RESULTS")
print("======================================\n")

violations = []

# ---------------------------------------
# 1. Compute some survival rates
# ---------------------------------------
survival_by_class = df.groupby("Pclass")["Survived"].mean()
survival_by_sex = df.groupby("Sex")["Survived"].mean()

# Combine all survival rates into one list for checking
all_survival_rates = pd.concat([survival_by_class, survival_by_sex])

# ---------------------------------------
# 2. Verify survival rates are between 0 and 1
# ---------------------------------------
print("1. Checking survival rate bounds (0 ≤ rate ≤ 1)...")

invalid_rates = all_survival_rates[(all_survival_rates < 0) | (all_survival_rates > 1)]

if len(invalid_rates) == 0:
    print("✅ All survival rates are between 0 and 1.\n")
else:
    print("❌ Invalid survival rates detected:")
    print(invalid_rates)
    violations.append("Some survival rates are outside the range [0, 1].")
    print()

# ---------------------------------------
# 3. One-hot encode categorical columns
# ---------------------------------------
categorical_cols = ["Sex", "Embarked"]
df_encoded = pd.get_dummies(df, columns=categorical_cols)

# ---------------------------------------
# 4. Verify one-hot encoded columns are binary
# ---------------------------------------
print("2. Checking one-hot encoded columns for binary values (0 or 1)...")

encoded_cols = [col for col in df_encoded.columns if any(col.startswith(c) for c in categorical_cols)]

non_binary_columns = []

for col in encoded_cols:
    unique_vals = df_encoded[col].dropna().unique()
    if not set(unique_vals).issubset({0, 1}):
        non_binary_columns.append(col)

if len(non_binary_columns) == 0:
    print("✅ All one-hot encoded columns contain only 0 and 1.\n")
else:
    print("❌ Non-binary values detected in:")
    print(non_binary_columns)
    violations.append("Some one-hot encoded columns contain values other than 0 or 1.")
    print()

# ---------------------------------------
# 5. Report violations
# ---------------------------------------
print("======================================")
print("VALIDATION REPORT")
print("======================================")

if len(violations) == 0:
    print("No violations found. All validation checks passed ✅")
else:
    print("Violations detected:")
    for v in violations:
        print(f"- {v}")

print("\nValidation Completed.")
