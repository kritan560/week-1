import pandas as pd
import os

# ---------------------------------------
# Load dataset safely
# ---------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "assets", "Titanic.csv")

df = pd.read_csv(file_path)

print("======================================")
print("FEATURE ENGINEERING: FAMILY SIZE")
print("======================================\n")

# ---------------------------------------
# 1. Create FamilySize Feature
# ---------------------------------------
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

print("New Feature 'FamilySize' Added:")
print(df[["SibSp", "Parch", "FamilySize"]].head())
print()

# ---------------------------------------
# 2. Categorize Family Size
# ---------------------------------------
def categorize_family(size):
    if size == 1:
        return "Alone"
    elif 2 <= size <= 4:
        return "Small Family"
    else:
        return "Large Family"

df["FamilyGroup"] = df["FamilySize"].apply(categorize_family)

print("Family Group Categories:")
print(df["FamilyGroup"].value_counts())
print()

# ---------------------------------------
# 3. Survival Rate by Family Group
# ---------------------------------------
survival_by_family_group = df.groupby("FamilyGroup")["Survived"].mean()

print("======================================")
print("SURVIVAL RATE BY FAMILY GROUP")
print("======================================")

print(survival_by_family_group.to_frame(name="Survival Rate"))
print()

print("Analysis Completed.")
