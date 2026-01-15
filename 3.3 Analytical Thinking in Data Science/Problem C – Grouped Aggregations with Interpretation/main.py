import pandas as pd
import os

# ---------------------------------------
# Load dataset safely
# ---------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "assets", "Titanic.csv")

df = pd.read_csv(file_path)

print("======================================")
print("GROUPED SURVIVAL ANALYSIS - TITANIC")
print("======================================\n")

# ---------------------------------------
# 1. Survival Rate by Passenger Class
# ---------------------------------------
survival_by_class = df.groupby("Pclass")["Survived"].mean()

print("1. Survival Rate by Passenger Class (Pclass):")
print(survival_by_class.to_frame(name="Survival Rate"))
print()

# ---------------------------------------
# 2. Survival Rate by Sex
# ---------------------------------------
survival_by_sex = df.groupby("Sex")["Survived"].mean()

print("2. Survival Rate by Sex:")
print(survival_by_sex.to_frame(name="Survival Rate"))
print()

# ---------------------------------------
# 3. Survival Rate by Passenger Class AND Sex
# ---------------------------------------
survival_by_class_sex = df.groupby(["Pclass", "Sex"])["Survived"].mean()

print("3. Survival Rate by Passenger Class and Sex:")
print(survival_by_class_sex.to_frame(name="Survival Rate"))
print()

print("Analysis Completed.")
