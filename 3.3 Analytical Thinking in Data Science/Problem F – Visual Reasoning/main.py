import pandas as pd
import matplotlib.pyplot as plt
import os

# ---------------------------------------
# Load dataset safely
# ---------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "assets", "Titanic.csv")

df = pd.read_csv(file_path)

# Drop missing Age values for clarity
df_clean = df.dropna(subset=["Age"])

# ---------------------------------------
# 1. Survival Probability vs Age (Binned)
# ---------------------------------------
age_bins = pd.cut(df_clean["Age"], bins=10)
survival_by_age = df_clean.groupby(age_bins)["Survived"].mean()

plt.figure()
survival_by_age.plot(kind="line")
plt.xlabel("Age Groups")
plt.ylabel("Survival Probability")
plt.title("Survival Probability vs Age")
plt.show()

# ---------------------------------------
# 2. Survival Probability vs Passenger Class
# ---------------------------------------
survival_by_class = df.groupby("Pclass")["Survived"].mean()

plt.figure()
survival_by_class.plot(kind="bar")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Probability")
plt.title("Survival Probability vs Passenger Class")
plt.show()
