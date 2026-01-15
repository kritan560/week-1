import pandas as pd
import matplotlib.pyplot as plt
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
# 1. Create five quantile-based age groups
# --------------------------------------------------
df = df.dropna(subset=['Age'])  # required for quantile binning
df['AgeGroup'] = pd.qcut(df['Age'], q=5)

print("\n--- Age Groups (Quantile-based) ---")
print(df['AgeGroup'].value_counts().sort_index())
logging.info("Age groups created using quantiles.")

# --------------------------------------------------
# 2. Mean survival rates by Pclass and AgeGroup
# --------------------------------------------------
survival_pclass_age = df.groupby(['Pclass', 'AgeGroup'])['Survived'].mean().unstack()

print("\n--- Mean Survival Rates by Passenger Class and Age Group ---")
print(survival_pclass_age)
logging.info("Mean survival rates by Pclass and AgeGroup:")
logging.info(f"\n{survival_pclass_age}")

# --------------------------------------------------
# 3. Visualization: Heatmap using matplotlib
# --------------------------------------------------
plt.figure()
plt.imshow(survival_pclass_age, aspect='auto')
plt.colorbar(label='Survival Rate')

plt.xticks(
    ticks=range(len(survival_pclass_age.columns)),
    labels=[str(col) for col in survival_pclass_age.columns],
    rotation=45
)
plt.yticks(
    ticks=range(len(survival_pclass_age.index)),
    labels=survival_pclass_age.index
)

plt.xlabel('Age Group')
plt.ylabel('Passenger Class')
plt.title('Survival Rates by Passenger Class and Age Group')

plt.tight_layout()
plt.show()
