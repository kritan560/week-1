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
# 1. Mean survival rate grouped by Sex
# --------------------------------------------------
survival_by_gender = df.groupby('Sex')['Survived'].mean()

print("\n--- Mean Survival Rate by Gender ---")
print(survival_by_gender)
logging.info("Mean Survival Rate by Gender:")
logging.info(f"\n{survival_by_gender}")

# --------------------------------------------------
# 2. Visualization: Survival distribution by gender
# --------------------------------------------------
plt.figure()
survival_by_gender.plot(kind='bar')
plt.title('Mean Survival Rate by Gender')
plt.xlabel('Gender')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
