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
# 1. Survival rates grouped by Sex and Embarked
# --------------------------------------------------
survival_sex_embarked = df.groupby(['Embarked', 'Sex'])['Survived'].mean().unstack()

print("\n--- Survival Rates by Gender and Embarkation Port ---")
print(survival_sex_embarked)
logging.info("Survival Rates by Gender and Embarkation Port:")
logging.info(f"\n{survival_sex_embarked}")

# --------------------------------------------------
# 2. Visualization: Survival rates across embarkation ports
# --------------------------------------------------
plt.figure()
survival_sex_embarked.plot(kind='bar')
plt.title('Survival Rates by Gender and Embarkation Port')
plt.xlabel('Embarkation Port')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(title='Gender')
plt.tight_layout()
plt.show()
