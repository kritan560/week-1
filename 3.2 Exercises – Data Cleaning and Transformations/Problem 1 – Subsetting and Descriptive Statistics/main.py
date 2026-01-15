# import pandas as pd
# import os

# # --------------------------------------------------
# # Load dataset
# # --------------------------------------------------
# # Adjust path if needed
# script_dir = os.path.dirname(os.path.abspath(__file__))
# file_path = os.path.join(script_dir, 'assets', 'Titanic.csv')
# df = pd.read_csv(file_path)


# # --------------------------------------------------
# # Create subset with required columns
# # --------------------------------------------------
# columns_needed = ['Name', 'Pclass', 'Sex', 'Age', 'Fare', 'Survived']
# df_subset = df[columns_needed]

# # --------------------------------------------------
# # Retain only first-class passengers (Pclass = 1)
# # --------------------------------------------------
# first_class_df = df_subset[df_subset['Pclass'] == 1]

# # --------------------------------------------------
# # Descriptive statistics for Fare
# # --------------------------------------------------
# fare_stats = {
#     "Mean": first_class_df['Fare'].mean(),
#     "Median": first_class_df['Fare'].median(),
#     "Minimum": first_class_df['Fare'].min(),
#     "Maximum": first_class_df['Fare'].max(),
#     "Standard Deviation": first_class_df['Fare'].std()
# }

# print("Descriptive Statistics for Fare (First-Class Passengers):\n")
# for stat, value in fare_stats.items():
#     print(f"{stat}: {value:.2f}")


import pandas as pd
import os
import logging

# --------------------------------------------------
# Configure logging
# --------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
log_path = os.path.join(script_dir,'assets', "fare_analysis.log")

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
# Create subset with required columns
# --------------------------------------------------
columns_needed = ['Name', 'Pclass', 'Sex', 'Age', 'Fare', 'Survived']
df_subset = df[columns_needed]

# --------------------------------------------------
# Retain only first-class passengers (Pclass = 1)
# --------------------------------------------------
first_class_df = df_subset[df_subset['Pclass'] == 1]

# --------------------------------------------------
# Descriptive statistics for Fare
# --------------------------------------------------
fare_stats = {
    "Mean": first_class_df['Fare'].mean(),
    "Median": first_class_df['Fare'].median(),
    "Minimum": first_class_df['Fare'].min(),
    "Maximum": first_class_df['Fare'].max(),
    "Standard Deviation": first_class_df['Fare'].std()
}

# --------------------------------------------------
# Output + Logging
# --------------------------------------------------
header = "Descriptive Statistics for Fare (First-Class Passengers)"
print(header + ":\n")
logging.info(header)

for stat, value in fare_stats.items():
    message = f"{stat}: {value:.2f}"
    print(message)
    logging.info(message)

print("\n✅ Output successfully logged.")
logging.info("Fare analysis completed successfully.")
