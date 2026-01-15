import pandas as pd

# Load the dataset
# Ensure 'Titanic.csv' is in the same directory or provide the correct path
df = pd.read_csv('assets/Titanic.csv')

# 1. Apply one-hot encoding to the Embarked column
# prefix='Embarked' and prefix_sep='_' creates columns: Embarked_C, Embarked_Q, Embarked_S
# .astype(int) converts the resulting Booleans (True/False) to integers (1/0)
embarked_encoded = pd.get_dummies(df['Embarked'], prefix='Embarked', prefix_sep='_').astype(int)

# 2. Add the encoded columns to the DataFrame
df = pd.concat([df, embarked_encoded], axis=1)

# 3. Drop the original Embarked column
df.drop('Embarked', axis=1, inplace=True)

# 4. Verify that each row has at most one active embarkation category
# We sum the values of the three new columns. If the sum is <= 1, the condition is met.
verification_sum = df[['Embarked_C', 'Embarked_Q', 'Embarked_S']].sum(axis=1)
is_valid = (verification_sum <= 1).all()

print(f"Verification - Each row has at most one active category: {is_valid}")

# 5. Display the first five rows of the modified DataFrame
print("\nFirst five rows of the modified DataFrame:")
print(df.head())