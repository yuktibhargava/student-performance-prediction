
import pandas as pd

# Load dataset
data = pd.read_csv("data/student-por.csv", sep=";")

# Create target variable
data["result"] = (data["G3"] >= 10).astype(int)

# Remove grade columns to avoid target leakage
data = data.drop(columns=["G1", "G2", "G3"])

# Separate input features and target
X = data.drop(columns=["result"])
y = data["result"]

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("Data preparation completed!")

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFirst five prepared rows:")
print(X.head())

print("\nTarget distribution:")
print(y.value_counts())
