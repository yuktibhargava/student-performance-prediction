
print("Python file is running!")

import pandas as pd

print("Pandas imported successfully!")

data = pd.read_csv("data/student-por.csv", sep=";")

print("\nFirst five rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nMissing values:")
print(data.isnull().sum().sum())


# Explore final grades
print("\nFinal grade statistics:")
print(data["G3"].describe())

# Count pass and fail students
print("\nPass and fail distribution:")

data["result"] = (data["G3"] >= 10).astype(int)

print(data["result"].value_counts())

# Display pass percentage
pass_percentage = data["result"].mean() * 100

print("\nPass percentage:", round(pass_percentage, 2), "%")

