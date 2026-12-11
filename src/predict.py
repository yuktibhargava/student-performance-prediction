

import pandas as pd
import joblib

# Load trained pipeline
model = joblib.load("outputs/student_performance_model.pkl")

# Load dataset to identify input columns and types
data = pd.read_csv("data/student-por.csv", sep=";")
data = data.drop(columns=["G1", "G2", "G3"])

print("STUDENT PERFORMANCE PREDICTION")
print("--------------------------------")
print("Enter student details below.\n")

student = {}

categorical_columns = data.select_dtypes(
    include=["object", "str"]
).columns

for column in data.columns:
    value = input(f"Enter {column}: ").strip()

    if column in categorical_columns:
        student[column] = value
    else:
        student[column] = int(value)

# Convert input into DataFrame
student_df = pd.DataFrame([student])

# Predict using the complete pipeline
prediction = model.predict(student_df)

print("\n--------------------------------")
print("PREDICTION RESULT")

if prediction[0] == 1:
    print("The student is predicted to PASS.")
else:
    print("The student is predicted to FAIL.")

print("--------------------------------")


