
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load dataset
data = pd.read_csv("data/student-por.csv", sep=";")

# Create target
y = (data["G3"] >= 10).astype(int)

# Remove grade columns
X = data.drop(columns=["G1", "G2", "G3"])

# Split dataset (same settings as training)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained pipeline
model = joblib.load("outputs/student_performance_model.pkl")

# Predict test data
y_pred = model.predict(X_test)

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.title("Student Performance Prediction - Confusion Matrix")

# Save image
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)

plt.show()

print("Confusion matrix saved successfully!")
