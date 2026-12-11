
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("data/student-por.csv", sep=";")

# Create pass/fail categories
data["Result"] = data["G3"].apply(
    lambda grade: "Pass" if grade >= 10 else "Fail"
)

# Count students
result_counts = data["Result"].value_counts()

# Create bar chart
plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="Result",
    hue="Result",
    order=["Fail", "Pass"],
    palette="Set2",
    legend=False
)

plt.title("Student Pass vs Fail Distribution")
plt.xlabel("Student Result")
plt.ylabel("Number of Students")

# Add count labels
for i, value in enumerate(result_counts.reindex(["Fail", "Pass"])):
    plt.text(i, value + 5, str(value), ha="center")

plt.tight_layout()

# Save chart
plt.savefig("outputs/pass_fail_distribution.png", dpi=300)

plt.show()

print("Pass/Fail distribution chart saved successfully!")
print(result_counts)
