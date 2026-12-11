
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 3))

ax.set_xlim(0, 12)
ax.set_ylim(0, 3)
ax.axis("off")

steps = [
    "Dataset\nCollection",
    "Data\nPreprocessing",
    "Feature\nEncoding",
    "Model\nTraining",
    "Model\nEvaluation",
    "Student\nPrediction"
]

positions = [1, 3, 5, 7, 9, 11]

for i, (step, x) in enumerate(zip(steps, positions)):
    ax.text(
        x, 1.5, step,
        ha="center",
        va="center",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.7",
            facecolor="lightblue",
            edgecolor="black"
        )
    )

    if i < len(steps) - 1:
        ax.annotate(
            "",
            xy=(positions[i + 1] - 0.7, 1.5),
            xytext=(x + 0.7, 1.5),
            arrowprops=dict(arrowstyle="->", lw=1.5)
        )

plt.title(
    "Student Performance Prediction - Project Workflow",
    fontsize=14
)

plt.tight_layout()

plt.savefig("outputs/project_workflow.png", dpi=300)

plt.show()

print("Project workflow diagram saved successfully!")
