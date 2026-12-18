from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

project_path = Path(__file__).resolve().parent.parent
results_path = project_path / "results"
data = pd.read_csv(results_path / "four_model_predictions.csv")
print("Prediction data loaded:", data.shape)
def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost
            ))
        previous = current
    return previous[-1]

def calculate_metrics(group):
    matches = 0
    substitutions = 0
    insertions = 0
    deletions = 0
    exact = 0
    total_edit = 0
    total_length = 0
    total_alignment = 0

    for _, row in group.iterrows():
        original = str(row["Original Sequence"])
        predicted = str(row["Predicted Sequence"])
        if original == predicted:
            exact += 1
        distance = edit_distance(original, predicted)
        total_edit += distance
        total_length += max(len(original), len(predicted))
        a, b = len(original), len(predicted)
        dp = [[0] * (b + 1) for _ in range(a + 1)]

        for i in range(a + 1):
            dp[i][0] = i
        for j in range(b + 1):
            dp[0][j] = j
        for i in range(1, a + 1):
            for j in range(1, b + 1):
                cost = 0 if original[i - 1] == predicted[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost)
        i, j = a, b
        while i > 0 or j > 0:
            if (
                i > 0 and j > 0
                and dp[i][j] == dp[i - 1][j - 1]
                + (0 if original[i - 1] == predicted[j - 1] else 1)):
                if original[i - 1] == predicted[j - 1]:
                    matches += 1
                else:
                    substitutions += 1
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                deletions += 1
                i -= 1
            else:
                insertions += 1
                j -= 1
            total_alignment += 1
    precision = matches / max(matches + substitutions + insertions, 1)
    recall = matches / max(matches + substitutions + deletions, 1)

    f1 = ( 2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0)
    accuracy = matches / max(total_alignment, 1)
    exact_recovery = exact / max(len(group), 1)
    edit_similarity = (
        1 - total_edit / max(total_length, 1)
    )
    return [
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100,
        exact_recovery * 100,
        max(0, edit_similarity) * 100
    ]
results = []

for (error_type, rate, model), group in data.groupby(
    ["Error Type", "Error Rate (%)", "Model"]):
    metrics = calculate_metrics(group)
    results.append({
        "Error Type": error_type,
        "Error Rate (%)": rate,
        "Model": model,
        "Base Accuracy (%)": metrics[0],
        "Micro Precision (%)": metrics[1],
        "Micro Recall (%)": metrics[2],
        "Micro F1 (%)": metrics[3],
        "Exact Recovery (%)": metrics[4],
        "Edit Similarity (%)": metrics[5]
    })
matrix = pd.DataFrame(results)
matrix = matrix.sort_values(
    ["Error Type", "Error Rate (%)", "Model"]
)

matrix.iloc[:, 3:] = matrix.iloc[:, 3:].round(2)
matrix.to_csv(
    results_path / "08_evaluation_matrix.csv",
    index=False
)
print("\nFINAL EVALUATION MATRIX")
print(matrix.to_string(index=False))
print("\nEvaluation matrix saved successfully!")
print("File:", results_path / "08_evaluation_matrix.csv")

matrix = pd.read_csv(results_path / "08_evaluation_matrix.csv")
data = matrix[
    np.isclose(matrix["Error Rate (%)"], 1.0)
].copy()
plot_data = data.pivot(
    index="Error Type",
    columns="Model",
    values="Exact Recovery (%)"
)
error_order = ["Substitution", "Insertion", "Deletion", "Mixed"]
plot_data = plot_data.reindex(error_order)

plt.figure(figsize=(10, 6))
for model in plot_data.columns:
    plt.plot(
        plot_data.index,
        plot_data[model],
        marker="o",
        linewidth=2,
        label=model
    )

plt.title("Exact Sequence Recovery Across Error Types (1% Error Rate)")
plt.xlabel("Error Type")
plt.ylabel("Exact Sequence Recovery (%)")
plt.ylim(0, 100)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(title="Model")
plt.tight_layout()

(results_path / "graphs").mkdir(parents=True, exist_ok=True)

plt.savefig(
    results_path / "graphs" / "exact_recovery_1_percent.png",
    dpi=300
)
plt.show()
print("Graph saved successfully!")
