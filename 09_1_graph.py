
# ============================================================
# DNA THESIS - COMPLETE GRAPH GENERATION
# Original graphs + additional graphs A to F
# ============================================================

from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. SET UP FOLDERS
# ============================================================

results_path = Path("results")
graph_path = results_path / "thesis_graphs"

graph_path.mkdir(parents=True, exist_ok=True)

print("Starting DNA thesis graph generation...")


# ============================================================
# 2. LOAD EVALUATION DATA
# ============================================================

matrix_file = results_path / "08_evaluation_matrix.csv"
prediction_file = results_path / "four_model_predictions.csv"

if not matrix_file.exists():
    raise FileNotFoundError(
        "08_evaluation_matrix.csv not found. Run 08_matrix.py first."
    )

if not prediction_file.exists():
    raise FileNotFoundError(
        "four_model_predictions.csv not found. Run 07_evaluation.py first."
    )

data = pd.read_csv(matrix_file)
predictions = pd.read_csv(prediction_file)

print("Evaluation matrix loaded:", data.shape)
print("Prediction data loaded:", predictions.shape)


# ============================================================
# 3. HELPER FUNCTION: EDIT DISTANCE
# ============================================================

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


# ============================================================
# ORIGINAL GRAPH 1: NUCLEOTIDE DISTRIBUTION
# ============================================================

if "all_sequences" in globals():

    nucleotides = ["A", "C", "G", "T"]

    for dataset_name, dataset in all_sequences.items():

        dna = "".join(str(seq).upper() for seq in dataset)

        valid_dna = "".join(base for base in dna if base in nucleotides)

        if len(valid_dna) == 0:
            print("Skipping empty dataset:", dataset_name)
            continue

        counts = [valid_dna.count(base) for base in nucleotides]

        percentages = [
            (count / len(valid_dna)) * 100
            for count in counts
        ]

        plt.figure(figsize=(7, 4))

        sns.barplot(
            x=nucleotides,
            y=percentages
        )

        plt.title(f"{dataset_name} - Nucleotide Distribution")
        plt.xlabel("Nucleotide")
        plt.ylabel("Percentage (%)")
        plt.ylim(0, 100)

        plt.tight_layout()

        safe_name = str(dataset_name).replace(" ", "_")

        plt.savefig(
            graph_path / f"{safe_name}_nucleotide_distribution.png",
            dpi=300
        )

        plt.show()
        plt.close()

else:
    print("Nucleotide graph skipped: all_sequences is not loaded.")


# ============================================================
# ORIGINAL GRAPH 2: TOP 10 3-MERS
# ============================================================

def get_kmers(sequence, k):

    return [
        sequence[i:i+k]
        for i in range(len(sequence) - k + 1)
    ]


if "all_sequences" in globals():

    number_of_datasets = len(all_sequences)

    if number_of_datasets > 0:

        plt.figure(figsize=(6 * number_of_datasets, 5))

        for i, (name, seq_list) in enumerate(all_sequences.items(), 1):

            kmers = Counter()

            for seq in seq_list:
                kmers.update(get_kmers(str(seq).upper(), 3))

            top_kmers = kmers.most_common(10)

            labels = [item[0] for item in top_kmers]
            counts = [item[1] for item in top_kmers]

            plt.subplot(1, number_of_datasets, i)

            plt.bar(labels, counts)

            plt.title(name)
            plt.xlabel("3-mers")
            plt.ylabel("Frequency")
            plt.xticks(rotation=45)

        plt.suptitle("Top 10 Most Frequent 3-mers")

        plt.tight_layout()

        plt.savefig(
            graph_path / "top_3mer_distribution.png",
            dpi=300
        )

        plt.show()
        plt.close()

else:
    print("K-mer graph skipped: all_sequences is not loaded.")


# ============================================================
# GRAPH A: DNA SEQUENCE LENGTH DISTRIBUTION
# ============================================================

if "all_sequences" in globals():

    plt.figure(figsize=(9, 5))

    for name, sequences in all_sequences.items():

        lengths = [len(str(seq)) for seq in sequences]

        sns.histplot(
            lengths,
            bins=30,
            kde=True,
            label=name,
            alpha=0.4
        )

    plt.title("DNA Sequence Length Distribution")
    plt.xlabel("Sequence Length (nucleotides)")
    plt.ylabel("Number of Sequences")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        graph_path / "A_sequence_length.png",
        dpi=300
    )

    plt.show()
    plt.close()

else:
    print("Graph A skipped: all_sequences is not loaded.")


# ============================================================
# GRAPH B: GC CONTENT DISTRIBUTION
# ============================================================

if "all_sequences" in globals():

    plt.figure(figsize=(9, 5))

    for name, sequences in all_sequences.items():

        gc_percentages = []

        for seq in sequences:

            seq = str(seq).upper()

            valid_bases = [
                base for base in seq
                if base in "ACGT"
            ]

            if len(valid_bases) > 0:

                gc = (
                    (valid_bases.count("G") +
                     valid_bases.count("C"))
                    / len(valid_bases)
                ) * 100

                gc_percentages.append(gc)

        if gc_percentages:

            sns.histplot(
                gc_percentages,
                bins=30,
                kde=True,
                label=name,
                alpha=0.4
            )

    plt.title("GC Content Distribution")
    plt.xlabel("GC Content (%)")
    plt.ylabel("Number of Sequences")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        graph_path / "B_gc_content.png",
        dpi=300
    )

    plt.show()
    plt.close()

else:
    print("Graph B skipped: all_sequences is not loaded.")


# ============================================================
# GRAPH C: EDIT DISTANCE DISTRIBUTION
# ============================================================

predictions["Edit Distance"] = predictions.apply(
    lambda row: edit_distance(
        str(row["Original Sequence"]),
        str(row["Predicted Sequence"])
    ),
    axis=1
)

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=predictions,
    x="Model",
    y="Edit Distance"
)

plt.title("Reconstruction Edit Distance by Model")
plt.xlabel("Model")
plt.ylabel("Edit Distance")
plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    graph_path / "C_edit_distance.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# GRAPH D: NUCLEOTIDE CONFUSION MATRICES
# ============================================================

# Selected condition for comparison
selected_error_type = "Mixed"
selected_error_rate = 5

subset = predictions[
    (predictions["Error Type"] == selected_error_type) &
    (np.isclose(
        predictions["Error Rate (%)"],
        selected_error_rate
    ))
]

models = subset["Model"].unique()
nucleotides = ["A", "C", "G", "T"]

if len(models) > 0:

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()

    for ax, model in zip(axes, models):

        model_data = subset[subset["Model"] == model]

        true_bases = []
        predicted_bases = []

        for _, row in model_data.iterrows():

            original = str(row["Original Sequence"]).upper()
            predicted = str(row["Predicted Sequence"]).upper()

            a, b = len(original), len(predicted)

            dp = [[0] * (b + 1) for _ in range(a + 1)]

            for i in range(a + 1):
                dp[i][0] = i

            for j in range(b + 1):
                dp[0][j] = j

            for i in range(1, a + 1):

                for j in range(1, b + 1):

                    cost = (
                        0 if original[i-1] == predicted[j-1]
                        else 1
                    )

                    dp[i][j] = min(
                        dp[i-1][j] + 1,
                        dp[i][j-1] + 1,
                        dp[i-1][j-1] + cost
                    )

            # Trace the alignment

            i, j = a, b

            while i > 0 or j > 0:

                if (
                    i > 0 and j > 0
                    and dp[i][j] == dp[i-1][j-1]
                    + (0 if original[i-1] == predicted[j-1] else 1)
                ):

                    true_base = original[i-1]
                    predicted_base = predicted[j-1]

                    if (
                        true_base in nucleotides
                        and predicted_base in nucleotides
                    ):
                        true_bases.append(true_base)
                        predicted_bases.append(predicted_base)

                    i -= 1
                    j -= 1

                elif i > 0 and dp[i][j] == dp[i-1][j] + 1:

                    i -= 1

                else:

                    j -= 1

        matrix = pd.crosstab(
            pd.Series(true_bases, name="Original"),
            pd.Series(predicted_bases, name="Predicted")
        )

        matrix = matrix.reindex(
            index=nucleotides,
            columns=nucleotides,
            fill_value=0
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted nucleotide")
        ax.set_ylabel("Original nucleotide")

    for ax in axes[len(models):]:
        ax.set_visible(False)

    plt.suptitle(
        f"Nucleotide Confusion Matrices - "
        f"{selected_error_type}, {selected_error_rate}% Error"
    )

    plt.tight_layout()

    plt.savefig(
        graph_path / "D_nucleotide_confusion_matrices.png",
        dpi=300
    )

    plt.show()
    plt.close()

else:
    print("Graph D skipped: selected error condition not found.")


# ============================================================
# GRAPH E: TRAINING AND VALIDATION CURVES
# ============================================================

history_file = results_path / "training_history.csv"

if history_file.exists():

    history = pd.read_csv(history_file)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for model in history["Model"].unique():

        model_history = history[
            history["Model"] == model
        ]

        axes[0].plot(
            model_history["Epoch"],
            model_history["Training Loss"],
            marker="o",
            label=model
        )

        axes[1].plot(
            model_history["Epoch"],
            model_history["Validation Loss"],
            marker="o",
            label=model
        )

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        graph_path / "E_training_curves.png",
        dpi=300
    )

    plt.show()
    plt.close()

else:
    print("Graph E skipped: training_history.csv not found.")


# ============================================================
# GRAPH F: COMPUTATIONAL TIME COMPARISON
# ============================================================

timing_file = results_path / "model_timing.csv"

if timing_file.exists():

    timing = pd.read_csv(timing_file)

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=timing,
        x="Model",
        y="Reconstruction Time (seconds)",
        hue="Error Type"
    )

    plt.title("Model Reconstruction Time Comparison")
    plt.xlabel("Model")
    plt.ylabel("Reconstruction Time (seconds)")
    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        graph_path / "F_computational_time.png",
        dpi=300
    )

    plt.show()
    plt.close()

else:
    print("Graph F skipped: model_timing.csv not found.")


# ============================================================
# ORIGINAL GRAPH 3: EDIT SIMILARITY LINE GRAPHS
# ============================================================

for error_type in data["Error Type"].unique():

    subset = data[data["Error Type"] == error_type]

    plt.figure(figsize=(9, 5))

    sns.lineplot(
        data=subset,
        x="Error Rate (%)",
        y="Edit Similarity (%)",
        hue="Model",
        marker="o"
    )

    plt.title(f"Edit Similarity - {error_type}")
    plt.xlabel("Sequencing Error Rate (%)")
    plt.ylabel("Edit Similarity (%)")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    safe_name = str(error_type).replace(" ", "_")

    plt.savefig(
        graph_path / f"edit_similarity_{safe_name}.png",
        dpi=300
    )

    plt.show()
    plt.close()


# ============================================================
# ORIGINAL GRAPH 4: ERROR TYPE BAR GRAPHS
# ============================================================

for metric in ["Exact Recovery (%)", "Micro F1 (%)"]:

    for rate in sorted(data["Error Rate (%)"].unique()):

        subset = data[
            data["Error Rate (%)"] == rate
        ]

        plt.figure(figsize=(10, 5))

        sns.barplot(
            data=subset,
            x="Error Type",
            y=metric,
            hue="Model"
        )

        plt.title(f"{metric} by Error Type at {rate}% Error")
        plt.xlabel("Sequencing Error Type")
        plt.ylabel(metric)
        plt.ylim(0, 100)

        plt.tight_layout()

        safe_metric = metric.replace(" ", "_").replace("(", "").replace(")", "")

        plt.savefig(
            graph_path / f"{safe_metric}_{rate}percent.png",
            dpi=300
        )

        plt.show()
        plt.close()


# ============================================================
# ORIGINAL GRAPH 5: FOUR-PANEL ERROR TYPE COMPARISON
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

error_types = [
    "Substitution",
    "Insertion",
    "Deletion",
    "Mixed"
]

for ax, error_type in zip(axes.flat, error_types):

    subset = data[data["Error Type"] == error_type]

    sns.lineplot(
        data=subset,
        x="Error Rate (%)",
        y="Exact Recovery (%)",
        hue="Model",
        marker="o",
        ax=ax
    )

    ax.set_title(error_type)
    ax.set_xlabel("Error Rate (%)")
    ax.set_ylabel("Exact Recovery (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    graph_path / "four_error_types_comparison.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# ORIGINAL GRAPH 6: SIX-METRIC HEATMAPS
# ============================================================

metrics = [
    "Base Accuracy (%)",
    "Micro Precision (%)",
    "Micro Recall (%)",
    "Micro F1 (%)",
    "Exact Recovery (%)",
    "Edit Similarity (%)"
]

for error_type in data["Error Type"].unique():

    subset = data[data["Error Type"] == error_type]

    for metric in metrics:

        pivot = subset.pivot(
            index="Model",
            columns="Error Rate (%)",
            values=metric
        )

        plt.figure(figsize=(10, 5))

        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0,
            vmax=100
        )

        plt.title(f"{metric} - {error_type}")
        plt.xlabel("Error Rate (%)")
        plt.ylabel("Model")

        plt.tight_layout()

        safe_metric = metric.replace(" ", "_").replace("(", "").replace(")", "")

        plt.savefig(
            graph_path / f"{error_type}_{safe_metric}.png",
            dpi=300
        )

        plt.show()
        plt.close()


# ============================================================
# FINISHED
# ============================================================

print("\n===================================")
print("DNA THESIS GRAPHS GENERATED")
print("===================================")

print("All available graphs saved in:")
print(graph_path)

print("\nSome graphs may have been skipped if their")
print("required training or timing CSV files do not exist yet.")
