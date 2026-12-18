
# ============================================================
# DNA RECONSTRUCTION EVALUATION
# RANDOM FOREST + SVM + CNN ATTENTION + LSTM
#
# Error types:
# 1. Substitution
# 2. Insertion
# 3. Deletion
# 4. Mixed
#
# Error rates:
# 1%, 2%, 3%, 5%, 10%, 15%
# ============================================================

from pathlib import Path
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split


# ============================================================
# 1. SETTINGS AND PATHS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

project_path = Path(__file__).resolve().parent.parent

data_path = project_path / "data"
models_path = project_path / "models"
results_path = project_path / "results"

results_path.mkdir(parents=True, exist_ok=True)

ERROR_RATES = [0.01, 0.02, 0.03, 0.05, 0.10, 0.15]

ERROR_TYPES = [
    "Substitution",
    "Insertion",
    "Deletion",
    "Mixed"
]

DNA_BASES = ["A", "C", "G", "T"]

base_map = {
    "N": 0,
    "A": 1,
    "C": 2,
    "G": 3,
    "T": 4
}

number_map = {
    1: "A",
    2: "C",
    3: "G",
    4: "T"
}

neural_map = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3
}


# ============================================================
# 2. LOAD CLEAN DNA SEQUENCES
# ============================================================

print("\nLoading DNA sequences...")

with open(data_path / "sequences.txt", "r") as file:

    sequences = [
        line.strip().upper()
        for line in file
        if line.strip()
    ]

sequences = [
    sequence for sequence in sequences
    if all(base in DNA_BASES for base in sequence)
]

train, temp = train_test_split(
    sequences,
    test_size=0.30,
    random_state=SEED
)

validation, test = train_test_split(
    temp,
    test_size=0.50,
    random_state=SEED
)

print("Total clean sequences:", len(sequences))
print("Training sequences:", len(train))
print("Validation sequences:", len(validation))
print("Testing sequences:", len(test))


# ============================================================
# 3. LOAD TRAINED MODELS
# ============================================================

print("\nLoading trained models...")

rf_model = joblib.load(
    models_path / "random_forest.pkl"
)

svm_model = joblib.load(
    models_path / "svm.pkl"
)

cnn_model = tf.keras.models.load_model(
    models_path / "cnn_attention_dna_reconstruction.keras"
)

lstm_model = tf.keras.models.load_model(
    models_path / "lstm_dna_reconstruction.keras"
)

print("All four models loaded successfully!")


# ============================================================
# 4. GENERATE SUBSTITUTION ERRORS
# ============================================================

def add_substitutions(sequence, rate):

    noisy = list(sequence)

    for i in range(len(noisy)):

        if random.random() < rate:

            choices = [
                base for base in DNA_BASES
                if base != noisy[i]
            ]

            noisy[i] = random.choice(choices)

    return "".join(noisy)


# ============================================================
# 5. GENERATE INSERTION ERRORS
# ============================================================

def add_insertions(sequence, rate):

    noisy = []

    for base in sequence:

        noisy.append(base)

        if random.random() < rate:

            noisy.append(random.choice(DNA_BASES))

    return "".join(noisy)


# ============================================================
# 6. GENERATE DELETION ERRORS
# ============================================================

def add_deletions(sequence, rate):

    noisy = []

    for base in sequence:

        if random.random() >= rate:

            noisy.append(base)

    return "".join(noisy)


# ============================================================
# 7. GENERATE MIXED ERRORS
# ============================================================

def add_mixed_errors(sequence, rate):

    noisy = []

    for base in sequence:

        if random.random() >= rate:

            noisy.append(base)
            continue

        error_type = random.choice([
            "substitution",
            "insertion",
            "deletion"
        ])

        if error_type == "substitution":

            choices = [
                b for b in DNA_BASES
                if b != base
            ]

            noisy.append(random.choice(choices))

        elif error_type == "insertion":

            noisy.append(base)
            noisy.append(random.choice(DNA_BASES))

        elif error_type == "deletion":

            continue

    return "".join(noisy)


error_functions = {
    "Substitution": add_substitutions,
    "Insertion": add_insertions,
    "Deletion": add_deletions,
    "Mixed": add_mixed_errors
}


# ============================================================
# 8. PREPARE RANDOM FOREST AND SVM FEATURES
# ============================================================

def prepare_features(sequence):

    features = []

    for i in range(len(sequence)):

        left = sequence[max(0, i - 2):i]

        right = sequence[i + 1:i + 3]

        context = (
            ("N" * (2 - len(left)))
            + left
            + sequence[i]
            + right
            + ("N" * (2 - len(right)))
        )

        features.append([
            base_map[base]
            for base in context
        ])

    return features


# ============================================================
# 9. PREPARE CNN AND LSTM INPUT
# ============================================================

def prepare_neural_input(sequence):

    encoded = [
        [neural_map[base] for base in sequence]
    ]

    return tf.keras.utils.to_categorical(
        encoded,
        num_classes=4
    )


# ============================================================
# 10. CONVERT CLASSIFIER OUTPUT TO DNA
# ============================================================

def convert_to_dna(prediction):

    output = []

    for base in prediction:

        base = str(base)

        if base in DNA_BASES:

            output.append(base)

        elif base.isdigit() and int(base) in number_map:

            output.append(number_map[int(base)])

        else:

            raise ValueError(
                f"Unknown DNA prediction: {base}"
            )

    return "".join(output)


# ============================================================
# 11. RECONSTRUCT USING RANDOM FOREST
# ============================================================

def reconstruct_rf(sequence):

    if not sequence:
        return ""

    features = prepare_features(sequence)

    prediction = rf_model.predict(features)

    return convert_to_dna(prediction)


# ============================================================
# 12. RECONSTRUCT USING SVM
# ============================================================

def reconstruct_svm(sequence):

    if not sequence:
        return ""

    features = prepare_features(sequence)

    prediction = svm_model.predict(features)

    return convert_to_dna(prediction)


# ============================================================
# 13. RECONSTRUCT USING CNN ATTENTION
# ============================================================

def reconstruct_cnn(sequence):

    if not sequence:
        return ""

    neural_input = prepare_neural_input(sequence)

    prediction = cnn_model.predict(
        neural_input,
        verbose=0
    )

    prediction = np.argmax(
        prediction[0],
        axis=-1
    )

    return "".join(
        "ACGT"[int(base)]
        for base in prediction
    )


# ============================================================
# 14. RECONSTRUCT USING LSTM
# ============================================================

def reconstruct_lstm(sequence):

    if not sequence:
        return ""

    neural_input = prepare_neural_input(sequence)

    prediction = lstm_model.predict(
        neural_input,
        verbose=0
    )

    prediction = np.argmax(
        prediction[0],
        axis=-1
    )

    return "".join(
        "ACGT"[int(base)]
        for base in prediction
    )


# ============================================================
# 15. CALCULATE EDIT DISTANCE
# ============================================================

def edit_distance(original, predicted):

    previous = list(range(len(predicted) + 1))

    for i, char_a in enumerate(original, start=1):

        current = [i]

        for j, char_b in enumerate(predicted, start=1):

            cost = 0 if char_a == char_b else 1

            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + cost
                )
            )

        previous = current

    return previous[-1]


# ============================================================
# 16. CALCULATE PERFORMANCE
# ============================================================

def calculate_metrics(originals, predictions):

    exact_count = 0
    total_distance = 0
    total_length = 0

    for original, predicted in zip(originals, predictions):

        if original == predicted:

            exact_count += 1

        total_distance += edit_distance(
            original,
            predicted
        )

        total_length += max(
            len(original),
            len(predicted),
            1
        )

    exact_rate = (
        exact_count / len(originals) * 100
    )

    base_accuracy = (
        1 - total_distance / max(total_length, 1)
    ) * 100

    return exact_rate, max(0, base_accuracy)


# ============================================================
# 17. RUN ALL EXPERIMENTS
# ============================================================

results = []
all_predictions = []

reconstruction_functions = {
    "Random Forest": reconstruct_rf,
    "SVM": reconstruct_svm,
    "CNN Attention": reconstruct_cnn,
    "LSTM": reconstruct_lstm
}

for error_index, error_type in enumerate(ERROR_TYPES):

    print("\n============================================")
    print("ERROR TYPE:", error_type.upper())
    print("============================================")

    error_function = error_functions[error_type]

    for rate_index, rate in enumerate(ERROR_RATES):

        print(
            "\nTesting",
            error_type,
            "at",
            rate * 100,
            "%"
        )

        # Generate one noisy test set.
        # All four models receive the same noisy sequences.

        random.seed(
            SEED + error_index * 1000 + rate_index
        )

        noisy_test = [
            error_function(sequence, rate)
            for sequence in test
        ]

        for model_name, reconstruction_function in (
            reconstruction_functions.items()
        ):

            print("Evaluating:", model_name)

            predictions = []

            for noisy in noisy_test:

                try:

                    predicted = reconstruction_function(noisy)

                except Exception as error:

                    raise RuntimeError(
                        f"{model_name} failed for "
                        f"{error_type} at {rate * 100}%: {error}"
                    ) from error

                predictions.append(predicted)

            exact_rate, base_accuracy = calculate_metrics(
                test,
                predictions
            )

            results.append({

                "Model": model_name,

                "Error Type": error_type,

                "Error Rate (%)": rate * 100,

                "Number of Sequences": len(test),

                "Base Accuracy (%)": base_accuracy,

                "Exact Recovery (%)": exact_rate

            })

            print(
                model_name,
                "- Accuracy:",
                round(base_accuracy, 2),
                "%",
                "- Exact Recovery:",
                round(exact_rate, 2),
                "%"
            )

            # Save individual predictions.

            for i in range(len(test)):

                all_predictions.append({

                    "Model": model_name,

                    "Error Type": error_type,

                    "Error Rate (%)": rate * 100,

                    "Original Sequence": test[i],

                    "Noisy Sequence": noisy_test[i],

                    "Predicted Sequence": predictions[i],

                    "Exact Recovery": (
                        test[i] == predictions[i]
                    )

                })


# ============================================================
# 18. SAVE FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(results)

predictions_df = pd.DataFrame(all_predictions)

results_df.to_csv(
    results_path / "four_model_evaluation.csv",
    index=False
)

predictions_df.to_csv(
    results_path / "four_model_predictions.csv",
    index=False
)


# ============================================================
# 19. DISPLAY FINAL RESULTS
# ============================================================

print("\n============================================")
print("FINAL EVALUATION RESULTS")
print("============================================")

print(
    results_df.to_string(index=False)
)

print("\nResults saved:")
print(
    results_path / "four_model_evaluation.csv"
)

print("\nPredictions saved:")
print(
    results_path / "four_model_predictions.csv"
)

print("\nTotal test conditions:", len(ERROR_TYPES) * len(ERROR_RATES))

print("Total model evaluations:", len(results_df))

print("\nEVALUATION COMPLETED!")
print("============================================")
