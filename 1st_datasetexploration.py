import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

np.random.seed(42)
random.seed(42)

project_path = Path(__file__).resolve().parent.parent
data_path = project_path / "data"
with open(data_path / "sequences.txt", "r") as file:
    sequences = file.readlines()
print("Sequences TXT:", len(sequences))
print("SEQUENCES.TXT")
print(sequences[:5])

sequences_clean = [seq.strip() for seq in sequences]

sequences_length = [len(seq) for seq in sequences_clean]

print("Sequences TXT")
print(pd.Series(sequences_length).describe())

all_sequences = {
    "Sequences TXT": sequences_clean
}
for dataset_name, dataset in all_sequences.items():
    dna = "".join(dataset)
    print(dataset_name)

    print("A:", dna.count("A"))
    print("C:", dna.count("C"))
    print("G:", dna.count("G"))
    print("T:", dna.count("T"))
    print("Total bases:", len(dna))

for dataset_name, dataset in all_sequences.items():
    dna = "".join(dataset)
    total = len(dna)
    gc_count = dna.count("G") + dna.count("C")
    gc_percentage = (gc_count / total) * 100
    print(dataset_name)
    print("GC:", round(gc_percentage, 2), "%")
    print()

valid_bases = set("ACGT")

for dataset_name, dataset in all_sequences.items():

    invalid_count = 0

    for sequence in dataset:

        for base in sequence:

            if base not in valid_bases:
                invalid_count += 1

    print(dataset_name)
    print("Invalid characters:", invalid_count)
    print()


print("Sequences TXT")
print("Duplicate sequences:",
      pd.Series(sequences_clean).duplicated().sum())


import random

def introduce_errors(sequence, error_rate, error_type):
    sequence = list(sequence)
    result = []
    
    for base in sequence:
        if random.random() < error_rate:

            if error_type == "substitution":
                alternatives = [b for b in "ACGT" if b != base]
                result.append(random.choice(alternatives))

            elif error_type == "insertion":
                result.append(base)
                result.append(random.choice("ACGT"))

            elif error_type == "deletion":
                continue

        else:
            result.append(base)

    return "".join(result)

test_original = sequences_clean[0]

test_noisy = introduce_errors(
    test_original,
    error_rate=0.05,
    error_type="substitution"
)

print("Original sequence:", test_original)
print("Noisy sequence:   ", test_noisy)
print("Original length:", len(test_original))
print("Noisy length:", len(test_noisy))

random.seed(42)
np.random.seed(42)

train_original, temp_original = train_test_split(
    sequences_clean, test_size=0.30, random_state=42
)
val_original, test_original = train_test_split(
    temp_original, test_size=0.50, random_state=42
)
print("Training references:", len(train_original))
print("Validation references:", len(val_original))
print("Testing references:", len(test_original))

def introduce_errors(sequence, error_rate, error_type):
    result = []
    for base in sequence:
        if random.random() < error_rate:

            if error_type == "substitution":

                alternatives = [b for b in "ACGT" if b != base]
                result.append(random.choice(alternatives))

            elif error_type == "insertion":
                result.append(base)

                result.append(random.choice("ACGT"))

            elif error_type == "deletion":
                continue

        else:
            result.append(base)

    return "".join(result)

error_rates = [0.01, 0.02, 0.05, 0.10, 0.15]
error_types = ["substitution", "insertion", "deletion"]
splits = {
    "train": train_original,
    "validation": val_original,
    "test": test_original
}
noisy_datasets = {}

for split_name, original_list in splits.items():

    for error_type in error_types:
        for rate in error_rates:
            dataset_name = f"{split_name}_{error_type}_{int(rate * 100)}"
            noisy_list = [
                introduce_errors(seq, rate, error_type)
                for seq in original_list
            ]
            noisy_datasets[dataset_name] = {
                "original": original_list,
                "noisy": noisy_list
            }
print("\nTotal noisy datasets:", len(noisy_datasets))
print("Example dataset:", list(noisy_datasets.keys())[0])

BASES = "ACGT"
BASE_TO_INT = {base: i + 1 for i, base in enumerate(BASES)}
MAX_LENGTH = 100

def encode_sequence(sequence):
    encoded = np.zeros((MAX_LENGTH, 4), dtype=np.float32)
    for i, base in enumerate(sequence[:MAX_LENGTH]):
        if base in BASE_TO_INT:
            encoded[i, BASE_TO_INT[base] - 1] = 1
    return encoded


def encode_dataset(noisy_list, original_list):
    X = np.array([encode_sequence(seq) for seq in noisy_list])
    y = np.array([encode_sequence(seq) for seq in original_list])

    return X, y
encoded_datasets = {}
for name, data in noisy_datasets.items():

    X, y = encode_dataset(
        data["noisy"],
        data["original"]
    )
    encoded_datasets[name] = {
        "X": X,
        "y": y
    }

print("Feature extraction and encoding completed.")
for name in list(encoded_datasets.keys())[:3]:
    print(name)
    print("Input shape:", encoded_datasets[name]["X"].shape)
    print("Target shape:", encoded_datasets[name]["y"].shape)

train_data = encoded_datasets["train_substitution_5"]
val_data = encoded_datasets["validation_substitution_5"]
test_data = encoded_datasets["test_substitution_5"]

X_train = train_data["X"].reshape(len(train_data["X"]), -1)
y_train = train_data["y"].reshape(len(train_data["y"]), -1)

X_val = val_data["X"].reshape(len(val_data["X"]), -1)
y_val = val_data["y"].reshape(len(val_data["y"]), -1)

X_test = test_data["X"].reshape(len(test_data["X"]), -1)
y_test = test_data["y"].reshape(len(test_data["y"]), -1)

print("Training input:", X_train.shape)
print("Training target:", y_train.shape)
print("Testing input:", X_test.shape)
print("Testing target:", y_test.shape)


# Savedatasets
import pickle

save_path = data_path / "encoded_datasets.pkl"

with open(save_path, "wb") as file:
    pickle.dump(encoded_datasets, file)

print("Encoded datasets saved successfully!")
