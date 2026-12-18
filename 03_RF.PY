from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import random

project_path = Path(__file__).resolve().parent.parent
data_path = project_path / "data"

with open(data_path / "sequences.txt", "r") as file:
    sequences = [line.strip() for line in file if line.strip()]
train, temp = train_test_split(
    sequences, test_size=0.30, random_state=42
)

validation, test = train_test_split(
    temp, test_size=0.50, random_state=42
)

print("Total:", len(sequences))
print("Training:", len(train))
print("Validation:", len(validation))
print("Testing:", len(test))

def add_errors(sequence, error_rate=0.05):
    bases = ["A", "C", "G", "T"]
    noisy_sequence = list(sequence)

    for i in range(len(noisy_sequence)):
        if random.random() < error_rate:

            choices = [base for base in bases if base != noisy_sequence[i]]
            noisy_sequence[i] = random.choice(choices)

    return "".join(noisy_sequence)

random.seed(42)
noisy_train = [add_errors(seq) for seq in train]
print("Original:", train[0])
print("Noisy:   ", noisy_train[0])

base_map = {"A": 1, "C": 2, "G": 3, "T": 4, "N": 0}
X_train = []
y_train = []

for noisy, original in zip(noisy_train, train):
    for i in range(len(noisy)):

        left = noisy[max(0, i-2):i]
        right = noisy[i+1:i+3]

        context = ("N" * (2-len(left))) + left + noisy[i] + right + ("N" * (2-len(right)))

        features = [base_map.get(base, 4) for base in context]

        X_train.append(features)
        y_train.append(original[i])

print("Features shape:", len(X_train), "x", len(X_train[0]))
print("Labels:", len(y_train))


rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
print("Random Forest training completed!")

# Save the trained model
models_path = project_path / "models"
models_path.mkdir(exist_ok=True)

joblib.dump(rf_model, models_path / "random_forest.pkl")

print("Model saved successfully!")
from sklearn.metrics import accuracy_score
noisy_validation = [add_errors(seq) for seq in validation]

X_val = []
y_val = []

for noisy, original in zip(noisy_validation, validation):
    for i in range(len(noisy)):
        left = noisy[max(0, i-2):i]
        right = noisy[i+1:i+3]

        context = ("N" * (2-len(left))) + left + noisy[i] + right + ("N" * (2-len(right)))

        X_val.append([base_map.get(base, 0) for base in context])
        y_val.append(original[i])

predictions = rf_model.predict(X_val)

accuracy = accuracy_score(y_val, predictions)

print("Validation accuracy:", round(accuracy * 100, 2), "%")
