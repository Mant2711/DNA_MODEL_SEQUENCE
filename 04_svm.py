
from pathlib import Path
import random
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score


project_path = Path(__file__).resolve().parent.parent
data_path = project_path / "data"

with open(data_path / "sequences.txt", "r") as file:
    sequences = [line.strip() for line in file if line.strip()]

base_map = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}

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
    noisy = list(sequence)

    for i in range(len(noisy)):
        if random.random() < error_rate:
            choices = [base for base in bases if base != noisy[i]]
            noisy[i] = random.choice(choices)

    return "".join(noisy)
random.seed(42)

noisy_train = [add_errors(seq) for seq in train]
noisy_validation = [add_errors(seq) for seq in validation]

def prepare_data(noisy_sequences, original_sequences):

    X = []
    y = []

    for noisy, original in zip(noisy_sequences, original_sequences):

        for i in range(len(noisy)):

            left = noisy[max(0, i-2):i]
            right = noisy[i+1:i+3]

            context = (
                ("N" * (2-len(left)))
                + left + noisy[i] + right
                + ("N" * (2-len(right)))
            )

            features = [base_map[base] for base in context]

            X.append(features)
            y.append(base_map[original[i]])

    return X, y


X_train, y_train = prepare_data(noisy_train, train)
X_val, y_val = prepare_data(noisy_validation, validation)

print("Training examples:", len(X_train))
print("Validation examples:", len(X_val))

svm_model = make_pipeline(
    OneHotEncoder(handle_unknown="ignore"),
    LinearSVC(C=1.0, max_iter=5000, random_state=42)
)

svm_model.fit(X_train, y_train)

print("SVM training completed!")


predictions = svm_model.predict(X_val)
accuracy = accuracy_score(y_val, predictions)
print("Validation accuracy:", round(accuracy * 100, 2), "%")

models_path = project_path / "models"
models_path.mkdir(exist_ok=True)

joblib.dump(svm_model, models_path / "svm.pkl")

print("SVM model saved successfully!")
