
from pathlib import Path
import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

project_path = Path(__file__).resolve().parent.parent
data_path = project_path / "data"

with open(data_path / "sequences.txt", "r") as file:
    sequences = [line.strip() for line in file if line.strip()]

base_map = {"A": 0, "C": 1, "G": 2, "T": 3}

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

noisy_train = [add_errors(seq) for seq in train]
noisy_validation = [add_errors(seq) for seq in validation]

def encode_sequences(data):

    return np.array([
        [base_map[base] for base in seq]
        for seq in data
    ])

X_train = encode_sequences(noisy_train)
y_train = encode_sequences(train)

X_val = encode_sequences(noisy_validation)
y_val = encode_sequences(validation)

X_train = tf.keras.utils.to_categorical(X_train, num_classes=4)
X_val = tf.keras.utils.to_categorical(X_val, num_classes=4)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

inputs = tf.keras.layers.Input(shape=(50, 4))

cnn = tf.keras.layers.Conv1D(
    64, 5, padding="same", activation="relu"
)(inputs)

cnn = tf.keras.layers.Conv1D(
    32, 3, padding="same", activation="relu"
)(cnn)


attention = tf.keras.layers.MultiHeadAttention(
    num_heads=2,
    key_dim=16
)(cnn, cnn)

combined = tf.keras.layers.Add()([cnn, attention])
combined = tf.keras.layers.LayerNormalization()(combined)

outputs = tf.keras.layers.Dense(
    4, activation="softmax"
)(combined)

cnn_attention_model = tf.keras.Model(inputs, outputs)

cnn_attention_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

cnn_attention_model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=20,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping]
)

print("CNN with Attention training completed!")

predictions = cnn_attention_model.predict(X_val, verbose=0)
predictions = np.argmax(predictions, axis=2)

accuracy = accuracy_score(
    y_val.flatten(),
    predictions.flatten()
)

print("Validation accuracy:", round(accuracy * 100, 2), "%")

models_path = project_path / "models"
models_path.mkdir(exist_ok=True)

cnn_attention_model.save(
    models_path / "cnn_attention_dna_reconstruction.keras"
)

print("CNN Attention model saved successfully!")
