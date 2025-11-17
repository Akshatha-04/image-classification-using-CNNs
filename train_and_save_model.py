# train_and_save_model.py

from keras import datasets, layers, models
import tensorflow as tf
import pandas as pd
from tqdm import tqdm  # Progress bar
import os

# Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
y_train = y_train.flatten()
y_test = y_test.flatten()

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model with manual progress tracking
EPOCHS = 10
history_all = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}
print("Training started...")

for epoch in tqdm(range(EPOCHS), desc="Training Progress"):
    history = model.fit(x_train, y_train, epochs=1, validation_data=(x_test, y_test), verbose=0)
    for key in history.history:
        history_all[key].append(history.history[key][0])

# Save model and training history
model.save("cifar10_cnn_model.h5")
pd.DataFrame(history_all).to_csv("training_history.csv", index=False)

print(" Model saved as 'cifar10_cnn_model.h5'")
print(" Training history saved as 'training_history.csv'")
