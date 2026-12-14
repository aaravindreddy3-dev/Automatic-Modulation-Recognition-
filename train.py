import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from data_loader import load_data
from model import build_cnn

# --- CONFIG ---
NUM_CLASSES = 7
INPUT_SHAPE = (1024, 2, 1)
BATCH_SIZE = 1024
EPOCHS = 50

print("Loading data...")
X_train, y_train = load_data("subset_train.h5", NUM_CLASSES)
X_val, y_val = load_data("subset_val.h5", NUM_CLASSES)

print("Applying Sample-wise Normalization...")
# Normalize each signal independently: (X - mean) / std
# This handles varying power levels across different SNRs
X_train = (X_train - np.mean(X_train, axis=1, keepdims=True)) / (np.std(X_train, axis=1, keepdims=True) + 1e-6)
X_val = (X_val - np.mean(X_val, axis=1, keepdims=True)) / (np.std(X_val, axis=1, keepdims=True) + 1e-6)

print("Converting to Float16...")
X_train = X_train.reshape(-1, 1024, 2, 1).astype('float16')
X_val = X_val.reshape(-1, 1024, 2, 1).astype('float16')

# --- PIPELINE ---
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))\
    .shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))\
    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# --- MODEL & TRAINING ---
model = build_cnn(INPUT_SHAPE, NUM_CLASSES)

# More patient EarlyStopping to allow the model to "break out" of local minima
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001, verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True, verbose=1)

print("Starting GPU Training...")
history=model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, reduce_lr]
)

model.save("/content/drive/MyDrive/AMR_Project/amr_cnn_model.h5")
print("Model saved successfully.")

import pandas as pd
# Convert history to a dataframe and save to your Drive folder
hist_df = pd.DataFrame(history.history) 
hist_df.to_csv('training_history.csv', index=False)
