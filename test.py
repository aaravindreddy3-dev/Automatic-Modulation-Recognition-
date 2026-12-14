import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from data_loader import load_data
from utils import compute_metrics
from label_map import LABEL_NAMES

NUM_CLASSES = 7
MODEL_PATH = "/content/drive/MyDrive/AMR_Project/amr_cnn_model.h5"

print("Loading and Normalizing Test Data...")
X_test, y_test = load_data("subset_test.h5", NUM_CLASSES)

# MUST match train.py normalization exactly
X_test = (X_test - np.mean(X_test, axis=1, keepdims=True)) / (np.std(X_test, axis=1, keepdims=True) + 1e-6)
X_test = X_test.reshape(-1, 1024, 2, 1).astype('float32')

model = load_model(MODEL_PATH)

print("Predicting...")
y_pred_probs = model.predict(X_test, batch_size=1024)
y_true = np.argmax(y_test, axis=1)
y_pred = np.argmax(y_pred_probs, axis=1)

compute_metrics(y_true, y_pred, LABEL_NAMES)

# Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap='Blues', xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
plt.title("Confusion Matrix (Sample-wise Normalized)")
plt.xlabel("Predicted")
plt.ylabel("True")

# Save to Drive
save_path = "/content/drive/MyDrive/AMR_Project/confusion_matrix_plot/confusion_matrix.png"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path)
print(f"Plot saved to {save_path}")