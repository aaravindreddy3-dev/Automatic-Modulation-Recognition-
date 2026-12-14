import sys
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model

# ===============================
# Paths
# ===============================
PROJECT_ROOT = "/content/drive/MyDrive/AMR_Project"
TEST_H5 = os.path.join(PROJECT_ROOT, "subset_test.h5")
MODEL_PATH = os.path.join(PROJECT_ROOT, "model.h5")
SAVE_DIR = os.path.join(PROJECT_ROOT, "confusion_matrix_plot")

os.makedirs(SAVE_DIR, exist_ok=True)

# ===============================
# Label names (ORDER MUST MATCH DATASET)
# ===============================
LABEL_NAMES = [
    "BPSK",
    "QPSK",
    "8PSK",
    "QAM16",
    "QAM64",
    "GFSK",
    "CPFSK"
]

# ===============================
# Load test data from HDF5
# ===============================
with h5py.File(TEST_H5, "r") as f:
    X_test = f["X"][:]        # (N, 1024, 2)
    y_test = f["y_mod"][:]    # (N,)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# ===============================
# Load trained model
# ===============================
model = load_model(MODEL_PATH)

# ===============================
# Predict
# ===============================
y_pred = np.argmax(model.predict(X_test, batch_size=256), axis=1)

# ===============================
# Confusion Matrix
# ===============================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABEL_NAMES,
    yticklabels=LABEL_NAMES
)

plt.xlabel("Predicted Modulation")
plt.ylabel("True Modulation")
plt.title("Confusion Matrix – AMR CNN")
plt.tight_layout()

save_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
plt.savefig(save_path, dpi=300)
plt.show()

print("Confusion matrix saved at:")
print(save_path)
