import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import h5py
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix

# --- CONFIGURATION ---
MODEL_PATH = "/content/drive/MyDrive/AMR_Project/amr_cnn_model.h5"
DATA_PATH = "subset_test.h5" 
# Verify this list order matches your training labels!
CLASSES = ['BPSK', 'QPSK', '8PSK', 'QAM16', 'QAM64', 'GFSK', 'CPFSK']
SAVE_DIR = "/content/drive/MyDrive/AMR_Project/"

def run_evaluation():
    # Ensure the save directory exists
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"Created directory: {SAVE_DIR}")

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    print("Loading model and data...")
    model = load_model(MODEL_PATH, compile=False)
    
    with h5py.File(DATA_PATH, 'r') as f:
        X = f['X'][:]
        y_true_raw = f['y_mod'][:]
        snr_test = f['y_snr'][:].flatten()

    print("Applying normalization and predicting...")
    X_norm = (X - np.mean(X, axis=1, keepdims=True)) / (np.std(X, axis=1, keepdims=True) + 1e-6)
    X_norm = X_norm.reshape(-1, 1024, 2, 1).astype('float32')

    if len(y_true_raw.shape) > 1:
        y_true = np.argmax(y_true_raw, axis=1)
    else:
        y_true = y_true_raw.flatten()

    y_pred_probs = model.predict(X_norm, batch_size=1024, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # --- 1. SNR PLOT ---
    snrs = np.unique(snr_test)
    snr_accs = []
    print("\nSNR Results:")
    for s in sorted(snrs):
        mask = (snr_test == s)
        acc = np.mean(y_true[mask] == y_pred[mask])
        snr_accs.append(acc)
        print(f"SNR {int(s):2d}dB | Accuracy: {acc:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(sorted(snrs), snr_accs, 'bo-', linewidth=2, markersize=8)
    plt.title("Modulation Recognition: Accuracy vs SNR")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy")
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.ylim([0, 1.05])
    
    snr_path = os.path.join(SAVE_DIR, "final_snr_plot.png")
    plt.savefig(snr_path, bbox_inches='tight')
    print(f"Saved SNR Plot to: {snr_path}")
    plt.close() # Close to free memory

    # --- 2. CONFUSION MATRIX ---
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    
    cm_path = os.path.join(SAVE_DIR, "final_cm_plot.png")
    plt.savefig(cm_path, bbox_inches='tight')
    print(f"Saved Confusion Matrix to: {cm_path}")
    plt.close()

if __name__ == "__main__":
    run_evaluation()