import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

# --- CONFIGURATION ---
NUM_CLASSES = 7
MODEL_PATH = "/content/drive/MyDrive/AMR_Project/amr_cnn_model.h5"
DATA_PATH = "subset_test.h5" 
SAVE_PLOT_PATH = "/content/drive/MyDrive/AMR_Project/snr_accuracy_plot.png"

def run_snr_analysis():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    print("Loading model...")
    # Using compile=False because we only need the model for inference
    model = load_model(MODEL_PATH, compile=False)
    
    print("Opening H5 file...")
    with h5py.File(DATA_PATH, 'r') as f:
        print(f"Extracting data: X, y_mod (labels), y_snr (noise levels)")
        X_test = f['X'][:]
        y_test = f['y_mod'][:]  
        snr_test = f['y_snr'][:].flatten() 

    # Determine the unique SNR points
    snrs = np.unique(snr_test)
    snr_accuracies = []

    print(f"Analyzing {len(snrs)} SNR levels...")

    for snr in sorted(snrs):
        # 1. Filter data for the specific SNR
        idx = np.where(snr_test == snr)[0]
        X_snr = X_test[idx]
        y_snr = y_test[idx]
        
        # 2. Normalization (Matches your training math)
        X_snr = (X_snr - np.mean(X_snr, axis=1, keepdims=True)) / (np.std(X_snr, axis=1, keepdims=True) + 1e-6)
        X_snr = X_snr.reshape(-1, 1024, 2, 1).astype('float32')
        
        # 3. Predict
        y_pred = model.predict(X_snr, verbose=0, batch_size=1024)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # 4. Smart Label Handling (Fixes the AxisError)
        # If y_snr is (N, 7), it's one-hot. If it's (N, 1) or (N,), it's integers.
        if len(y_snr.shape) > 1 and y_snr.shape[1] > 1:
            y_true = np.argmax(y_snr, axis=1)
        else:
            y_true = y_snr.flatten()
        
        # Calculate accuracy for this specific SNR level
        acc = np.mean(y_pred_classes == y_true)
        snr_accuracies.append(acc)
        
        print(f"SNR {int(snr):2d} dB | Accuracy: {acc:.4f}")

    # --- PLOTTING ---
    print("\nCreating final performance plot...")
    plt.figure(figsize=(10, 6))
    plt.plot(sorted(snrs), snr_accuracies, marker='o', linestyle='-', color='blue', linewidth=2, label='CNN Accuracy')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.title('Modulation Recognition Performance (Accuracy vs SNR)')
    plt.xlabel('Signal-to-Noise Ratio (SNR) [dB]')
    plt.ylabel('Classification Accuracy')
    plt.ylim([0, 1.05])
    plt.xticks(sorted(snrs))
    plt.legend()
    
    # Save the plot
    os.makedirs(os.path.dirname(SAVE_PLOT_PATH), exist_ok=True)
    plt.savefig(SAVE_PLOT_PATH)
    
    print("-" * 30)
    print(f"Analysis Complete!")
    print(f"Final Plot saved to: {SAVE_PLOT_PATH}")
    print("-" * 30)
    plt.show()

if __name__ == "__main__":
    run_snr_analysis()