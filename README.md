# Automatic Modulation Recognition (AMR) using Deep CNN

A TensorFlow/Keras deep learning pipeline that classifies **7 digital RF modulation schemes** (`BPSK`, `QPSK`, `8PSK`, `QAM16`, `QAM64`, `GFSK`, `CPFSK`) from raw `(1024, 2)` I/Q signal samples across varying Signal-to-Noise Ratio (SNR) levels.

## Results

| Accuracy vs. SNR | Normalized Confusion Matrix |
| :---: | :---: |
| ![SNR Accuracy](./final_snr_plot.png) | ![Confusion Matrix](./final_cm_plot.png) |

* **High-SNR & FSK Separation:** Achieves near-100% accuracy on `CPFSK` and strong classification performance as SNR increases.
* **Noise Bottlenecks:** Primary misclassification occurs between dense constellations (`QAM16` vs. `QAM64` and `QPSK` vs. `8PSK`) at low SNRs.

---

## How It Works

1. **Sample-Wise Normalization:** Normalizes each `(1024, 2)` I/Q frame independently (`(X - mean) / std`) to remove signal power bias across different SNR levels.
2. **Asymmetric 2D CNN (`model.py`):**
   * **Block 1:** Two `Conv2D(64, (3, 2))` layers + `BatchNorm` + `MaxPool((2, 1))` — captures cross-channel I/Q relationships.
   * **Block 2:** Two `Conv2D(128, (3, 1))` layers + `BatchNorm` + `MaxPool((2, 1))` — extracts temporal waveform patterns.
   * **Head:** `Flatten` → `Dense(256)` → `BatchNorm` → `Dropout(0.5)` → `Dense(7, Softmax)`.
3. **Mixed-Precision Training:** Uses `mixed_float16` for faster GPU training while keeping the Softmax output in `float32` for numerical stability, paired with `ReduceLROnPlateau` and `EarlyStopping`.

---

## Dataset & Pretrained Model

Due to GitHub's file size limits, the HDF5 dataset splits (`subset_train.h5`, `subset_val.h5`, `subset_test.h5`) and trained model weights (`amr_cnn_model.h5`) are hosted on Google Drive:
* **[Download Datasets & Trained Model (Google Drive)](https://drive.google.com/drive/folders/1A9s5u-hZAyvDtm5vXY2X2h1yBEHyAUlS?usp=drive_link)**

---

## Quick Start

```bash
# 1. Install dependencies
pip install tensorflow numpy pandas h5py scikit-learn matplotlib seaborn

# 2. Train & evaluate
python train.py             # Trains the CNN and logs training_history.csv
python test.py              # Prints precision, recall, F1-score, and saves confusion matrix
python final_evaluation.py  # Generates SNR accuracy and normalized confusion matrix plots
