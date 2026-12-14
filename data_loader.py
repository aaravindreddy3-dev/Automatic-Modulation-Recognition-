import h5py
import numpy as np
from tensorflow.keras.utils import to_categorical

BASE_PATH = "/content/drive/MyDrive/AMR_Project/"

def load_data(filename, num_classes):
    path = BASE_PATH + filename
    with h5py.File(path, 'r') as f:
        X = f['X'][:]        # (samples, 1024, 2)
        y = f['y_mod'][:]   # modulation labels

    X = X.astype(np.float32)
    y = to_categorical(y, num_classes)

    return X, y
