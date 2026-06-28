import os
import urllib.request
import gzip
import numpy as np

# Google Cloud mirror for MNIST dataset
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_img": "train-images-idx3-ubyte.gz",
    "train_lbl": "train-labels-idx1-ubyte.gz",
    "test_img": "t10k-images-idx3-ubyte.gz",
    "test_lbl": "t10k-labels-idx1-ubyte.gz"
}

def download_mnist(target_dir="data"):
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        
    for key, filename in FILES.items():
        filepath = os.path.join(target_dir, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            url = BASE_URL + filename
            urllib.request.urlretrieve(url, filepath)
            print(f"Successfully downloaded {filename}")
        else:
            print(f"{filename} already exists.")

def load_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        # First 16 bytes contain metadata: magic number (4 bytes), number of images (4 bytes), rows (4 bytes), cols (4 bytes)
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    # Reshape into (N, channels=1, height=28, width=28) and normalize to [0, 1]
    return data.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0

def load_labels(filepath, num_classes=10):
    with gzip.open(filepath, 'rb') as f:
        # First 8 bytes contain metadata: magic number (4 bytes), number of items (4 bytes)
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    
    # One-hot encode the labels
    one_hot = np.zeros((data.size, num_classes), dtype=np.float32)
    one_hot[np.arange(data.size), data] = 1.0
    return one_hot

def load_mnist(data_dir="data"):
    download_mnist(data_dir)
    
    x_train = load_images(os.path.join(data_dir, FILES["train_img"]))
    y_train = load_labels(os.path.join(data_dir, FILES["train_lbl"]))
    x_test = load_images(os.path.join(data_dir, FILES["test_img"]))
    y_test = load_labels(os.path.join(data_dir, FILES["test_lbl"]))
    
    print("\nDataset successfully loaded:")
    print(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
    print(f"x_test shape:  {x_test.shape},  y_test shape:  {y_test.shape}\n")
    
    return x_train, y_train, x_test, y_test

if __name__ == "__main__":
    # Test loading the dataset
    load_mnist()
