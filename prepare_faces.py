import os
import numpy as np
from PIL import Image

# Config
IMAGE_SIZE = (28, 28)
FACES_DIR = "Faces"
OUTPUT_FILE = "faces_dataset.npz"

def load_and_preprocess_images():
    classes = ["Faizan", "Muneeb"]
    x = []
    y = []
    
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(FACES_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
            
        print(f"Processing images for {class_name}...")
        for filename in os.listdir(class_dir):
            # Check for image extensions
            if not (filename.lower().endswith('.jpg') or filename.lower().endswith('.jpeg') or filename.lower().endswith('.png')):
                continue
                
            filepath = os.path.join(class_dir, filename)
            try:
                # Open image, convert to grayscale, and resize to 28x28
                with Image.open(filepath) as img:
                    img_gray = img.convert('L')
                    img_resized = img_gray.resize(IMAGE_SIZE)
                    
                    # Convert to numpy array and normalize to [0, 1]
                    arr = np.array(img_resized, dtype=np.float32) / 255.0
                    
                    # Reshape to (1, 28, 28) for our CNN
                    arr = arr.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1])
                    
                    # One-hot encode label: [1, 0] for Faizan, [0, 1] for Muneeb
                    label = np.zeros(2, dtype=np.float32)
                    label[class_idx] = 1.0
                    
                    x.append(arr)
                    y.append(label)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                
    x = np.array(x)
    y = np.array(y)
    
    # Shuffle the dataset
    indices = np.arange(x.shape[0])
    np.random.shuffle(indices)
    x = x[indices]
    y = y[indices]
    
    # Split into train (80%) and test (20%)
    split_idx = int(0.8 * len(x))
    x_train, x_test = x[:split_idx], x[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Save as compressed .npz archive
    np.savez_compressed(OUTPUT_FILE, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print(f"\nPreprocessing finished! Saved to {OUTPUT_FILE}")
    print(f"Total samples: {len(x)}")
    print(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
    print(f"x_test shape: {x_test.shape}, y_test shape: {y_test.shape}")

if __name__ == "__main__":
    load_and_preprocess_images()
