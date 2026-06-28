import sys
import os
import numpy as np
from PIL import Image
from layers import ReLU, Softmax, Flatten, Dense
from cnn_layers import Conv2D, MaxPool2D

# Config
IMAGE_SIZE = (28, 28)
CLASSES = ["Faizan", "Muneeb"]

def predict(image_path):
    if not os.path.exists(image_path):
        print(f"Error: File '{image_path}' does not exist.")
        return

    # 1. Load and preprocess the custom image
    try:
        with Image.open(image_path) as img:
            img_gray = img.convert('L')
            img_resized = img_gray.resize(IMAGE_SIZE)
            
            # Convert to numpy array and normalize to [0, 1]
            arr = np.array(img_resized, dtype=np.float32) / 255.0
            
            # Reshape to (1, 28, 28) for our CNN
            arr = arr.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1])
    except Exception as e:
        print(f"Error loading/processing image: {e}")
        return

    # 2. Re-create the network architecture
    network = [
        Conv2D(input_shape=(1, 28, 28), kernel_size=3, depth=2),
        ReLU(),
        MaxPool2D(pool_size=2, stride=2),
        Flatten(),
        Dense(input_size=338, output_size=2),
        Softmax()
    ]

    # 3. Load the saved weights
    if not os.path.exists("faces_model_weights.npz"):
        print("Error: Trained model weights 'faces_model_weights.npz' not found. Please train the model first.")
        return

    weights_data = np.load("faces_model_weights.npz")
    network[0].kernels = weights_data["conv_kernels"]
    network[0].biases = weights_data["conv_biases"]
    network[4].weights = weights_data["dense_weights"]
    network[4].biases = weights_data["dense_biases"]

    # 4. Forward Pass
    output = arr
    for layer in network:
        output = layer.forward(output)

    # 5. Extract probabilities and predictions
    # Output shape is (1, 2), so we take output[0]
    probabilities = output[0]
    predicted_class_idx = np.argmax(probabilities)
    predicted_name = CLASSES[predicted_class_idx]
    confidence = probabilities[predicted_class_idx] * 100

    print("\n" + "=" * 40)
    print(f"Prediction for '{os.path.basename(image_path)}':")
    print(f"👤 Person:     {predicted_name}")
    print(f"🎯 Confidence: {confidence:.2f}%")
    print("=" * 40)
    
    # Print individual probabilities for transparency
    for i, name in enumerate(CLASSES):
        print(f"{name}: {probabilities[i] * 100:.2f}%")
    print("=" * 40 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 predict_face.py <path_to_image>")
        # Propose a default image if available in Faces folder for demo
        demo_image = None
        for root, dirs, files in os.walk("Faces"):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    demo_image = os.path.join(root, f)
                    break
            if demo_image:
                break
        
        if demo_image:
            print(f"Running demo prediction on: {demo_image}")
            predict(demo_image)
    else:
        predict(sys.argv[1])
