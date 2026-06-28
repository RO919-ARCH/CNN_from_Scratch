import os
import cv2
import numpy as np
from layers import ReLU, Softmax, Flatten, Dense
from cnn_layers import Conv2D, MaxPool2D

# Config
IMAGE_SIZE = (28, 28)
CLASSES = ["Faizan", "Muneeb"]

def main():
    # 1. Re-create the network architecture
    print("Initializing network...")
    network = [
        Conv2D(input_shape=(1, 28, 28), kernel_size=3, depth=2),
        ReLU(),
        MaxPool2D(pool_size=2, stride=2),
        Flatten(),
        Dense(input_size=338, output_size=2),
        Softmax()
    ]

    # 2. Load the saved weights
    weights_file = "faces_model_weights.npz"
    if not os.path.exists(weights_file):
        print(f"Error: Trained model weights '{weights_file}' not found. Please train the model first.")
        return

    print("Loading weights...")
    weights_data = np.load(weights_file)
    network[0].kernels = weights_data["conv_kernels"]
    network[0].biases = weights_data["conv_biases"]
    network[4].weights = weights_data["dense_weights"]
    network[4].biases = weights_data["dense_biases"]

    # 3. Load OpenCV Haar Cascade face detector
    print("Loading face detector...")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # 4. Open Laptop Camera
    print("Opening camera (press 'q' inside the video window to quit)...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open camera. Make sure your laptop camera is connected and you have permitted terminal access.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to enhance local contrast in low light
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray)
        
        # Detect faces using the enhanced image with more sensitive parameters
        faces = face_cascade.detectMultiScale(gray_enhanced, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40))

        for (x, y, w, h) in faces:
            # Crop the face region from the enhanced frame so the CNN sees clear details
            roi_gray = gray_enhanced[y:y+h, x:x+w]
            
            # Resize cropped face to 28x28
            roi_resized = cv2.resize(roi_gray, IMAGE_SIZE)
            
            # Normalize pixels to [0, 1]
            arr = roi_resized.astype(np.float32) / 255.0
            
            # Reshape to (1, 28, 28) for our CNN input
            arr = arr.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1])
            
            # Forward pass through the CNN
            output = arr
            for layer in network:
                output = layer.forward(output)
                
            # Extract prediction probabilities
            probabilities = output[0]
            predicted_class_idx = np.argmax(probabilities)
            predicted_name = CLASSES[predicted_class_idx]
            confidence = probabilities[predicted_class_idx] * 100
            
            # Draw bounding box (Green for high confidence, Red for low/undecided)
            color = (0, 255, 0) if confidence > 70 else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Add text label above the face
            label = f"{predicted_name} ({confidence:.1f}%)"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Show the video feed
        cv2.imshow('Real-time CNN Face Recognition', frame)

        # Stop if the 'q' key is pressed inside the frame window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up and close windows
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released. Exited successfully.")

if __name__ == "__main__":
    main()
