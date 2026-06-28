import numpy as np
import matplotlib.pyplot as plt
from losses import categorical_cross_entropy, categorical_cross_entropy_prime
from layers import ReLU, Softmax, Flatten, Dense
from cnn_layers import Conv2D, MaxPool2D

# Hyperparameters
LEARNING_RATE = 0.05
EPOCHS = 20

def train():
    # 1. Load the custom face dataset
    print("Loading faces dataset...")
    data = np.load("faces_dataset.npz")
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_test = data["x_test"]
    y_test = data["y_test"]
    
    train_samples = len(x_train)
    test_samples = len(x_test)
    
    print(f"Loaded {train_samples} training samples and {test_samples} testing samples.")
    
    # 2. Define the network architecture (adjusted for 2 classes)
    print("Initializing network...")
    network = [
        Conv2D(input_shape=(1, 28, 28), kernel_size=3, depth=2),
        ReLU(),
        MaxPool2D(pool_size=2, stride=2),
        Flatten(),
        Dense(input_size=338, output_size=2),  # Output size = 2 (Faizan vs Muneeb)
        Softmax()
    ]
    
    loss_history = []
    accuracy_history = []
    
    # 3. Training Loop
    print(f"\nStarting training on faces for {EPOCHS} epochs...")
    for epoch in range(EPOCHS):
        total_loss = 0
        correct_predictions = 0
        
        for x, y in zip(x_train, y_train):
            # Forward pass
            output = x
            for layer in network:
                output = layer.forward(output)
            
            # Compute loss
            total_loss += categorical_cross_entropy(y, output)
            
            # Track accuracy
            if np.argmax(output) == np.argmax(y):
                correct_predictions += 1
                
            # Backward pass
            gradient = categorical_cross_entropy_prime(y, output)
            for layer in reversed(network):
                gradient = layer.backward(gradient, LEARNING_RATE)
                
        # Calculate and record epoch stats
        epoch_loss = total_loss / train_samples
        epoch_acc = correct_predictions / train_samples
        loss_history.append(epoch_loss)
        accuracy_history.append(epoch_acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss:.4f} - Train Acc: {epoch_acc * 100:.2f}%")
        
    # 4. Evaluation on test set
    print("\nEvaluating on test set...")
    test_correct = 0
    for x, y in zip(x_test, y_test):
        output = x
        for layer in network:
            output = layer.forward(output)
        if np.argmax(output) == np.argmax(y):
            test_correct += 1
            
    test_acc = test_correct / test_samples
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    
    # 5. Save the trained weights to disk
    print("\nSaving trained model weights...")
    np.savez_compressed(
        "faces_model_weights.npz",
        conv_kernels=network[0].kernels,
        conv_biases=network[0].biases,
        dense_weights=network[4].weights,
        dense_biases=network[4].biases
    )
    print("Model weights successfully saved to 'faces_model_weights.npz'.")
    
    # 6. Generate and save training plot
    print("Generating training plots...")
    epochs_range = range(1, EPOCHS + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, loss_history, marker='o', color='red', label='Loss')
    plt.title('Faces Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, accuracy_history, marker='o', color='blue', label='Accuracy')
    plt.title('Faces Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('faces_training_plot.png')
    print("Plot saved as 'faces_training_plot.png'.")

if __name__ == "__main__":
    train()
