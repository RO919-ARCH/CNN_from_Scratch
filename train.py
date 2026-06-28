import numpy as np
import matplotlib.pyplot as plt
from dataset import load_mnist
from losses import categorical_cross_entropy, categorical_cross_entropy_prime
from layers import ReLU, Softmax, Flatten, Dense
from cnn_layers import Conv2D, MaxPool2D

# Hyperparameters
LEARNING_RATE = 0.05
EPOCHS = 20
TRAIN_SAMPLES = 200  # NumPy-based CNN is slow, so we train on a small subset for demonstration
TEST_SAMPLES = 50

def train():
    # 1. Load data
    print("Loading MNIST dataset...")
    x_train, y_train, x_test, y_test = load_mnist()
    
    # Slice a subset of data for fast execution
    x_train, y_train = x_train[:TRAIN_SAMPLES], y_train[:TRAIN_SAMPLES]
    x_test, y_test = x_test[:TEST_SAMPLES], y_test[:TEST_SAMPLES]
    
    # 2. Define the network
    print("Initializing network...")
    network = [
        Conv2D(input_shape=(1, 28, 28), kernel_size=3, depth=2),
        ReLU(),
        MaxPool2D(pool_size=2, stride=2),
        Flatten(),
        Dense(input_size=338, output_size=10),
        Softmax()
    ]
    
    loss_history = []
    accuracy_history = []
    
    print(f"\nStarting training on {TRAIN_SAMPLES} samples for {EPOCHS} epochs...")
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
        epoch_loss = total_loss / TRAIN_SAMPLES
        epoch_acc = correct_predictions / TRAIN_SAMPLES
        loss_history.append(epoch_loss)
        accuracy_history.append(epoch_acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss:.4f} - Train Acc: {epoch_acc * 100:.2f}%")
        
    # 3. Evaluation on test set
    print("\nEvaluating on test set...")
    test_correct = 0
    for x, y in zip(x_test, y_test):
        output = x
        for layer in network:
            output = layer.forward(output)
        if np.argmax(output) == np.argmax(y):
            test_correct += 1
            
    test_acc = test_correct / TEST_SAMPLES
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    
    # 4. Generate and save training plot
    print("\nGenerating training plots...")
    epochs_range = range(1, EPOCHS + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, loss_history, marker='o', color='red', label='Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, accuracy_history, marker='o', color='blue', label='Accuracy')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_plot.png')
    print("Plot saved as 'training_plot.png'.")

if __name__ == "__main__":
    train()
