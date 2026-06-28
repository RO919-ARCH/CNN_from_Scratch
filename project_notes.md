# Project Notes: Convolutional Neural Network (CNN) From Scratch

This document provides a detailed breakdown of the custom CNN implementation, detailing the mathematical formulas, architectural diagrams, file structures, and algorithms created during the project.

---

## 1. Project Overview & Architecture

The goal of this project was to construct a fully functional Convolutional Neural Network from scratch in Python using only **NumPy** for computation. We successfully applied this custom engine to two distinct tasks:
1. **MNIST Digit Recognition**: Multi-class classification of handwritten digits (0-9).
2. **Webcam Face Recognition**: Binary classification distinguishing between two people (Faizan and Muneeb) using live laptop camera input.

### Data Flow Diagram

The diagram below illustrates how an input image flows through the layers (Forward Pass) to produce a prediction, and how the error signal flows backwards (Backward Pass) to update weights:

```mermaid
graph TD
    subgraph Forward Pass
        Input["Input Image<br>(1x28x28)"] --> Conv["Conv2D Layer<br>(2 filters, 3x3 kernel)"]
        Conv --> |"Output: (2, 26, 26)"| ReLU["ReLU Layer<br>(max(0, x))"]
        ReLU --> |"Output: (2, 26, 26)"| MaxPool["MaxPool2D Layer<br>(2x2 pool, stride 2)"]
        MaxPool --> |"Output: (2, 13, 13)"| Flatten["Flatten Layer<br>(Reshape to 1D)"]
        Flatten --> |"Output: (1, 338)"| Dense["Dense Layer<br>(Output size: 2 or 10)"]
        Dense --> |"Logits: (1, 2) or (1, 10)"| Softmax["Softmax Layer<br>(Probabilities)"]
        Softmax --> Loss["Compute Loss<br>(Categorical Cross-Entropy)"]
    end

    subgraph Backward Pass
        Loss --> |"dLoss/dY_pred"| GradSoftmax["Softmax Backward"]
        GradSoftmax --> GradDense["Dense Backward<br>(Updates Weights & Biases)"]
        GradDense --> GradFlatten["Flatten Backward<br>(Reshapes to 3D)"]
        GradFlatten --> GradMaxPool["MaxPool2D Backward<br>(Routes gradient to Max indices)"]
        GradMaxPool --> GradReLU["ReLU Backward<br>(Blocks negative gradients)"]
        GradReLU --> GradConv["Conv2D Backward<br>(Updates Kernels & Biases)"]
        GradConv --> GradInput["Input Gradient"]
    end
    
    style Forward Pass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style Backward Pass fill:#ffebee,stroke:#c62828,stroke-width:2px
```

---

## 2. Mathematical Formulations

To implement a neural network without deep learning libraries, every operation must be explicitly programmed. Here are the core mathematical equations used:

### A. Forward Operations
1. **Convolution (2D Cross-Correlation)**:
   For filter d, input channel c, and output coordinates (i, j):
   `Output[d, i, j] = Sum(Input[c, i+p, j+q] * Kernel[d, c, p, q]) + Bias[d]` (summed over channels `c`, and filter offsets `p, q` from 0 to kernel_size - 1)
2. **Dense (Fully Connected)**:
   `Y = X * W + B`
   - **Inputs (`X`)**: Matrix of shape `(batch_size, input_features)`. Represents the features entering the layer (e.g., a flat 1D representation of pixel intensities).
   - **Weights (`W`)**: Matrix of shape `(input_features, output_features)`. Represents the connection strength between input and output neurons. These parameters are updated during backpropagation.
   - **Biases (`B`)**: Matrix of shape `(1, output_features)`. Represents the shift offset for each output neuron, letting the network fit data that doesn't pass through the origin.
   - **Output (`Y`)**: Matrix of shape `(batch_size, output_features)`. Implemented in [layers.py](file:///home/ro919/Projects/CNN_From_Scratch/layers.py#L22) as: `np.dot(self.input, self.weights) + self.biases`.
3. **ReLU (Rectified Linear Unit)**:
   `f(x) = max(0, x)`
4. **Softmax (Probability conversion)**:
   `y_i = e^(z_i - max(z)) / Sum(e^(z_j - max(z)))`
   *(Note: max(z) is subtracted from inputs to prevent numeric overflow from large exponentials).*

### B. Loss Calculations
We utilize **Categorical Cross-Entropy (CCE)** for multi-class classification:
`CCE = - (1 / B) * Sum(y_true * log(y_pred))`
where B is the batch size, C is the number of classes, y_true is the one-hot target, and y_pred is the predicted probability.

### C. Backpropagation (Chain Rule Gradients)
1. **Categorical Cross-Entropy Derivative**:
   `dLoss / d(y_pred) = - (y_true / y_pred) / batch_size`
2. **Softmax Derivative (with CCE)**:
   Combined, the gradient w.r.t the pre-activation logits Z simplifies to:
   `dLoss / dZ = y_pred * (dLoss / d(y_pred) - Sum(dLoss / d(y_pred) * y_pred))` (where Sum is over classes)
3. **Dense Gradients**:
   - Gradient w.r.t weights (dW): `dW = X.T * output_gradient`
   - Gradient w.r.t biases (dB): `dB = Sum of output_gradient` (along the batch axis)
   - Gradient w.r.t inputs (dX): `dX = output_gradient * W.T`
4. **ReLU Gradient**:
   `input_gradient = output_gradient * (input > 0)`
5. **Flatten Gradient**:
   Simply reshape output_gradient back to the original 3D input shape.
6. **MaxPool2D Gradient**:
   Maps the incoming gradient values back to the exact index that recorded the maximum value in the forward pass. All other coordinates get 0.
7. **Conv2D Gradients**:
   - Bias gradient (dB): `dB[d] = Sum(output_gradient[d, i, j])` (summed over spatial dimensions i, j)
   - Kernel weights gradient (dK): `dK[d, c, p, q] = Sum(Input[c, i+p, j+q] * output_gradient[d, i, j])` (summed over spatial dimensions i, j)
   - Input gradient (dX): `dX[c, i+p, j+q] += Kernel[d, c, p, q] * output_gradient[d, i, j]` (accumulated over filters d)

---

## 3. Codebase File Directory Breakdown

### 📂 [losses.py](file:///home/ro919/Projects/CNN_From_Scratch/losses.py)
Implements error calculations. Contains:
* [mse](file:///home/ro919/Projects/CNN_From_Scratch/losses.py#L3): Calculates Mean Squared Error.
* [mse_prime](file:///home/ro919/Projects/CNN_From_Scratch/losses.py#L10): Computes the derivative of MSE.
* [categorical_cross_entropy](file:///home/ro919/Projects/CNN_From_Scratch/losses.py#L17): Calculates Categorical Cross-Entropy, featuring numerical clipping (`np.clip`) to prevent taking `log(0)`.
* [categorical_cross_entropy_prime](file:///home/ro919/Projects/CNN_From_Scratch/losses.py#L27): Computes the gradient of CCE.

### 📂 [layers.py](file:///home/ro919/Projects/CNN_From_Scratch/layers.py)
Defines the base structure and standard layers.
* [Layer](file:///home/ro919/Projects/CNN_From_Scratch/layers.py#L3): The abstract base class containing `forward` and `backward` interfaces.
* [Dense](file:///home/ro919/Projects/CNN_From_Scratch/layers.py#L22): Represents the fully-connected layer. Utilizes **He weight initialization** (`np.sqrt(2/n)`) to maintain numeric stability.
* [ReLU](file:///home/ro919/Projects/CNN_From_Scratch/layers.py#L46): Applies element-wise thresholding at 0.
* [Softmax](file:///home/ro919/Projects/CNN_From_Scratch/layers.py#L58): Normalizes scores to a probability distribution.
* [Flatten](file:///home/ro919/Projects/CNN_From_Scratch/layers.py#L71): Reshapes matrices. It is configured to automatically detect and support both 3D single-image inputs `(channels, height, width)` and 4D batch inputs `(batch, channels, height, width)`.

### 📂 [cnn_layers.py](file:///home/ro919/Projects/CNN_From_Scratch/cnn_layers.py)
Contains the spatial layers key to CNNs.
* [Conv2D](file:///home/ro919/Projects/CNN_From_Scratch/cnn_layers.py#L4): Standard 2D convolutional filter application. Uses custom He kernel initialization and performs sliding-window correlation.
* [MaxPool2D](file:///home/ro919/Projects/CNN_From_Scratch/cnn_layers.py#L52): Custom 2D pooling layer. Tracks the coordinate indices of the max values during the forward pass and routes incoming gradients to those exact pixels during backpropagation.

### 📂 [train.py](file:///home/ro919/Projects/CNN_From_Scratch/train.py)
Integrates everything for MNIST training.
* Loads MNIST images using [dataset.py](file:///home/ro919/Projects/CNN_From_Scratch/dataset.py).
* Instantiates a network array: `Conv2D -> ReLU -> MaxPool2D -> Flatten -> Dense -> Softmax`.
* Loops through epochs, running forward passes, calculating cross-entropy loss, and doing reverse backpropagation.
* Plots performance logs and exports it to [training_plot.png](file:///home/ro919/Projects/CNN_From_Scratch/training_plot.png).

---

## 4. Face Recognition Pipeline

We successfully adapted the CNN architecture to train on custom face photos of Faizan and Muneeb. This required establishing a dedicated pipeline:

```
[Raw Photos (2MB+ JPEG)] 
   ➔ [prepare_faces.py] (loads, grayscales, resizes to 28x28, normalizes, shuffles)
   ➔ [train_faces.py] (trains CNN, saves weights to .npz, saves plots)
   ➔ [realtime_predict.py] (uses camera, Haar Cascades, CLAHE, and saved weights)
```

### Preprocessing & Dataset Compiling ([prepare_faces.py](file:///home/ro919/Projects/CNN_From_Scratch/prepare_faces.py))
Raw camera photos are too large to process efficiently. This script loads images from the folder `Faces/Faizan` and `Faces/Muneeb`, resizes them to **28x28 grayscale pixels**, and normalizes the data to a range between 0.0 and 1.0. The dataset is split (80% train, 20% test) and saved into `faces_dataset.npz`.

### Face Training & Model Export ([train_faces.py](file:///home/ro919/Projects/CNN_From_Scratch/train_faces.py))
Loads the custom dataset, trains a modified network with **2 outputs** (instead of 10), and exports the learned kernel weights and dense weights into `faces_model_weights.npz`. During testing, this reached **100% classification accuracy** on the test set.

### Real-Time Live Webcam Inference ([realtime_predict.py](file:///home/ro919/Projects/CNN_From_Scratch/realtime_predict.py))
This script opens the laptop camera stream. Because feeding a raw room view to a 28x28 face classifier fails, we implemented advanced computer vision preprocessing:

1. **Haar Cascade Face Detection**: Automatically locates face bounding boxes `(x, y, w, h)` in the video frames.
2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Equalizes the contrast of the video frames. In dark or low-light situations, this stretches the shadows and highlights, preventing the face detector and CNN from failing.
3. **Cropping & Inference**: Crops the detected face, resizes it to 28x28, feeds it to the CNN using the saved model weights, and renders the result live on the video screen.
