# Step-by-Step Guide: Building a CNN from Scratch in Python

This guide walks you through building your own Convolutional Neural Network (CNN) from scratch using only **NumPy**. It is structured in the exact order you should write and test your code.

For each step, you will find:
1. The mathematical formulas (in plain text).
2. The logic and dimensions of inputs/outputs.
3. A structural code skeleton to fill in.

---

## The Big Picture Architecture
You will build a network that operates like this:
```
[Input Image (1x28x28)] 
   ➔ [Conv2D] (extracts features)
   ➔ [ReLU] (adds non-linearity)
   ➔ [MaxPool2D] (reduces spatial size)
   ➔ [Flatten] (reshapes 3D volume to 1D vector)
   ➔ [Dense] (classifies features)
   ➔ [Softmax] (produces probability scores)
```

---

## Phase 1: Mathematical Loss Functions (losses.py)

Before building layers, you need a way to measure predictions and calculate the starting gradient.

### 1. Mean Squared Error (MSE)
Used for regression or basic testing.
* **Loss Formula**: 
  MSE = Mean of ( (y_true - y_pred)^2 )
* **Gradient Formula** (derivative w.r.t y_pred):
  dLoss / d(y_pred) = 2 * (y_pred - y_true) / total_elements

### 2. Categorical Cross-Entropy (CCE)
Used for multi-class classification (like MNIST digits 0-9).
* **Loss Formula**: 
  CCE = - Sum of ( y_true * log(y_pred) ) / batch_size
  *Hint: Clip y_pred between 1e-15 and (1 - 1e-15) before taking the log to prevent log(0) which results in NaN.*
* **Gradient Formula** (derivative w.r.t y_pred):
  dLoss / d(y_pred) = -(y_true / y_pred) / batch_size

---

## Phase 2: The Core Network Layers (layers.py)

Every layer in your network will inherit from a base `Layer` class to maintain a consistent interface.

```python
class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input_data):
        # Passes input data forward. Returns the layer's output.
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        # Passes gradients backward. Returns gradient w.r.t input.
        # Also updates internal weights/biases if the layer has them.
        raise NotImplementedError
```

### 1. Dense (Fully Connected) Layer
Performs a linear transformation.
* **Forward Pass**:
  $$Output = Input \cdot Weights + Biases$$
  * Dimensions:
    * `Input`: (batch_size, input_features)
    * `Weights`: (input_features, output_features)
    * `Biases`: (1, output_features)
    * `Output`: (batch_size, output_features)

* **Backward Pass**:
  Given `output_gradient` (dL/dOutput):
  1. Gradient w.r.t Weights ($dW$):
     $$dW = Input^T \cdot output\_gradient$$
  2. Gradient w.r.t Biases ($dB$):
     $$dB = Sum of output\_gradient along the batch dimension$$
  3. Gradient w.r.t Input ($dX$):
     $$dX = output\_gradient \cdot Weights^T$$
  4. **Update Parameters**:
     $$Weights = Weights - learning\_rate \cdot dW$$
     $$Biases = Biases - learning\_rate \cdot dB$$
  5. Return `input_gradient` ($dX$) to the previous layer.

### 2. ReLU Activation Layer
Applies the Rectified Linear Unit element-wise.
* **Forward Pass**:
  $$f(x) = \max(0, x)$$
* **Backward Pass**:
  Given `output_gradient`:
  $$input\_gradient = output\_gradient \cdot (1 \text{ if } input > 0 \text{ else } 0)$$
  *Hint: Use numpy boolean indexing or multiplication (`output_gradient * (self.input > 0)`).*

### 3. Softmax Activation Layer
Turns output logits into probability scores.
* **Forward Pass**:
  $$y_i = \frac{e^{z_i}}{\sum e^{z_j}}$$
  *Hint: Subtract the maximum value in the input vector from all elements before exponentiating. This prevents overflow (large numbers crashing Python).*
* **Backward Pass**:
  Given `output_gradient` (dL/dy):
  $$input\_gradient = y \cdot (output\_gradient - \sum (output\_gradient \cdot y))$$
  Where `y` is the Softmax output computed in the forward pass.

### 4. Flatten Layer
Reshapes 3D volumes into 1D vectors so they can enter the Dense layer.
* **Forward Pass**:
  Reshape input of shape `(batch_size, channels, height, width)` to `(batch_size, channels * height * width)`.
  *Note: Remember to store the original input shape so you can reverse it!*
* **Backward Pass**:
  Reshape the `output_gradient` back to the original shape: `(batch_size, channels, height, width)`.

---

## Phase 3: Spatial Convolutional Layers (cnn_layers.py)

This is the core of a CNN. These layers operate on 3D spatial grids.

### 1. Conv2D Layer
Filters slide over input images to detect local patterns.
* **Weights**:
  * Shape: `(depth, input_channels, kernel_size, kernel_size)`
  * `depth`: Number of filters/kernels (leads to output channels).
  * `kernel_size`: Height and width of the filter (commonly 3x3 or 5x5).
* **Biases**:
  * Shape: `(depth, 1, 1)` (one bias per filter).

* **Forward Pass (Single Image)**:
  For each filter $d$ and each input channel $c$, perform a 2D cross-correlation:
  $$Output[d, i, j] = \sum_{c} \sum_{p,q} ( Input[c, i+p, j+q] \cdot Kernel[d, c, p, q] ) + Bias[d]$$
  * Dimensions:
    * `output_height` = `input_height - kernel_size + 1`
    * `output_width` = `input_width - kernel_size + 1`

* **Backward Pass (Single Image)**:
  Given `output_gradient` of shape `(depth, output_height, output_width)`:
  1. **Bias Gradient** ($dB$):
     $$dB[d] = \sum_{i,j} output\_gradient[d, i, j]$$
  2. **Kernel Gradient** ($dK$):
     Cross-correlation of input and output gradient:
     $$dK[d, c, p, q] = \sum_{i,j} Input[c, i+p, j+q] \cdot output\_gradient[d, i, j]$$
  3. **Input Gradient** ($dX$):
     Distribute gradients back to pixels that contributed to the forward pass:
     $$dX[c, i+p, j+q] += Kernel[d, c, p, q] \cdot output\_gradient[d, i, j]$$
  4. **Update Parameters**:
     $$Kernels = Kernels - learning\_rate \cdot dK$$
     $$Biases = Biases - learning\_rate \cdot dB$$

### 2. MaxPool2D Layer
Reduces spatial resolution (width/height) by choosing the maximum value in a window.
* **Forward Pass**:
  For each channel $c$, slide a window (usually 2x2 with stride of 2) across the input. Save the maximum value in that window.
  $$Output[c, i, j] = \max(Input[c, \text{window}])$$

* **Backward Pass**:
  Find the exact coordinate $(h, w)$ of the maximum element inside the forward window. Route the `output_gradient[c, i, j]` directly to that pixel in the `input_gradient` map. All other pixels in the window receive a gradient of $0$.

---

## Phase 4: Training & Integration (train.py)

Once all layers are written, assemble them.

1. **Load data**: Use `load_mnist()` from `dataset.py`.
2. **Instantiate network list**:
   ```python
   network = [
       Conv2D(input_shape=(1, 28, 28), kernel_size=3, depth=2),
       ReLU(),
       MaxPool2D(pool_size=2, stride=2),
       Flatten(),
       Dense(input_size=338, output_size=10),
       Softmax()
   ]
   ```
3. **Training Loop**:
   * Loop through training epochs.
   * For each training image `x` and label `y`:
     * **Forward Pass**: Pass output of layer $N$ as input to layer $N+1$.
     * **Compute Loss**: Calculate categorical cross-entropy loss.
     * **Starting Gradient**: Compute `categorical_cross_entropy_prime(y, model_output)`.
     * **Backward Pass**: Loop through the `network` in **reversed** order. Pass the gradient backward through each layer's `.backward(grad, learning_rate)` method, updating the gradient variable at each step.
4. **Evaluate**: Pass test images forward through the model and calculate accuracy.
5. **Plot**: Plot the training loss and accuracy over time using `matplotlib`.

---

## Recommendations for Building
* **Start Small**: Implement `losses.py` first.
* **Build Feedforward First**: Write `Dense`, `ReLU`, `Softmax`, and `Flatten` in `layers.py`. You can test these by building a simple standard Dense Network (Multi-Layer Perceptron) on flattened MNIST data before tackling convolutions.
* **Build CNN Layers Last**: Write `Conv2D` and `MaxPool2D` in `cnn_layers.py`. These require nested loops and index matching, so they are the most challenging part of the project.
* **Use Debug Prints**: Check shapes (`.shape`) of inputs and outputs in forward and backward passes. They must match the expected dimensions exactly!
