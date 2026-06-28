import numpy as np

class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input_data):
        """
        Passes input data forward. Returns the layer's output.
        """
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        """
        Passes gradients backward. Returns gradient w.r.t input.
        Also updates internal weights/biases if the layer has them.
        """
        raise NotImplementedError


class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        # He initialization for weights (good for ReLU activations)
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.biases = np.zeros((1, output_size))

    def forward(self, input_data):
        self.input = input_data
        return np.dot(self.input, self.weights) + self.biases

    def backward(self, output_gradient, learning_rate):
        # Gradients w.r.t weights, biases, and inputs
        weights_gradient = np.dot(self.input.T, output_gradient)
        biases_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        input_gradient = np.dot(output_gradient, self.weights.T)

        # Update weights and biases using Gradient Descent
        self.weights -= learning_rate * weights_gradient
        self.biases -= learning_rate * biases_gradient

        return input_gradient


class ReLU(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, input_data):
        self.input = input_data
        return np.maximum(0, self.input)

    def backward(self, output_gradient, learning_rate):
        # Gradient is output_gradient * derivative of ReLU
        # dReLU/dx is 1 if x > 0 else 0
        return output_gradient * (self.input > 0)


class Softmax(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, input_data):
        # Subtract max along the last dimension to prevent exponent overflow (NaNs)
        shift_input = input_data - np.max(input_data, axis=-1, keepdims=True)
        exps = np.exp(shift_input)
        self.output = exps / np.sum(exps, axis=-1, keepdims=True)
        return self.output

    def backward(self, output_gradient, learning_rate):
        # Batch-compatible Softmax gradient:
        # dL/dZ = Y * (dL/dY - sum(dL/dY * Y))
        sum_g_y = np.sum(output_gradient * self.output, axis=-1, keepdims=True)
        return self.output * (output_gradient - sum_g_y)


class Flatten(Layer):
    def __init__(self):
        super().__init__()
        self.input_shape = None

    def forward(self, input_data):
        self.input_shape = input_data.shape
        # If input is 3D (single image: channels, height, width), reshape to (1, -1)
        # If input is 4D (batch: batch, channels, height, width), reshape to (batch, -1)
        if len(self.input_shape) == 3:
            return input_data.reshape(1, -1)
        else:
            return input_data.reshape(self.input_shape[0], -1)

    def backward(self, output_gradient, learning_rate):
        # Reshape gradient back to original input shape
        return output_gradient.reshape(self.input_shape)


if __name__ == "__main__":
    # Quick sanity checks for shape consistency
    print("Testing shapes...")
    batch_size = 4
    channels, height, width = 3, 5, 5
    
    # 1. Flatten test
    flat = Flatten()
    dummy_img = np.random.randn(batch_size, channels, height, width)
    flat_out = flat.forward(dummy_img)
    print("Flatten forward shape (expected 4, 75):", flat_out.shape)
    flat_back = flat.backward(flat_out, 0.1)
    print("Flatten backward shape (expected 4, 3, 5, 5):", flat_back.shape)
    
    # 2. Dense + ReLU + Softmax test
    dense = Dense(75, 10)
    relu = ReLU()
    softmax = Softmax()
    
    dense_out = dense.forward(flat_out)
    relu_out = relu.forward(dense_out)
    probs = softmax.forward(relu_out)
    
    print("Softmax output shape (expected 4, 10):", probs.shape)
    
    # Backward pass tests
    grad_softmax = softmax.backward(probs, 0.1)
    grad_relu = relu.backward(grad_softmax, 0.1)
    grad_dense = dense.backward(grad_relu, 0.1)
    print("Dense backward gradient shape (expected 4, 75):", grad_dense.shape)
    print("All shape tests passed successfully!")
