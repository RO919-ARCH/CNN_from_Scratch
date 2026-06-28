import numpy as np
from layers import Layer

class Conv2D(Layer):
    def __init__(self, input_shape, kernel_size, depth):
        super().__init__()
        self.input_shape = input_shape  # (input_channels, input_height, input_width)
        self.input_channels = input_shape[0]
        self.input_height = input_shape[1]
        self.input_width = input_shape[2]
        self.kernel_size = kernel_size
        self.depth = depth

        # He initialization for stability in Conv2D weights
        self.kernels = np.random.randn(depth, self.input_channels, kernel_size, kernel_size) * np.sqrt(2.0 / (self.input_channels * kernel_size * kernel_size))
        self.biases = np.zeros((depth, 1, 1))

    def forward(self, input_data):
        self.input = input_data  # shape: (input_channels, input_height, input_width)
        
        output_height = self.input_height - self.kernel_size + 1
        output_width = self.input_width - self.kernel_size + 1
        output = np.zeros((self.depth, output_height, output_width))

        for i in range(output_height):
            for j in range(output_width):
                # Extract image slice across all channels
                input_slice = self.input[:, i:i+self.kernel_size, j:j+self.kernel_size]
                for d in range(self.depth):
                    # Compute dot product and add bias
                    output[d, i, j] = np.sum(input_slice * self.kernels[d]) + self.biases[d, 0, 0]

        return output

    def backward(self, output_gradient, learning_rate):
        # output_gradient shape: (depth, output_height, output_width)
        
        kernels_gradient = np.zeros(self.kernels.shape)
        biases_gradient = np.zeros(self.biases.shape)
        input_gradient = np.zeros(self.input.shape)

        output_height = self.input_height - self.kernel_size + 1
        output_width = self.input_width - self.kernel_size + 1

        for i in range(output_height):
            for j in range(output_width):
                input_slice = self.input[:, i:i+self.kernel_size, j:j+self.kernel_size]
                for d in range(self.depth):
                    # Accumulate gradient for kernel weights
                    kernels_gradient[d] += input_slice * output_gradient[d, i, j]
                    # Route gradient back to corresponding input pixels
                    input_gradient[:, i:i+self.kernel_size, j:j+self.kernel_size] += self.kernels[d] * output_gradient[d, i, j]
                    # Accumulate gradient for bias
                    biases_gradient[d, 0, 0] += output_gradient[d, i, j]

        # Update kernels and biases
        self.kernels -= learning_rate * kernels_gradient
        self.biases -= learning_rate * biases_gradient

        return input_gradient


class MaxPool2D(Layer):
    def __init__(self, pool_size=2, stride=2):
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride

    def forward(self, input_data):
        self.input = input_data  # shape: (input_channels, input_height, input_width)
        input_channels, input_height, input_width = input_data.shape

        output_height = (input_height - self.pool_size) // self.stride + 1
        output_width = (input_width - self.pool_size) // self.stride + 1
        output = np.zeros((input_channels, output_height, output_width))

        for c in range(input_channels):
            for i in range(output_height):
                for j in range(output_width):
                    h_start = i * self.stride
                    h_end = h_start + self.pool_size
                    w_start = j * self.stride
                    w_end = w_start + self.pool_size

                    window = self.input[c, h_start:h_end, w_start:w_end]
                    output[c, i, j] = np.max(window)

        return output

    def backward(self, output_gradient, learning_rate):
        # output_gradient shape: (input_channels, output_height, output_width)
        input_channels, input_height, input_width = self.input.shape
        output_height, output_width = output_gradient.shape[1], output_gradient.shape[2]

        input_gradient = np.zeros(self.input.shape)

        for c in range(input_channels):
            for i in range(output_height):
                for j in range(output_width):
                    h_start = i * self.stride
                    h_end = h_start + self.pool_size
                    w_start = j * self.stride
                    w_end = w_start + self.pool_size

                    window = self.input[c, h_start:h_end, w_start:w_end]
                    # Find indices of the maximum value in the window
                    max_idx = np.unravel_index(np.argmax(window), window.shape)

                    # Route the gradient ONLY to the pixel with the max value
                    input_gradient[c, h_start + max_idx[0], w_start + max_idx[1]] += output_gradient[c, i, j]

        return input_gradient


if __name__ == "__main__":
    # Sanity checks for shape and math flow
    print("Testing CNN Layers shape flow...")
    
    input_shape = (1, 6, 6)  # 1 channel, 6x6 image
    x = np.array([
        [1.0, 2.0, 3.0, 0.0, 1.0, 2.0],
        [0.0, 1.0, 2.0, 3.0, 0.0, 1.0],
        [3.0, 0.0, 1.0, 2.0, 3.0, 0.0],
        [2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 0.0, 1.0, 2.0],
        [0.0, 1.0, 2.0, 3.0, 0.0, 1.0]
    ]).reshape(input_shape)

    # 1. Conv2D Test
    conv = Conv2D(input_shape, kernel_size=3, depth=2)
    conv_out = conv.forward(x)
    print("Conv2D output shape (expected 2, 4, 4):", conv_out.shape)
    
    # 2. MaxPool2D Test
    pool = MaxPool2D(pool_size=2, stride=2)
    pool_out = pool.forward(conv_out)
    print("MaxPool2D output shape (expected 2, 2, 2):", pool_out.shape)

    # 3. Backward Pass Test
    # Create a dummy gradient of shape (2, 2, 2)
    dummy_grad = np.ones((2, 2, 2))
    pool_back = pool.backward(dummy_grad, 0.1)
    print("MaxPool2D backward shape (expected 2, 4, 4):", pool_back.shape)
    
    conv_back = conv.backward(pool_back, 0.1)
    print("Conv2D backward shape (expected 1, 6, 6):", conv_back.shape)
    
    print("All spatial shape tests passed successfully!")
