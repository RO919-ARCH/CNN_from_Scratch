import numpy as np

def mse(y_true, y_pred):
    """
    Computes the Mean Squared Error (MSE) loss.
    """
    return np.mean((y_true - y_pred) ** 2)

def mse_prime(y_true, y_pred):
    """
    Computes the derivative (gradient) of MSE loss with respect to y_pred.
    """
    return 2 * (y_pred - y_true) / y_true.size

def categorical_cross_entropy(y_true, y_pred):
    """
    Computes the Categorical Cross-Entropy (CCE) loss.
    Clips y_pred to prevent log(0) which causes NaN.
    """
    y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

def categorical_cross_entropy_prime(y_true, y_pred):
    """
    Computes the derivative (gradient) of CCE loss with respect to y_pred.
    Clips y_pred to prevent division by zero.
    """
    y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    return -(y_true / y_pred) / y_true.shape[0]

if __name__ == "__main__":
    # Quick sanity check tests
    y_t = np.array([[1.0, 0.0, 0.0]])
    y_p = np.array([[0.8, 0.1, 0.1]])
    
    print("MSE Loss:", mse(y_t, y_p))
    print("MSE Gradient:\n", mse_prime(y_t, y_p))
    
    print("\nCCE Loss:", categorical_cross_entropy(y_t, y_p))
    print("CCE Gradient:\n", categorical_cross_entropy_prime(y_t, y_p))

