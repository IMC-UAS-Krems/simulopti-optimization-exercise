import numpy as np
import matplotlib.pyplot as plt
import torch

# ==========================================
# PART 1: Dataset Generation
# ==========================================

def generate_linear_data(n_samples=100):
    """
    Generate synthetic data for linear regression.
    True model: y = 3x + 2 + noise
    X should be uniformly distributed between -2 and 2.
    Noise should be drawn from N(0, 0.5).
    """
    # np.random.seed(42) # Optional: set seed for reproducibility
    
    # TODO: Generate X and Y
    # X = ...
    # Y = ...
    
    raise NotImplementedError("TODO: Implement generate_linear_data")
    return X, Y

def generate_sine_data(n_samples=100):
    """
    Generate synthetic data for the non-convex sine model.
    True model: y = 2.0 * sin(1.5 * x) + noise
    X should be uniformly distributed between 0 and 5.
    Noise should be drawn from N(0, 0.2).
    """
    # np.random.seed(42)
    
    # TODO: Generate X and Y
    # X = ...
    # Y = ...
    
    raise NotImplementedError("TODO: Implement generate_sine_data")
    return X, Y


# ==========================================
# PART 2: Gradient Descent from Scratch (Numpy)
# ==========================================

def train_linear_gd(X, Y, lr=0.1, epochs=100):
    """
    Train a linear model (y_hat = w*x + b) using standard Gradient Descent.
    """
    w, b = 0.0, 0.0  # Initialization
    loss_history = []
    
    N = len(X)
    
    for epoch in range(epochs):
        # TODO: 1. Forward pass (compute predictions)
        
        # TODO: 2. Compute MSE Loss and append to loss_history
        
        # TODO: 3. Compute Gradients (dw, db) using manual calculus formulas
        
        # TODO: 4. Update parameters using learning rate (lr)
        pass
        
    # raise NotImplementedError("TODO: Implement train_linear_gd")
    return w, b, loss_history

def train_sine_gd(X, Y, lr=0.1, epochs=300):
    """
    Train a non-linear model (y_hat = w2 * sin(w1 * x)) using standard GD.
    Initialize with w1 = 0.8, w2 = 1.0 (A deliberately bad starting point).
    """
    w1, w2 = 0.8, 1.0  # Initialization
    loss_history = []
    w1_history, w2_history = [], []
    
    N = len(X)
    
    for epoch in range(epochs):
        # Track parameter history
        w1_history.append(w1)
        w2_history.append(w2)
        
        # TODO: 1. Forward pass (compute predictions)
        
        # TODO: 2. Compute MSE Loss and append to loss_history
        
        # TODO: 3. Compute Gradients (dw1, dw2) using manual calculus formulas
        
        # TODO: 4. Update parameters using learning rate (lr)
        pass
        
    # raise NotImplementedError("TODO: Implement train_sine_gd")
    return w1_history, w2_history, loss_history


# ==========================================
# PART 3: PyTorch and Adam Optimizer
# ==========================================

def train_linear_adam_pytorch(X, Y, lr=0.1, epochs=100):
    """
    Train the linear model using PyTorch's Adam optimizer.
    """
    # TODO: Convert numpy arrays to torch tensors (dtype=torch.float32)
    # X_t = ...
    # Y_t = ...
    
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    
    # TODO: Initialize torch.optim.Adam
    # optimizer = ...
    
    loss_history = []
    
    for epoch in range(epochs):
        # TODO: Implement the 5-step PyTorch training loop
        # 1. Zero gradients
        # 2. Forward pass
        # 3. Compute loss (use torch.mean)
        # 4. Backward pass
        # 5. Optimizer step
        pass
        
    # raise NotImplementedError("TODO: Implement train_linear_adam_pytorch")
    return w.item(), b.item(), loss_history

def train_sine_adam_pytorch(X, Y, lr=0.1, epochs=300):
    """
    Train the non-linear sine model using PyTorch's Adam optimizer.
    Initialize with w1 = 0.8, w2 = 1.0.
    """
    # TODO: Convert numpy arrays to torch tensors
    
    w1 = torch.tensor(0.8, requires_grad=True)
    w2 = torch.tensor(1.0, requires_grad=True)
    
    # TODO: Initialize torch.optim.Adam
    
    loss_history = []
    w1_history, w2_history = [], []
    
    for epoch in range(epochs):
        # TODO: Implement the PyTorch training loop
        # Remember to append w1.item() and w2.item() to their respective history lists
        pass
        
    # raise NotImplementedError("TODO: Implement train_sine_adam_pytorch")
    return w1_history, w2_history, loss_history


# ==========================================
# PART 4: Evaluation and Visualization Utility
# ==========================================

def plot_loss_surface(X, Y, gd_w1_hist, gd_w2_hist, adam_w1_hist, adam_w2_hist):
    """
    PROVIDED CODE: You do not need to edit this function.
    Plots the contour landscape of the Sine model's MSE loss and overlays
    the trajectories of standard Gradient Descent and Adam.
    """
    print("Generating loss surface contour plot. This might take a few seconds...")
    W1_range = np.linspace(0.5, 2.5, 100)
    W2_range = np.linspace(0.0, 3.0, 100)
    W1, W2 = np.meshgrid(W1_range, W2_range)

    # Compute loss surface
    Z = np.zeros_like(W1)
    for i in range(W1.shape[0]):
        for j in range(W1.shape[1]):
            y_pred = W2[i,j] * np.sin(W1[i,j] * X)
            Z[i,j] = np.mean((y_pred - Y)**2)

    plt.figure(figsize=(10, 7))
    plt.contourf(W1, W2, Z, levels=50, cmap='viridis')
    plt.colorbar(label='MSE Loss')
    
    # Plot trajectories
    plt.plot(gd_w1_hist, gd_w2_hist, color='red', label='GD Trajectory', marker='o', markersize=3, alpha=0.7)
    plt.plot(adam_w1_hist, adam_w2_hist, color='cyan', label='Adam Trajectory', marker='x', markersize=3, alpha=0.7)
    
    # Plot starting point and true minimum
    plt.scatter(0.8, 1.0, color='orange', marker='s', s=100, label='Start Point (0.8, 1.0)')
    plt.scatter(1.5, 2.0, color='white', marker='*', s=250, label='Global Minimum (1.5, 2.0)')
    
    plt.title("Optimization Trajectory on Non-Convex Loss Surface")
    plt.xlabel("w1 (frequency)")
    plt.ylabel("w2 (amplitude)")
    plt.legend()
    plt.show()


# ==========================================
# MAIN EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    
    print("--- Generating Data ---")
    X_lin, Y_lin = generate_linear_data()
    X_sine, Y_sine = generate_sine_data()
    
    # Task 4.1: Linear Regression Comparison
    print("\n--- Training Linear Models ---")
    # TODO: Train using train_linear_gd
    # TODO: Train using train_linear_adam_pytorch
    # TODO: Plot the loss history for both on the same graph
    
    # Task 4.2: Non-Convex Comparison
    print("\n--- Training Non-Linear Sine Models ---")
    # TODO: Train using train_sine_gd
    # TODO: Train using train_sine_adam_pytorch
    # TODO: Plot the fitted curves over the scatter plot of the true data
    
    # Task 4.3: Loss Surface Visualization
    print("\n--- Visualizing Trajectories ---")
    # TODO: Call plot_loss_surface(...) using the histories returned from your sine model training
    
    print("\nProcessing complete. Please ensure your plots are saved or displayed for your report.")
