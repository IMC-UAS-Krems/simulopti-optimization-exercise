# Programming Assignment: Gradient Descent (From Scratch) vs. Adam

## Objective
In this assignment, you will explore the differences between standard optimization and modern adaptive algorithms. You will:
1. Implement standard **Gradient Descent (GD)** from scratch using `numpy` and manual calculus.
2. Use **PyTorch's** built-in **Adam** optimizer (`torch.optim.Adam`) and Autograd.
3. Compare how both algorithms handle a simple Linear Regression model (Convex) versus a Non-linear Sine model (Highly non-convex).

## Part 1: Dataset Generation
First, you will generate synthetic datasets for both models using `numpy`.

**Task 1.1: Linear Data**
Write a function to generate data from the true model $y = 3x + 2$ with added Gaussian noise.
*   Generate $X$ as 100 random points uniformly distributed between -2 and 2.
*   Generate $Y = 3X + 2 + \epsilon$, where $\epsilon \sim \mathcal{N}(0, 0.5)$.

**Task 1.2: Non-linear Data**
Write a function to generate data from the true model $y = 2.0 \sin(1.5 x)$ with added noise.
*   Generate $X$ as 100 random points uniformly distributed between 0 and 5.
*   Generate $Y = 2.0 \sin(1.5 X) + \epsilon$, where $\epsilon \sim \mathcal{N}(0, 0.2)$.

## Part 2: Gradient Descent from Scratch (Numpy)

**Task 2.1: Analytic Gradients (Linear Model)**
The linear model is $\hat{y} = w x + b$. The loss function is the Mean Squared Error (MSE). In your report, write out the manual partial derivatives of the MSE loss with respect to $w$ and $b$.

**Task 2.2: Implement Numpy Gradient Descent**
Implement a Python function for standard Gradient Descent to train the linear model.

```python
def train_linear_gd(X, Y, lr=0.1, epochs=100):
    w, b = 0.0, 0.0 # Initialize weights
    loss_history = []
    
    for epoch in range(epochs):
        # 1. Forward pass: compute predictions (y_hat)
        # YOUR CODE HERE
        
        # 2. Compute MSE Loss and append to loss_history
        # YOUR CODE HERE
        
        # 3. Compute Gradients (dw, db) using the formulas you derived
        # YOUR CODE HERE
        
        # 4. Update parameters using learning rate (lr)
        # YOUR CODE HERE
        
    return w, b, loss_history
```

**Task 2.3: The Non-Convex Model**
Our second model is a non-linear function parameterized by $w_1$ (frequency) and $w_2$ (amplitude): $\hat{y} = w_2 \sin(w_1 x)$.
1. Derive the partial derivatives of the MSE loss with respect to $w_1$ and $w_2$. Put these in your report.
2. Write `train_sine_gd(X, Y, lr, epochs)` using these new manual gradients. Initialize your weights at a "bad" starting point: $w_1 = 0.8$, $w_2 = 1.0$.

## Part 3: Enter PyTorch and the Adam Optimizer
Standard gradient descent struggles with non-convex surfaces. Deriving gradients by hand is also tedious. You will now use **PyTorch** to solve the non-convex Sine model using the **Adam** optimizer and Automatic Differentiation.

**Task 3.1: Data Conversion**
Convert your `numpy` arrays $X$ and $Y$ from Task 1.2 into PyTorch tensors.
```python
import torch

# Convert numpy arrays to torch tensors (float32)
X_t = torch.tensor(X, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)
```

**Task 3.2: PyTorch Training Loop**
Write a training loop using `torch.optim.Adam`. Notice how you *do not* need to provide the derivative formulas you derived in Task 2.3; PyTorch calculates them automatically!

```python
def train_sine_adam_pytorch(X_t, Y_t, lr=0.1, epochs=300):
    # Initialize tensors for parameters. 
    # requires_grad=True tells PyTorch to track operations for calculus!
    w1 = torch.tensor(0.8, requires_grad=True) 
    w2 = torch.tensor(1.0, requires_grad=True)
    
    # Initialize the standard Adam optimizer
    optimizer = torch.optim.Adam([w1, w2], lr=lr)
    
    loss_history = []
    w1_history, w2_history = [], []
    
    for epoch in range(epochs):
        # 1. Zero out the gradients from the previous step
        optimizer.zero_grad()
        
        # 2. Forward pass: compute predictions
        # YOUR CODE HERE (e.g., y_hat = w2 * torch.sin(w1 * X_t))
        
        # 3. Compute MSE Loss using torch.mean()
        # YOUR CODE HERE
        
        # 4. Backward pass: Autograd computes the gradients automatically!
        loss.backward()
        
        # 5. Optimizer step: Adam updates the weights
        optimizer.step()
        
        # Track history (using .item() to get the Python float from the tensor)
        loss_history.append(loss.item())
        w1_history.append(w1.item())
        w2_history.append(w2.item())
        
    return w1_history, w2_history, loss_history
```

## Part 4: Evaluation and Visualization
Now we pit your manual Gradient Descent against PyTorch's Adam.

**Task 4.1: Linear Regression Comparison**
Train the linear model using your `train_linear_gd` (lr=0.1) and a PyTorch version (using Adam, lr=0.1). Plot the `loss_history` of both optimizers on the same graph. Both should easily find the global minimum for this convex problem.

**Task 4.2: Non-Convex Comparison (The Trap)**
1. Train the Sine model using your `train_sine_gd` (lr=0.1) for 300 epochs.
2. Train the Sine model using `train_sine_adam_pytorch` (lr=0.1) for 300 epochs.
3. Plot the final fitted curves for both optimizers overlaying a scatter plot of the true data.

**Task 4.3: Loss Surface Visualization**
Use the provided code to plot the parameter trajectories over the loss surface contour. 
*(Hint: Make sure you pass the history lists of $w_1$ and $w_2$ collected during training).*

```python
import matplotlib.pyplot as plt

# Assuming you have: gd_w1_hist, gd_w2_hist, adam_w1_hist, adam_w2_hist
W1_range = np.linspace(0.5, 2.5, 100)
W2_range = np.linspace(0.0, 3.0, 100)
W1, W2 = np.meshgrid(W1_range, W2_range)

# Compute loss surface
Z = np.zeros_like(W1)
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        y_pred = W2[i,j] * np.sin(W1[i,j] * X)
        Z[i,j] = np.mean((y_pred - Y)**2)

plt.contourf(W1, W2, Z, levels=50, cmap='viridis')
plt.plot(gd_w1_hist, gd_w2_hist, color='red', label='GD Trajectory', marker='o', markersize=3)
plt.plot(adam_w1_hist, adam_w2_hist, color='cyan', label='Adam Trajectory', marker='x', markersize=3)
plt.scatter(1.5, 2.0, color='white', marker='*', s=200, label='Global Minimum')
plt.legend()
plt.title("Optimization Trajectory on Non-Convex Loss Surface")
plt.xlabel("w1 (frequency)")
plt.ylabel("w2 (amplitude)")
plt.show()
```

Now look at the contour plot generated in Task 4.3. Explain what happened to standard Gradient Descent. Why did the red trajectory stop moving before reaching the white star (the global minimum)?
