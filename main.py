import math
from samples import samples

# Sigmoid function
def sigmoid(z):
    """Compute sigmoid function"""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    else:
        # For numerical stability with large negative values
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)

# Predict probability using logistic regression
def predict_prob(height, weight, b0, b1, b2):
    """Predict probability that person is obese given height and weight"""
    z = b0 + b1 * height + b2 * weight
    return sigmoid(z)

# Compute log-likelihood
def log_likelihood(samples, b0, b1, b2):
    """Compute log-likelihood of the data given parameters"""
    ll = 0.0
    for height, weight, y in samples:
        p = predict_prob(height, weight, b0, b1, b2)
        # Clip probability to avoid log(0)
        p = max(min(p, 0.9999999), 0.0000001)
        if y == 1:
            ll += math.log(p)
        else:
            ll += math.log(1 - p)
    return ll

# Compute gradients
def compute_gradients(samples, b0, b1, b2):
    """Compute gradients of log-likelihood with respect to parameters"""
    grad_b0 = 0.0
    grad_b1 = 0.0
    grad_b2 = 0.0

    for height, weight, y in samples:
        p = predict_prob(height, weight, b0, b1, b2)
        error = y - p
        grad_b0 += error
        grad_b1 += error * height
        grad_b2 += error * weight

    return grad_b0, grad_b1, grad_b2

# Train logistic regression using gradient ascent (maximize log-likelihood)
def train_logistic_regression(samples, learning_rate=0.0001, iterations=1000):
    """Train logistic regression using Maximum Likelihood Estimation"""
    # Initialize parameters
    b0 = 0.0
    b1 = 0.0
    b2 = 0.0

    print("Training logistic regression using Maximum Likelihood Estimation...")

    for i in range(iterations):
        # Compute gradients
        grad_b0, grad_b1, grad_b2 = compute_gradients(samples, b0, b1, b2)

        # Update parameters (gradient ascent)
        b0 += learning_rate * grad_b0
        b1 += learning_rate * grad_b1
        b2 += learning_rate * grad_b2

        # Print progress
        if (i + 1) % 100 == 0:
            ll = log_likelihood(samples, b0, b1, b2)
            print(f"Iteration {i + 1}: Log-Likelihood = {ll:.2f}")

    return b0, b1, b2

# Evaluate model accuracy
def evaluate_model(samples, b0, b1, b2):
    """Evaluate model accuracy on samples"""
    correct = 0
    for height, weight, y in samples:
        p = predict_prob(height, weight, b0, b1, b2)
        prediction = 1 if p >= 0.5 else 0
        if prediction == y:
            correct += 1
    accuracy = correct / len(samples)
    return accuracy

# Plot the data and decision boundary
def plot_samples(samples, b0, b1, b2):
    """Plot samples and sigmoid decision boundary"""
    try:
        import matplotlib.pyplot as plt

        # Separate obese and non-obese samples
        obese_heights = [h for h, w, y in samples if y == 1]
        obese_weights = [w for h, w, y in samples if y == 1]
        non_obese_heights = [h for h, w, y in samples if y == 0]
        non_obese_weights = [w for h, w, y in samples if y == 0]

        # Plot samples
        plt.figure(figsize=(10, 6))
        plt.scatter(non_obese_heights, non_obese_weights, c='blue', label='Not Obese (0)', alpha=0.6)
        plt.scatter(obese_heights, obese_weights, c='red', label='Obese (1)', alpha=0.6)

        # Plot decision boundary
        # Decision boundary is where sigmoid(b0 + b1*h + b2*w) = 0.5
        # This occurs when b0 + b1*h + b2*w = 0
        # Solving for w: w = -(b0 + b1*h) / b2

        if b2 != 0:
            # Get height range
            all_heights = [h for h, w, y in samples]
            min_h = min(all_heights)
            max_h = max(all_heights)

            # Create points for decision boundary
            h_range = [min_h + i * (max_h - min_h) / 100 for i in range(101)]
            w_boundary = [-(b0 + b1 * h) / b2 for h in h_range]

            plt.plot(h_range, w_boundary, 'g-', linewidth=2, label='Decision Boundary')

        plt.xlabel('Height (cm)')
        plt.ylabel('Weight (kg)')
        plt.title('Obesity Classification using Logistic Regression')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('obesity_classification.png', dpi=150, bbox_inches='tight')
        print("\nPlot saved as 'obesity_classification.png'")
        plt.show()

    except ImportError:
        print("\nmatplotlib not available. Skipping plot.")
        print("Install matplotlib to visualize the results: pip install matplotlib")

# Main execution
if __name__ == "__main__":
    print(f"Loaded {len(samples)} samples")

    # Train the model
    b0, b1, b2 = train_logistic_regression(samples, learning_rate=0.0001, iterations=1000)

    print(f"\nTrained coefficients:")
    print(f"b0 (intercept) = {b0:.6f}")
    print(f"b1 (height coefficient) = {b1:.6f}")
    print(f"b2 (weight coefficient) = {b2:.6f}")

    # Evaluate accuracy
    accuracy = evaluate_model(samples, b0, b1, b2)
    print(f"\nModel accuracy: {accuracy * 100:.2f}%")

    # Final log-likelihood
    final_ll = log_likelihood(samples, b0, b1, b2)
    print(f"Final log-likelihood: {final_ll:.2f}")

    # Plot results
    plot_samples(samples, b0, b1, b2)

    # Show example predictions
    print("\nExample predictions:")
    print(f"{'Height':<10} {'Weight':<10} {'Actual':<10} {'Predicted':<12} {'Probability':<12}")
    print("-" * 60)
    for i in range(10):
        h, w, y = samples[i]
        p = predict_prob(h, w, b0, b1, b2)
        pred = 1 if p >= 0.5 else 0
        print(f"{h:<10.1f} {w:<10.1f} {y:<10} {pred:<12} {p:.4f}")
