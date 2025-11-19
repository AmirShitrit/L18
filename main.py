import math
from samples import samples
from test import test_samples

def sigmoid(z):
    """Compute sigmoid function"""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    else:
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)

def predict_prob(height, weight, b0, b1, b2):
    """Predict probability that person is obese given height and weight"""
    z = b0 + b1 * height + b2 * weight
    return sigmoid(z)

def log_loss(samples, b0, b1, b2):
    """Compute log-loss (negative log-likelihood) of the data given parameters"""
    loss = 0.0
    for height, weight, y in samples:
        p = predict_prob(height, weight, b0, b1, b2)
        p = max(min(p, 0.9999999), 0.0000001)
        if y == 1:
            loss -= math.log(p)
        else:
            loss -= math.log(1 - p)
    return loss

def compute_gradients(samples, b0, b1, b2):
    """Compute gradients for gradient descent on log-loss"""
    grad_b0 = 0.0
    grad_b1 = 0.0
    grad_b2 = 0.0

    for height, weight, y in samples:
        p = predict_prob(height, weight, b0, b1, b2)
        error = p - y
        grad_b0 += error
        grad_b1 += error * height
        grad_b2 += error * weight

    return grad_b0, grad_b1, grad_b2

def train_logistic_regression(samples, learning_rate=0.0001, iterations=1000):
    """Train logistic regression using Gradient Descent on log-loss"""
    b0 = 0.0
    b1 = 0.0
    b2 = 0.0

    print("Training logistic regression using Gradient Descent on log-loss...")

    for i in range(iterations):
        grad_b0, grad_b1, grad_b2 = compute_gradients(samples, b0, b1, b2)

        b0 -= learning_rate * grad_b0
        b1 -= learning_rate * grad_b1
        b2 -= learning_rate * grad_b2

        if (i + 1) % 100 == 0:
            loss = log_loss(samples, b0, b1, b2)
            print(f"Iteration {i + 1}: Log-Loss = {loss:.2f}")

    return b0, b1, b2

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

def plot_3d_samples(samples, b0, b1, b2):
    """Plot samples and sigmoid surface in 3D"""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        import random

        obese_heights = [h for h, w, y in samples if y == 1]
        obese_weights = [w for h, w, y in samples if y == 1]
        obese_labels = [1 for _ in obese_heights]

        non_obese_heights = [h for h, w, y in samples if y == 0]
        non_obese_weights = [w for h, w, y in samples if y == 0]
        non_obese_labels = [0 for _ in non_obese_heights]

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(non_obese_heights, non_obese_labels, non_obese_weights,
                  c='blue', marker='o', label='Not Obese (0)', alpha=0.6, s=20)
        ax.scatter(obese_heights, obese_labels, obese_weights,
                  c='red', marker='^', label='Obese (1)', alpha=0.6, s=20)

        random_samples = random.sample(samples, 50)
        pred_heights = [h for h, w, y in random_samples]
        pred_weights = [w for h, w, y in random_samples]
        pred_probs = [predict_prob(h, w, b0, b1, b2) for h, w, y in random_samples]

        ax.scatter(pred_heights, pred_probs, pred_weights,
                  c='yellow', marker='D', edgecolors='black', linewidths=0.5,
                  label='Predicted (50 samples)', alpha=0.9, s=40)

        test_heights = [h for h, w in test_samples]
        test_weights = [w for h, w in test_samples]
        test_predictions = [predict_prob(h, w, b0, b1, b2) for h, w in test_samples]

        ax.scatter(test_heights, test_predictions, test_weights,
                  c='magenta', marker='s', edgecolors='darkmagenta', linewidths=1,
                  label='Test Set Predictions (50 new samples)', alpha=0.9, s=50)

        all_heights = [h for h, w, y in samples]
        all_weights = [w for h, w, y in samples]
        min_h = min(all_heights)
        max_h = max(all_heights)
        min_w = min(all_weights)
        max_w = max(all_weights)

        h_range = [min_h + i * (max_h - min_h) / 50 for i in range(51)]
        w_range = [min_w + i * (max_w - min_w) / 50 for i in range(51)]

        H = []
        W = []
        P = []

        for h in h_range:
            for w in w_range:
                H.append(h)
                W.append(w)
                P.append(predict_prob(h, w, b0, b1, b2))

        ax.plot_trisurf(H, P, W, alpha=0.3, color='green',
                       label='Sigmoid Surface')

        ax.set_xlabel('Height (cm)', fontsize=10)
        ax.set_ylabel('Obesity (0=No, 1=Yes)', fontsize=10)
        ax.set_zlabel('Weight (kg)', fontsize=10)
        ax.set_title('3D Obesity Classification with Sigmoid Surface\nUsing Maximum Likelihood Estimates and Gradient Descent',
                    fontsize=12)
        ax.legend(loc='upper left')

        ax.view_init(elev=20, azim=45)

        plt.savefig('obesity_classification_3d.png', dpi=150, bbox_inches='tight')
        print("\n3D plot saved as 'obesity_classification_3d.png'")
        plt.show()

    except ImportError:
        print("\nmatplotlib not available. Skipping plot.")
        print("Install matplotlib to visualize the results: pip install matplotlib")

if __name__ == "__main__":
    print(f"Loaded {len(samples)} samples")

    b0, b1, b2 = train_logistic_regression(samples, learning_rate=0.0001, iterations=1000)

    print(f"\nTrained coefficients:")
    print(f"b0 (intercept) = {b0:.6f}")
    print(f"b1 (height coefficient) = {b1:.6f}")
    print(f"b2 (weight coefficient) = {b2:.6f}")

    accuracy = evaluate_model(samples, b0, b1, b2)
    print(f"\nModel accuracy: {accuracy * 100:.2f}%")

    final_loss = log_loss(samples, b0, b1, b2)
    print(f"Final log-loss: {final_loss:.2f}")

    plot_3d_samples(samples, b0, b1, b2)

    print("\nExample predictions from training data:")
    print(f"{'Height':<10} {'Weight':<10} {'Actual':<10} {'Predicted':<12} {'Probability':<12}")
    print("-" * 60)
    for i in range(10):
        h, w, y = samples[i]
        p = predict_prob(h, w, b0, b1, b2)
        pred = 1 if p >= 0.5 else 0
        print(f"{h:<10.1f} {w:<10.1f} {y:<10} {pred:<12} {p:.4f}")

    print("\nTest set predictions (new unseen data):")
    print(f"{'Height':<10} {'Weight':<10} {'Predicted':<12} {'Probability':<12}")
    print("-" * 50)
    for i in range(10):
        h, w = test_samples[i]
        p = predict_prob(h, w, b0, b1, b2)
        pred = 1 if p >= 0.5 else 0
        print(f"{h:<10.1f} {w:<10.1f} {pred:<12} {p:.4f}")