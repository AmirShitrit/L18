# Obesity Classification using Logistic Regression

This project implements **Logistic Regression** from scratch using **Maximum Likelihood Estimation (MLE)** and **Gradient Descent** to classify individuals as obese or not obese based on their height and weight.

![3D Obesity Classification Visualization](obesity_classification_3d.png)

## Overview

The implementation demonstrates a complete machine learning pipeline without using external libraries like NumPy, Pandas, or Scikit-learn. Only the standard `math` library is used for mathematical operations, and `matplotlib` for visualization.

## Theory

### Logistic Regression

Logistic Regression is a statistical model used for binary classification. Unlike linear regression which predicts continuous values, logistic regression predicts the probability that an instance belongs to a particular class (in this case, obese or not obese).

### The Sigmoid Function

The core of logistic regression is the **sigmoid function** (also called the logistic function):

```
σ(z) = 1 / (1 + e^(-z))
```

Where `z = b₀ + b₁·height + b₂·weight`

The sigmoid function maps any real-valued number to a value between 0 and 1, making it perfect for probability estimation.

**Properties:**
- Output range: (0, 1)
- When z = 0, σ(z) = 0.5 (decision boundary)
- When z → ∞, σ(z) → 1
- When z → -∞, σ(z) → 0

### Maximum Likelihood Estimation (MLE)

MLE is a method for estimating the parameters of a model by maximizing the likelihood that the observed data came from the model with those parameters.

For binary classification, the likelihood function is:

```
L(b₀, b₁, b₂) = ∏ p(xᵢ)^yᵢ · (1 - p(xᵢ))^(1-yᵢ)
```

Where `p(xᵢ)` is the predicted probability for sample i, and `yᵢ` is the actual label (0 or 1).

### Log-Loss (Cross-Entropy Loss)

Instead of maximizing likelihood, we typically minimize the **log-loss** (negative log-likelihood):

```
Log-Loss = -∑ [yᵢ·log(p(xᵢ)) + (1-yᵢ)·log(1-p(xᵢ))]
```

**Benefits of using log-loss:**
- Converts products into sums (computationally easier)
- Prevents numerical underflow
- Creates a convex optimization problem

### Gradient Descent

Gradient Descent is an optimization algorithm that iteratively updates model parameters to minimize the loss function.

**Update rule:**
```
b₀ = b₀ - α · ∂(Log-Loss)/∂b₀
b₁ = b₁ - α · ∂(Log-Loss)/∂b₁
b₂ = b₂ - α · ∂(Log-Loss)/∂b₂
```

Where α is the learning rate (0.0001 in this implementation).

**Gradients:**
```
∂(Log-Loss)/∂b₀ = ∑ (p(xᵢ) - yᵢ)
∂(Log-Loss)/∂b₁ = ∑ (p(xᵢ) - yᵢ) · height_i
∂(Log-Loss)/∂b₂ = ∑ (p(xᵢ) - yᵢ) · weight_i
```

## Dataset

### Training Data (`samples.py`)
- **Size:** 1000 samples
- **Features:**
  - Height (cm): ranging from ~148 to ~201 cm
  - Weight (kg): ranging from ~41 to ~165 kg
- **Target:** Binary classification (0 = not obese, 1 = obese)
- **Distribution:** Balanced mix of obese and non-obese individuals

### Test Data (`test.py`)
- **Size:** 50 samples
- **Features:** Height and weight only (no labels)
- **Purpose:** Evaluate model on unseen data

The dataset is artificially generated but follows intuitive patterns where obesity is generally associated with higher weight relative to height.

## Implementation Details

### Code Structure

1. **`samples.py`** - Training dataset with 1000 labeled samples
2. **`test.py`** - Test dataset with 50 unlabeled samples
3. **`main.py`** - Core implementation containing:
   - `sigmoid(z)` - Sigmoid activation function
   - `predict_prob(height, weight, b0, b1, b2)` - Probability prediction
   - `log_loss(samples, b0, b1, b2)` - Loss calculation
   - `compute_gradients(samples, b0, b1, b2)` - Gradient computation
   - `train_logistic_regression(...)` - Training loop
   - `evaluate_model(...)` - Accuracy evaluation
   - `plot_3d_samples(...)` - 3D visualization

### Training Process

**Parameters:**
- Learning rate: 0.0001
- Iterations: 1000
- Initial weights: b₀ = 0, b₁ = 0, b₂ = 0

**Training Algorithm:**
1. Initialize coefficients to zero
2. For each iteration:
   - Compute predictions for all samples
   - Calculate gradients of log-loss
   - Update coefficients using gradient descent
   - Monitor log-loss every 100 iterations
3. Return trained coefficients

## Results

### Model Performance
- **Accuracy:** 94.80%
- **Final Log-Loss:** 757.74

### Learned Coefficients
- **b₀ (intercept):** 0.298804
- **b₁ (height coefficient):** -10.448878
- **b₂ (weight coefficient):** 20.307440

### Interpretation
- **Weight has a strong positive effect** (b₂ = 20.31): Higher weight increases obesity probability
- **Height has a negative effect** (b₁ = -10.45): Taller individuals are less likely to be obese at the same weight
- The model successfully learned that obesity depends on the weight-to-height ratio

## Visualization

The 3D plot shows:

### Data Points
1. **Blue circles (○)** - Actual non-obese samples (y = 0)
2. **Red triangles (△)** - Actual obese samples (y = 1)
3. **Yellow diamonds (◆)** - 50 random training samples with predicted probabilities
4. **Magenta squares (■)** - 50 test samples with predicted probabilities

### Axes
- **X-axis:** Height (cm)
- **Y-axis:** Obesity response (0 = not obese, 1 = obese)
- **Z-axis:** Weight (kg)

### Sigmoid Surface
The green translucent surface represents the **decision boundary** learned by the model. It shows the predicted probability across all combinations of height and weight in the feature space.

## How to Run

### Prerequisites

This project uses the **uv** virtual environment manager for package management. If you don't have uv installed, you can install it first, or use standard Python virtual environments.

#### Option 1: Using uv (Recommended)

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Create and activate virtual environment:**
   ```bash
   uv venv
   source .venv/bin/activate  # On Linux/Mac
   # or
   .venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies:**
   ```bash
   uv pip install matplotlib
   ```

#### Option 2: Using standard Python venv

1. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Linux/Mac
   # or
   venv\Scripts\activate  # On Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install matplotlib
   ```

#### Option 3: Install globally (Not recommended)

```bash
pip install matplotlib
```

### Running the Program

Once dependencies are installed, run the main script:

```bash
python main.py
```

### Expected Output

The program will display:

1. **Loading confirmation:**
   ```
   Loaded 1000 samples
   ```

2. **Training progress** (every 100 iterations):
   ```
   Training logistic regression using Gradient Descent on log-loss...
   Iteration 100: Log-Loss = 762.74
   Iteration 200: Log-Loss = 761.71
   ...
   Iteration 1000: Log-Loss = 757.74
   ```

3. **Trained model coefficients:**
   ```
   Trained coefficients:
   b0 (intercept) = 0.298804
   b1 (height coefficient) = -10.448878
   b2 (weight coefficient) = 20.307440
   ```

4. **Model performance metrics:**
   ```
   Model accuracy: 94.80%
   Final log-loss: 757.74
   ```

5. **3D visualization:**
   - A matplotlib window will open showing the 3D plot
   - The plot is automatically saved as `obesity_classification_3d.png`
   ```
   3D plot saved as 'obesity_classification_3d.png'
   ```

6. **Example predictions from training data:**
   ```
   Example predictions from training data:
   Height     Weight     Actual     Predicted    Probability
   ------------------------------------------------------------
   179.7      106.6      1          1            1.0000
   182.0      127.4      1          1            1.0000
   ...
   ```

7. **Test set predictions** (new unseen data):
   ```
   Test set predictions (new unseen data):
   Height     Weight     Predicted    Probability
   --------------------------------------------------
   165.3      112.4      1            1.0000
   178.2      68.5       0            0.0000
   ...
   ```

### Project Files

After running, you should have:
- `samples.py` - Training dataset (1000 samples)
- `test.py` - Test dataset (50 samples)
- `main.py` - Main implementation
- `obesity_classification_3d.png` - Generated 3D visualization
- `README.md` - This file
- `PROMPTS.md` - Development history

### Troubleshooting

**Issue: matplotlib not found**
```
Solution: Make sure you've installed matplotlib using the commands above
```

**Issue: No display for 3D plot**
```
Solution: If running on a headless server, the plot will still be saved as 'obesity_classification_3d.png'
```

**Issue: Import error for samples or test**
```
Solution: Make sure samples.py and test.py are in the same directory as main.py
```

## Key Takeaways

1. **No external ML libraries needed** - Everything implemented from scratch using only `math`
2. **Gradient Descent works** - Successfully minimizes log-loss over 1000 iterations
3. **High accuracy** - 94.80% classification accuracy on training data
4. **Good generalization** - Test predictions show high confidence (mostly 0 or 1)
5. **Intuitive results** - Model correctly learns that obesity correlates with higher weight and lower height

## Mathematical Implementation Highlights

### Numerical Stability
The sigmoid function implementation handles large positive and negative values separately to prevent numerical overflow:

```python
if z >= 0:
    return 1.0 / (1.0 + math.exp(-z))
else:
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)
```

### Probability Clipping
To avoid `log(0)` errors, probabilities are clipped to [0.0000001, 0.9999999]:

```python
p = max(min(p, 0.9999999), 0.0000001)
```

## Extensions and Future Work

Potential improvements:
- Add regularization (L1/L2) to prevent overfitting
- Implement mini-batch gradient descent for faster convergence
- Add feature scaling/normalization
- Cross-validation for hyperparameter tuning
- Additional features (age, BMI, etc.)
- Multi-class classification for different obesity levels

## License

This is an educational project demonstrating machine learning fundamentals from scratch.
