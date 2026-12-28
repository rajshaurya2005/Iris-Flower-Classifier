# Architecture and workflow

`iris_classifier.data.load_iris_data` obtains the dataset through scikit-learn, creates stratified 60/20/20 train/validation/test splits, and fits a `StandardScaler` only on the training features. It returns shuffled training batches and deterministic validation and test batches.

`FlowerClassifier` is a three-layer multilayer perceptron: 4 → 16 → 8 → 3. ReLU follows each hidden layer, dropout with probability 0.2 regularizes hidden activations, and the final layer returns logits for cross-entropy loss.

`training.train` updates parameters with Adam and reports validation metrics at the configured interval. `training.evaluate` computes sample-weighted mean loss and accuracy without gradients. `cli.main` wires the components together and evaluates the held-out test set once after training.

## Reproducibility

The CLI seeds Python, NumPy, and PyTorch and uses the same seed for stratified splits. Exact numerical results may still differ across hardware and library releases. Dependency ranges are declared in `pyproject.toml`; use a project lock file when preparing a deployment or a fully pinned environment.
