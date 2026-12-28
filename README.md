# Iris Flower Classifier

[![CI](https://github.com/rajshaurya2005/Iris-Flower-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/rajshaurya2005/Iris-Flower-Classifier/actions/workflows/ci.yml)

A compact PyTorch example that classifies iris flowers from four measured features. It demonstrates a reproducible data split, training-only feature scaling, a feedforward neural network, and held-out evaluation.

## Results

The script reports training loss and validation loss/accuracy every 50 epochs, then prints test accuracy. Results can vary slightly by platform and dependency versions; the test set is held out from training and validation.

## Dataset

The project uses the Iris dataset packaged with scikit-learn: 150 samples, four measurements (sepal length and width, petal length and width), and three classes (Setosa, Versicolor, Virginica). The split is stratified into 90 training, 30 validation, and 30 test samples. `StandardScaler` is fit on the training data only, then applied to validation and test data.

## Install

Requires Python 3.10 or later. Create and activate a virtual environment, then install the package and development tools:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

## Run

```bash
python -m iris_classifier
```

The defaults use seed 42, batch size 16, learning rate 0.001, and 200 epochs. Override them with flags, for example:

```bash
python -m iris_classifier --epochs 100 --batch-size 16 --seed 7
```

## Model

The network maps four standardized features through fully connected layers with 16 and 8 units, ReLU activations, and dropout (0.2), then returns three class scores. It is trained with cross-entropy loss and Adam. See [the architecture notes](docs/architecture.md) for the data and training flow.

## Development

```bash
pytest
ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow. Report bugs through GitHub Issues. For security concerns, see [SECURITY.md](SECURITY.md).

## Project status and limitations

This is an educational baseline, not a production inference service. The script trains from scratch, does not save a model artifact, and is intended for the bundled Iris dataset. Its small test set means reported accuracy is a coarse estimate.

## License

This project is licensed under the [MIT License](LICENSE).
