"""Command-line entry point for training and evaluating the classifier."""

import argparse

from torch import nn

from iris_classifier.data import load_iris_data
from iris_classifier.model import FlowerClassifier
from iris_classifier.training import evaluate, set_seed, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")

    set_seed(args.seed)
    data = load_iris_data(random_state=args.seed, batch_size=args.batch_size)
    model = train(
        FlowerClassifier(),
        data.train,
        data.validation,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    _, accuracy = evaluate(model, data.test, nn.CrossEntropyLoss())
    print(f"Test accuracy: {accuracy:.1%}")


if __name__ == "__main__":
    main()
