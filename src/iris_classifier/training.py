"""Training and evaluation routines."""

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from iris_classifier.model import FlowerClassifier


def set_seed(seed: int) -> None:
    """Seed random number generators used by the training pipeline."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(
    model: FlowerClassifier, loader: DataLoader, criterion: nn.Module
) -> tuple[float, float]:
    """Return mean loss and accuracy for a data loader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in loader:
            scores = model(features)
            total_loss += criterion(scores, labels).item() * labels.size(0)
            correct += (scores.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train(
    model: FlowerClassifier,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    epochs: int = 200,
    learning_rate: float = 0.001,
    report_every: int = 50,
) -> FlowerClassifier:
    """Train the model and report loss and accuracy at regular intervals."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for features, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        if report_every and (epoch % report_every == 0 or epoch == epochs):
            validation_loss, validation_accuracy = evaluate(
                model, validation_loader, criterion
            )
            print(
                f"Epoch {epoch:>3}/{epochs} | "
                f"train loss {total_loss / total:.4f} | "
                f"validation loss {validation_loss:.4f} | "
                f"validation accuracy {validation_accuracy:.1%}"
            )
    return model
