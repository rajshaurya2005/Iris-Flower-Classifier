import torch
from torch import nn

from iris_classifier.data import load_iris_data
from iris_classifier.model import FlowerClassifier
from iris_classifier.training import evaluate


def test_model_returns_three_scores_per_sample():
    model = FlowerClassifier()
    scores = model(torch.zeros(5, 4))
    assert scores.shape == (5, 3)


def test_iris_split_has_expected_sizes_and_shapes():
    data = load_iris_data()
    assert len(data.train.dataset) == 90
    assert len(data.validation.dataset) == 30
    assert len(data.test.dataset) == 30
    features, labels = next(iter(data.train))
    assert features.shape[1] == 4
    assert labels.dtype == torch.long
    assert len(data.class_names) == 3


def test_evaluation_returns_finite_loss_and_valid_accuracy():
    data = load_iris_data()
    loss, accuracy = evaluate(
        FlowerClassifier(), data.test, nn.CrossEntropyLoss()
    )
    assert torch.isfinite(torch.tensor(loss))
    assert 0 <= accuracy <= 1
