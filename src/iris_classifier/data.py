"""Dataset loading, splitting, scaling, and batching."""

from dataclasses import dataclass

import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class IrisData:
    """Prepared loaders and metadata for the Iris classification task."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    feature_names: list[str]
    class_names: list[str]


def load_iris_data(
    *, random_state: int = 42, batch_size: int = 16
) -> IrisData:
    """Load a stratified 60/20/20 split, scaling from training data only."""
    iris = load_iris()
    features, labels = iris.data, iris.target
    train_x, temp_x, train_y, temp_y = train_test_split(
        features,
        labels,
        test_size=0.4,
        random_state=random_state,
        stratify=labels,
    )
    validation_x, test_x, validation_y, test_y = train_test_split(
        temp_x,
        temp_y,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_y,
    )

    scaler = StandardScaler().fit(train_x)

    def make_loader(x, y, *, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(scaler.transform(x), dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return IrisData(
        train=make_loader(train_x, train_y, shuffle=True),
        validation=make_loader(validation_x, validation_y, shuffle=False),
        test=make_loader(test_x, test_y, shuffle=False),
        feature_names=list(iris.feature_names),
        class_names=list(iris.target_names),
    )
