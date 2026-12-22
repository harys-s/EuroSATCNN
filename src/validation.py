import json
from pathlib import Path

import torch
from torchvision import datasets
from torch.utils.data import DataLoader, Subset
from torch.nn.functional import normalize

from src.preprocessing import eval_transform


SPLITS_PATH = Path(__file__).resolve().parents[1] / "models" / "splits.json"


def extract_features(model, images):
    with torch.no_grad():
        features = model.features(images)
        features = features.flatten(start_dim=1)
        features = normalize(features, p=2, dim=1)

    return features


def load_reference_dataset(dataset_path):
    dataset = datasets.ImageFolder(
        dataset_path,
        transform=eval_transform
    )

    return dataset


def build_reference_features(model, dataset_path, device):
    dataset = load_reference_dataset(dataset_path)

    with open(SPLITS_PATH) as f:
        train_indices = json.load(f)["train"]

    loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=32,
        shuffle=False
    )

    feature_sums = [None] * len(dataset.classes)
    feature_counts = [0] * len(dataset.classes)

    model.eval()

    for images, labels in loader:
        images = images.to(device)
        features = extract_features(model, images)

        for feature, label in zip(features, labels):
            class_index = label.item()

            if feature_sums[class_index] is None:
                feature_sums[class_index] = feature.cpu().clone()
            else:
                feature_sums[class_index] += feature.cpu()

            feature_counts[class_index] += 1

    reference_features = []

    for total, count in zip(feature_sums, feature_counts):
        class_mean = total / count
        class_mean = normalize(class_mean, p=2, dim=0)
        reference_features.append(class_mean)

    return torch.stack(reference_features)


def check_image_similarity(model, image_tensor, reference_features, device):
    image_tensor = image_tensor.unsqueeze(0).to(device)

    features = extract_features(model, image_tensor)

    similarities = features @ reference_features.T

    best_score, best_class = torch.max(similarities, dim=1)

    return best_score.item(), best_class.item()