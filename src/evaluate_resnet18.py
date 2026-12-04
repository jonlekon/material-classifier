import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import MaterialDataset
from predict import CLASS_NAMES, RESNET_WEIGHTS, load_resnet18, resnet18_transforms
from train_augmented import BATCH_SIZE, macro_f1
from train_resnet18 import validate


def print_results(condition, confusion):
    total = confusion.sum().item()
    correct = confusion.diag().sum().item()
    score = macro_f1(confusion)
    print(f"{condition} test accuracy: {correct / total:.1%} ({correct}/{total})")
    print(f"{condition} test macro-F1: {score:.4f}")
    print("Confusion matrix (rows: actual, columns: predicted; metal, paper, plastic)")
    print(confusion)

    for index, material in enumerate(CLASS_NAMES):
        support = confusion[index].sum().item()
        if support:
            hits = confusion[index, index].item()
            print(f"  {material} recall: {hits / support:.1%} ({hits}/{support})")
    return score


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved ResNet-18 on the test split.")
    parser.add_argument("--weights", type=Path, default=RESNET_WEIGHTS)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Model weights not found: {args.weights}")

    raw_transform, normalize = resnet18_transforms()
    dataset = MaterialDataset("test")
    if not len(dataset):
        parser.error("No test images found in splits.csv.")
    dataset.transform = raw_transform
    test_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Checkpoint: {args.weights}")
    model = load_resnet18(args.weights)
    original, warm = validate(model, test_loader, normalize, device=torch.device("cpu"))
    original_score = print_results("Original", original)
    warm_score = print_results("Warm-shifted", warm)
    print(f"Mean test macro-F1: {(original_score + warm_score) / 2:.4f}")


if __name__ == "__main__":
    main()
