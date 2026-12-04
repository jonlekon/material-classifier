import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from dataset import MaterialDataset
from train_augmented import AUGMENTATION_PROBABILITY, BATCH_SIZE, CLASS_NAMES, macro_f1, warm_shift


PROJECT_DIR = Path(__file__).resolve().parents[1]
PATIENCE = 5


def validate(model, loader, normalize, device):
    model.eval()
    shape = (len(CLASS_NAMES), len(CLASS_NAMES))
    original_confusion = torch.zeros(shape, dtype=torch.int64)
    warm_confusion = torch.zeros_like(original_confusion)

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            original = model(normalize(images)).argmax(dim=1).tolist()
            warmed = model(normalize(warm_shift(images, strength=1.0)))
            warm = warmed.argmax(dim=1).tolist()
            for actual, original_id, warm_id in zip(labels.tolist(), original, warm):
                original_confusion[actual, original_id] += 1
                warm_confusion[actual, warm_id] += 1

    return original_confusion, warm_confusion


def train_stage(model, loaders, optimizer, normalize, device, seed, stage, epochs):
    train_loader, val_loader = loaders
    color_rng = torch.Generator().manual_seed(seed + 1)
    loss_fn = nn.CrossEntropyLoss()
    checkpoint = PROJECT_DIR / f"resnet18_{stage}_seed{seed}.pt"
    best_score = -1.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        # Keep pretrained BatchNorm running statistics fixed in both stages.
        # eval() affects layer behavior; requires_grad controls weight updates.
        model.eval()
        model.fc.train()
        loss_sum = 0.0
        total = 0

        for images, labels in train_loader:
            sample_shape = (images.size(0), 1, 1, 1)
            apply_shift = torch.rand(
                sample_shape, generator=color_rng
            ) < AUGMENTATION_PROBABILITY
            strength = torch.rand(sample_shape, generator=color_rng) * apply_shift
            images = normalize(warm_shift(images, strength).to(device))
            labels = labels.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)

        original, warm = validate(model, val_loader, normalize, device)
        original_f1 = macro_f1(original)
        warm_f1 = macro_f1(warm)
        score = (original_f1 + warm_f1) / 2
        original_accuracy = original.diag().sum().item() / original.sum().item()
        warm_accuracy = warm.diag().sum().item() / warm.sum().item()
        print(
            f"{stage} epoch {epoch} | train loss {loss_sum / total:.4f} | "
            f"original val accuracy {original_accuracy:.1%} | "
            f"warm val accuracy {warm_accuracy:.1%}"
        )
        print(
            f"Original macro-F1 {original_f1:.4f} | "
            f"warm macro-F1 {warm_f1:.4f} | mean {score:.4f}"
        )

        if score > best_score:
            torch.save(model.state_dict(), checkpoint)
            best_score = score
            best_epoch = epoch
            best_matrices = original, warm
            print(f"Saved best {stage} checkpoint at epoch {epoch}")
        elif epoch - best_epoch >= PATIENCE:
            print(f"Stopped {stage} after {PATIENCE} epochs without improvement")
            break

    print(f"Best {stage} epoch: {best_epoch} | mean validation macro-F1 {best_score:.4f}")
    print("Original validation (rows: actual, columns: predicted)")
    print(best_matrices[0])
    print("Warm-shifted validation")
    print(best_matrices[1])
    print(f"Checkpoint: {checkpoint}")
    return checkpoint, best_score


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 on TrashNet.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument(
        "--fine-tune-epochs", type=int, default=15,
        help="Number of fine-tuning epochs. Use 0 to train only the head.",
    )
    args = parser.parse_args()
    if args.head_epochs < 1 or args.fine_tune_epochs < 0:
        parser.error("--head-epochs must be positive and --fine-tune-epochs nonnegative")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Seed {args.seed} | device {device} | warm augmentation {AUGMENTATION_PROBABILITY:.0%}")

    weights = ResNet18_Weights.IMAGENET1K_V1
    preset = weights.transforms()
    image_transform = transforms.Compose([
        transforms.Resize(
            preset.resize_size, interpolation=preset.interpolation, antialias=preset.antialias
        ),
        transforms.CenterCrop(preset.crop_size),
        transforms.ToTensor(),
    ])
    # Keep tensors in [0, 1] until after applying the warm shift.
    normalize = transforms.Normalize(preset.mean, preset.std)
    train_dataset = MaterialDataset("train")
    val_dataset = MaterialDataset("val")
    train_dataset.transform = image_transform
    val_dataset.transform = image_transform
    loaders = (
        DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False),
    )

    model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.to(device)

    head_optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    head_checkpoint, head_score = train_stage(
        model, loaders, head_optimizer, normalize, device, args.seed, "head", args.head_epochs
    )
    if args.fine_tune_epochs == 0:
        return

    model.load_state_dict(torch.load(head_checkpoint, map_location=device, weights_only=True))
    model.layer4.requires_grad_(True)
    fine_optimizer = torch.optim.Adam([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ])
    fine_checkpoint, fine_score = train_stage(
        model, loaders, fine_optimizer, normalize, device,
        args.seed, "finetuned", args.fine_tune_epochs,
    )
    selected = fine_checkpoint if fine_score > head_score else head_checkpoint
    print(f"Best ResNet-18 checkpoint by mean validation macro-F1: {selected}")


if __name__ == "__main__":
    main()
