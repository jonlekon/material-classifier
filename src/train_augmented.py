import argparse
from math import sqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader
from torchvision.transforms.functional import (
    adjust_brightness,
    adjust_contrast,
    adjust_saturation,
)
from torchvision.utils import save_image

from dataset import MaterialDataset
from model import MaterialCNN


CLASS_NAMES = ("metal", "paper", "plastic")
BATCH_SIZE = 16
AUGMENTATION_PROBABILITY = 0.25
MAX_EPOCHS = 20
PATIENCE = 5


def random_crops(images, generator, crop_area):
    """Keep a random fraction of each image's area and resize the crop."""
    height, width = images.shape[-2:]
    min_area, max_area = crop_area
    crops = []

    for image in images:
        fraction = torch.rand((), generator=generator).item()
        area_fraction = min_area + (max_area - min_area) * fraction
        side_fraction = sqrt(area_fraction)
        crop_height = min(height, max(1, round(height * side_fraction)))
        crop_width = min(width, max(1, round(width * side_fraction)))
        top = torch.randint(height - crop_height + 1, (), generator=generator).item()
        left = torch.randint(width - crop_width + 1, (), generator=generator).item()
        crop = image[:, top:top + crop_height, left:left + crop_width]
        resized = interpolate(
            crop.unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        crops.append(resized.squeeze(0))

    return torch.stack(crops)


def warm_shift(images, strength):
    rgb_shift = images.new_tensor([0.10, 0.0, -0.15]).view(1, 3, 1, 1)
    return (images * (1 + strength * rgb_shift)).clamp(0, 1)


def color_jitter(images, generator):
    """Apply mild brightness, contrast, and saturation changes to selected images."""
    apply_jitter = torch.rand(len(images), generator=generator) < AUGMENTATION_PROBABILITY
    jittered = images.clone()
    for index in apply_jitter.nonzero(as_tuple=True)[0].tolist():
        brightness, contrast, saturation = (
            0.9 + 0.2 * torch.rand(3, generator=generator)
        ).tolist()
        image = adjust_brightness(images[index], brightness)
        image = adjust_contrast(image, contrast)
        jittered[index] = adjust_saturation(image, saturation)
    return jittered


def preview_crops(dataset, generator, crop_area):
    indices = torch.randperm(len(dataset), generator=generator)[:8].tolist()
    samples = [dataset[index] for index in indices]
    images = torch.stack([image for image, _ in samples])
    crops = random_crops(images, generator, crop_area)
    pairs = torch.stack((images, crops), dim=1).flatten(0, 1)
    destination = Path(__file__).resolve().parents[1] / "crop_preview.png"
    save_image(pairs, destination, nrow=2)
    print(f"Saved {destination}")
    print("Originals on the left, crops on the right.")
    print("Classes from top to bottom:", ", ".join(CLASS_NAMES[label] for _, label in samples))


def evaluate(model, loader, loss_fn):
    model.eval()
    loss_sum = 0.0
    confusion = torch.zeros((3, 3), dtype=torch.int64)
    warm_confusion = torch.zeros_like(confusion)

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            warm_predictions = model(warm_shift(images, strength=1.0)).argmax(dim=1)

            for actual, original, warm in zip(
                labels.tolist(), predictions.tolist(), warm_predictions.tolist()
            ):
                confusion[actual, original] += 1
                warm_confusion[actual, warm] += 1

    return loss_sum / len(loader.dataset), confusion, warm_confusion


def macro_f1(confusion):
    correct = confusion.diag()
    actual_and_predicted = confusion.sum(dim=1) + confusion.sum(dim=0)
    class_f1 = 2 * correct / actual_and_predicted.clamp_min(1)
    return class_f1.mean().item()


def original_accuracy(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Compare image augmentation on TrashNet.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Train for up to 20 epochs and save the best validation checkpoint.",
    )
    parser.add_argument(
        "--crop-area",
        nargs=2,
        type=float,
        default=(0.50, 0.75),
        metavar=("MIN", "MAX"),
        help="Range of image area to keep, as fractions (default: 0.50 0.75).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview-crops", action="store_true", help="Save a crop preview and exit.")
    mode.add_argument("--no-crops", action="store_true", help="Run the reference without crops.")
    mode.add_argument(
        "--color-jitter",
        action="store_true",
        help="Use brightness, contrast, and saturation jitter without crops.",
    )
    args = parser.parse_args()
    min_area, max_area = args.crop_area
    if not 0 < min_area <= max_area <= 1:
        parser.error("--crop-area must satisfy 0 < MIN <= MAX <= 1")

    torch.manual_seed(args.seed)
    color_rng = torch.Generator().manual_seed(args.seed + 1)
    crop_rng = torch.Generator().manual_seed(args.seed + 2)

    train_dataset = MaterialDataset("train")
    if args.preview_crops:
        preview_crops(train_dataset, crop_rng, args.crop_area)
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(
        MaterialDataset("val"), batch_size=BATCH_SIZE, shuffle=False
    )
    if args.early_stop:
        # This extra pass has its own RNG, so it cannot change the training shuffle.
        train_eval_rng = torch.Generator().manual_seed(args.seed + 3)
        train_eval_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=False, generator=train_eval_rng
        )
        checkpoint = (
            Path(__file__).resolve().parents[1] / f"material_cnn_best_seed{args.seed}.pt"
        )
        best_score = -1.0
        best_epoch = 0

    model = MaterialCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    use_crops = not (args.no_crops or args.color_jitter)
    crop_setting = f"on ({min_area:.0%}–{max_area:.0%} area kept)" if use_crops else "off"
    color_setting = "color jitter" if args.color_jitter else "warm augmentation"
    print(f"Seed {args.seed} | crops {crop_setting} | {color_setting} {AUGMENTATION_PROBABILITY:.0%}")

    num_epochs = MAX_EPOCHS if args.early_stop else 3
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss_sum = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad()
            if use_crops:
                images = random_crops(images, crop_rng, args.crop_area)

            if args.color_jitter:
                images = color_jitter(images, color_rng)
            else:
                sample_shape = (images.size(0), 1, 1, 1)
                apply_shift = (
                    torch.rand(sample_shape, generator=color_rng) < AUGMENTATION_PROBABILITY
                )
                strength = torch.rand(sample_shape, generator=color_rng) * apply_shift
                images = warm_shift(images, strength)

            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)

        val_loss, confusion, warm_confusion = evaluate(model, val_loader, loss_fn)
        val_total = confusion.sum().item()
        original_val_accuracy = confusion.diag().sum().item() / val_total
        warm_accuracy = warm_confusion.diag().sum().item() / val_total
        train_loss = train_loss_sum / len(train_dataset)

        print(
            f"Epoch {epoch} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"original val accuracy {original_val_accuracy:.1%} | "
            f"warm val accuracy {warm_accuracy:.1%}"
        )
        print("Original validation (rows: actual, columns: predicted)")
        print(confusion)
        print("Warm-shifted validation")
        print(warm_confusion)

        if args.early_stop:
            train_accuracy = original_accuracy(model, train_eval_loader)
            original_f1 = macro_f1(confusion)
            warm_f1 = macro_f1(warm_confusion)
            selection_score = (original_f1 + warm_f1) / 2
            print(
                f"Original train accuracy {train_accuracy:.1%} | "
                f"original val macro-F1 {original_f1:.4f} | "
                f"warm val macro-F1 {warm_f1:.4f} | mean {selection_score:.4f}"
            )

            if selection_score > best_score:
                torch.save(model.state_dict(), checkpoint)
                best_score = selection_score
                best_epoch = epoch
                print(f"Saved best checkpoint at epoch {epoch}")
            elif epoch - best_epoch >= PATIENCE:
                print(f"Early stopping at epoch {epoch}: no improvement for {PATIENCE} epochs")
                break

    if args.early_stop:
        print(f"Best epoch {best_epoch} | mean validation macro-F1 {best_score:.4f}")
        print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
