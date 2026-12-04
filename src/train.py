import torch
from torch import nn
from torch.utils.data import DataLoader
from pathlib import Path
from dataset import MaterialDataset
from model import MaterialCNN


if __name__ == "__main__":
    seed = 42
    torch.manual_seed(seed)
    augmentation_rng = torch.Generator().manual_seed(seed + 1)

    use_warm_augmentation = True
    augmentation_probability = 0.25

    train_loader = DataLoader(
        MaterialDataset("train"), batch_size=16, shuffle=True
    )
    val_loader = DataLoader(
        MaterialDataset("val"), batch_size=16, shuffle=False
    )

    model = MaterialCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, 4):
        model.train()
        train_loss_sum = 0.0
        train_total = 0

        for images, labels in train_loader:
            optimizer.zero_grad()

            if use_warm_augmentation:
                sample_shape = (images.size(0), 1, 1, 1)
                apply_shift = (
                    torch.rand(sample_shape, generator=augmentation_rng)
                    < augmentation_probability
                )
                strength = torch.rand(sample_shape, generator=augmentation_rng)
                strength = strength * apply_shift

                rgb_shift = images.new_tensor([0.10, 0.0, -0.15]).view(1, 3, 1, 1)
                images = (images * (1 + strength * rgb_shift)).clamp(0, 1)

            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * labels.size(0)
            train_total += labels.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        confusion = torch.zeros((3, 3), dtype=torch.int64)
        warm_confusion = torch.zeros_like(confusion)

        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(images)
                loss = loss_fn(logits, labels)
                predictions = logits.argmax(dim=1)

                scale = images.new_tensor([1.10, 1.00, 0.85]).view(1, 3, 1, 1)
                warm_images = (images * scale).clamp(0, 1)
                warm_predictions = model(warm_images).argmax(dim=1)

                for actual, original, warm in zip(
                    labels.tolist(),
                    predictions.tolist(),
                    warm_predictions.tolist(),
                ):
                    confusion[actual, original] += 1
                    warm_confusion[actual, warm] += 1

                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        print(
            f"Epoch {epoch} | "
            f"train loss {train_loss_sum / train_total:.4f} | "
            f"val loss {val_loss_sum / val_total:.4f} | "
            f"val accuracy {val_correct / val_total:.1%} "
            f"({val_correct}/{val_total})"
        )
        print("Original validation images:")
        print(confusion)
        print("Warm-shifted validation images:")
        print(warm_confusion)

    # Evaluate the final model after the epoch loop.
    test_loader = DataLoader(
        MaterialDataset("test"), batch_size=16, shuffle=False
    )
    model.eval()
    original_correct = 0
    warm_correct = 0
    test_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            original_predictions = model(images).argmax(dim=1)

            scale = images.new_tensor([1.10, 1.00, 0.85]).view(1, 3, 1, 1)
            warm_images = (images * scale).clamp(0, 1)
            warm_predictions = model(warm_images).argmax(dim=1)

            original_correct += (original_predictions == labels).sum().item()
            warm_correct += (warm_predictions == labels).sum().item()
            test_total += labels.size(0)

    print(
        f"Original test accuracy: {original_correct / test_total:.1%} "
        f"({original_correct}/{test_total})"
    )
    print(
        f"Warm-shifted test accuracy: {warm_correct / test_total:.1%} "
        f"({warm_correct}/{test_total})"
    )

project_dir = Path(__file__).resolve().parents[1]
torch.save(model.state_dict(), project_dir / "material_cnn.pt")