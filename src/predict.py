import argparse
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from model import MaterialCNN


PROJECT_DIR = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("metal", "paper", "plastic")
DEFAULT_WEIGHTS = PROJECT_DIR / "material_cnn.pt"
RESNET_WEIGHTS = PROJECT_DIR / "resnet18_finetuned_seed42.pt"
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


def load_model(weights_path):
    model = MaterialCNN()
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def resnet18_transforms():
    preset = ResNet18_Weights.IMAGENET1K_V1.transforms()
    image_transform = transforms.Compose([
        transforms.Resize(
            preset.resize_size, interpolation=preset.interpolation, antialias=preset.antialias
        ),
        transforms.CenterCrop(preset.crop_size),
        transforms.ToTensor(),
    ])
    return image_transform, transforms.Normalize(preset.mean, preset.std)


def load_resnet18(weights_path):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_image(model, image, image_transform=IMAGE_TRANSFORM):
    image_tensor = image_transform(image)
    with torch.inference_mode():
        # Add a batch dimension for one image.
        logits = model(image_tensor.unsqueeze(0))
        probabilities = logits.softmax(dim=1)[0].tolist()

    scores = dict(zip(CLASS_NAMES, probabilities))
    return max(scores, key=scores.__getitem__), scores


def main():
    parser = argparse.ArgumentParser(
        description="Classify one photo as metal, paper, or plastic."
    )
    parser.add_argument("image", type=Path, help="Path to the photo")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to the saved model weights (default: material_cnn.pt in the project root)",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    if not args.weights.is_file():
        parser.error(f"Model weights not found: {args.weights}")

    try:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
    except OSError as error:
        parser.error(f"Could not read the image: {error}")

    model = load_model(args.weights)
    prediction, scores = predict_image(model, image)
    print(f"Predicted material: {prediction}")
    print("Softmax scores:")
    for label, probability in scores.items():
        print(f"  {label}: {probability:.1%}")


if __name__ == "__main__":
    main()
