



#load the saved CNN, apply image preprocessing, and make predictions on new images

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import MaterialCNN


PROJECT_DIR = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("metal", "paper", "plastic")


def main():
    parser = argparse.ArgumentParser(
        description="Classify one photo as metal, paper, or plastic."
    )
    parser.add_argument("image", type=Path, help="Path to the photo")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_DIR / "material_cnn.pt",
        help="Path to the saved model weights (default: material_cnn.pt in the project root)",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    if not args.weights.is_file():
        parser.error(f"Model weights not found: {args.weights}")

    image_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    try:
        with Image.open(args.image) as source:
            image_tensor = image_transform(source.convert("RGB"))
    except OSError as error:
        parser.error(f"Could not read the image: {error}")

    model = MaterialCNN()
    state_dict = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.inference_mode():
        # A single [3, 128, 128] image becomes a batch of size 1.
        logits = model(image_tensor.unsqueeze(0))
        probabilities = logits.softmax(dim=1)[0].tolist()

    predicted_index = max(range(len(CLASS_NAMES)), key=probabilities.__getitem__)
    print(f"Predicted material: {CLASS_NAMES[predicted_index]}")
    print("Softmax scores:")
    for label, probability in zip(CLASS_NAMES, probabilities):
        print(f"  {label}: {probability:.1%}")


if __name__ == "__main__":
    main()