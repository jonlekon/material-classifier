import streamlit as st
from PIL import Image
from torchvision.transforms import Compose

from predict import RESNET_WEIGHTS, load_resnet18, predict_image, resnet18_transforms


@st.cache_resource
def classifier():
    return load_resnet18(RESNET_WEIGHTS), Compose(resnet18_transforms())


def main():
    st.set_page_config(page_title="Material classifier", layout="centered")
    st.title("Material classifier")
    st.write("Upload a photo of one object to classify it as metal, paper, or plastic.")

    if not RESNET_WEIGHTS.is_file():
        st.error(f"Put {RESNET_WEIGHTS.name} in the project folder to start classifying photos.")
        return

    uploaded = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        return

    try:
        with Image.open(uploaded) as source:
            image = source.convert("RGB")
    except OSError:
        st.error("Could not read that photo. Try another image.")
        return

    try:
        model, image_transform = classifier()
    except (OSError, RuntimeError):
        st.error(f"Could not load {RESNET_WEIGHTS.name}. Use the fine-tuned ResNet-18 checkpoint.")
        return

    prediction, scores = predict_image(model, image, image_transform)
    preview, result = st.columns(2)
    with preview:
        st.image(image, caption=uploaded.name, width=320)
    with result:
        st.subheader(f"Prediction: {prediction.title()}")
        for material, probability in scores.items():
            st.progress(probability, text=f"{material.title()} · {probability:.1%}")


if __name__ == "__main__":
    main()
