import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import argparse

# ---- CONFIG ----
CLASS_NAMES = ['Healthy', 'Leaf_Blight', 'Leaf_Spot', 'Rust']
MODEL_PATH = 'best_model.pth'  # adjust if yours is different
IMAGE_SIZE = 224


# ---- LOAD MODEL ----
def load_model(model_path):
    model = models.mobilenet_v2(weights=None)

    # Replace classifier for your 4 classes
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))

    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    return model


# ---- IMAGE TRANSFORM ----
def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# ---- PREDICT FUNCTION ----
def predict(image_path, model):
    transform = get_transform()

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(probs, 1)

    return CLASS_NAMES[predicted_class.item()], confidence.item()


# ---- MAIN ----
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Maize Disease Prediction")
    parser.add_argument("image", type=str, help="Path to image")

    args = parser.parse_args()

    model = load_model(MODEL_PATH)
    label, confidence = predict(args.image, model)

    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%\n")