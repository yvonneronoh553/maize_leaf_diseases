import torch
from PIL import Image
import torchvision.transforms as transforms
from src.model import get_model  # reuse your model definition

# Load model once
model = get_model(num_classes=4)  # adjust if different
model.load_state_dict(torch.load("models/cnn_model.pth", map_location="cpu"))
model.eval()

classes = ["Healthy", "Leaf Blight", "Rust", "Leaf Spot"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict_image(image):
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)

    confidence, pred_class = torch.max(probs, 0)

    return classes[pred_class], confidence.item()