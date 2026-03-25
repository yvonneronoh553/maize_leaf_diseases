import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes):

    model = models.mobilenet_v2(pretrained=True)

    # Freeze feature extractor
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)

    return model