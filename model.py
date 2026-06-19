import torch.nn as nn
from torchvision import models

def get_resnet50(num_classes):
    model=models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad=False
    model.fc=nn.Linear(model.fc.in_features,num_classes)
    for param in model.fc.parameters():
        param.requires_grad=True
    return model

def get_efficientnet(num_classes):
    model=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad=False
    model.classifier[1]=nn.Linear(model.classifier[1].in_features,num_classes)
    return model



