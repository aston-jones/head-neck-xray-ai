import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

def make_model(pretrained=False):
    weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model=mobilenet_v3_small(weights=weights)
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,1)
    return model
