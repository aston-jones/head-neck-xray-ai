"""Train and serve an alternate bone classifier without replacing the baseline."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as TF
from refinement import BONE_ALT
from workstation import frame


def make_bone(pretrained=False):
    model=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc=nn.Linear(model.fc.in_features,1)
    return model


def score_features(model,x):
    x=model.maxpool(model.relu(model.bn1(model.conv1(x))))
    return model.layer4(model.layer3(model.layer2(model.layer1(x))))


@lru_cache(maxsize=1)
def load_bone():
    model=make_bone(); model.load_state_dict(torch.load(BONE_ALT,weights_only=True,map_location='cpu'))
    return model.eval()


def predict_bone(image, explain=False, model=None):
    model=load_bone() if model is None else model
    original,canvas,box=frame(image,224)
    x=TF.normalize(TF.to_tensor(canvas),(.485,.456,.406),(.229,.224,.225))[None]
    with torch.set_grad_enabled(explain):
        feat=score_features(model,x.requires_grad_(explain)); logit=model.fc(model.avgpool(feat).flatten(1))[0,0]; score=logit.sigmoid().item()
        if not explain: return score
        grad,=torch.autograd.grad(logit,feat)
        cam=(grad.mean((2,3),keepdim=True)*feat).sum(1,keepdim=True).relu()
        cam=F.interpolate(cam,canvas.size[::-1],mode='bilinear',align_corners=False)[0,0]
        l,t,r,b=box; cam=cam[t:b,l:r].detach().numpy(); peak=cam.max()
    return score,original,cam/peak if peak>0 else None


def combine(a,b,method):
    if method=='resnet18': return b
    if method=='ensemble': return .5*(a+b)
    return a


def refined_inspect(image,method):
    from workstation import inspect
    if method=='resnet18': return predict_bone(image,True)
    base,im,cam=inspect(image)
    if method=='original': return base,im,cam
    other,_,second=predict_bone(image,True)
    if second is not None: cam=second if cam is None else (cam+second)*.5
    return combine(base,other,method),im,cam
