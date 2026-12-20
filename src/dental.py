"""Panoramic dental research detector; separate from fracture triage."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops import batched_nms
from torchvision.transforms import functional as TF
from refinement import DENTAL_POLICY, fuse_views

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'data/dental_15487430.zip'
MANIFEST = ROOT/'outputs/dental_manifest.json'
RESULT = ROOT/'outputs/dental_metrics.json'
CHECKPOINT = ROOT/'models/dental_detector.pt'
CLASSES = {0:'Dental implant',1:'Prosthetic restoration',5:'Periodontal bone loss',6:'Impacted tooth'}
SIZE = (512,256)
STRIDE = 8


def parse_boxes(text):
    for line in text.splitlines():
        if not line.strip(): continue
        try:
            k, x, y, w, h = line.split()
            k = int(k); x,y,w,h = map(float,(x,y,w,h))
            if not 0 <= k < 14 or not all(math.isfinite(v) and 0 <= v <= 1 for v in (x,y,w,h)) or not w or not h:
                raise ValueError()
        except ValueError as e:
            raise ValueError('Invalid YOLO bounding box') from e
        yield k,x,y,w,h


def parse_labels(text):
    return {box[0] for box in parse_boxes(text)}


def verify_manifest(manifest):
    keys, pixels = set(), set()
    for split in ('train','val','test'):
        if not manifest[split]: raise ValueError(f'Missing {split} images')
        for row in manifest[split]:
            if row['key'] in keys or row['pixels'] in pixels:
                raise ValueError('Duplicate image identity or pixel hash')
            keys.add(row['key']); pixels.add(row['pixels'])


def image_hash(im):
    gray = im.convert('L')
    small = np.asarray(gray.resize((17,16),Image.Resampling.LANCZOS))
    return hashlib.sha256(im.tobytes()).hexdigest(), int.from_bytes(np.packbits(small[:,1:]>small[:,:-1]).tobytes(),'big')


def preprocess(im):
    rgb = ImageOps.exif_transpose(im).convert('RGB')
    scaled = rgb.copy(); scaled.thumbnail(SIZE, Image.Resampling.LANCZOS)
    x,y=(SIZE[0]-scaled.width)//2,(SIZE[1]-scaled.height)//2
    canvas=Image.new('RGB',SIZE); canvas.paste(scaled,(x,y))
    tensor=TF.normalize(TF.to_tensor(canvas),(.485,.456,.406),(.229,.224,.225))
    return tensor,rgb,(x,y,scaled.width,scaled.height)


def encoder(pretrained):
    m=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    return nn.ModuleDict({'stem':nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool,m.layer1,m.layer2),'context':m.layer3})


def features(m,x):
    a=m['stem'](x); b=m['context'](a)
    return torch.cat((a,F.interpolate(b,a.shape[-2:],mode='bilinear',align_corners=False)),dim=1)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Conv2d(384,64,1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU())
        self.heat=nn.Conv2d(64,len(CLASSES),1)
        self.box=nn.Conv2d(64,len(CLASSES)*4,1)
        nn.init.constant_(self.heat.bias,-3.)
    def forward(self,x):
        x=self.shared(x); b,_,h,w=x.shape
        return self.heat(x),self.box(x).reshape(b,len(CLASSES),4,h,w)


def decode(heat,box,geometry, limit=60):
    heat=heat.sigmoid(); peaks=heat==F.max_pool2d(heat[None],3,1,1)[0]
    n,h,w=heat.shape; vals, ids=(heat*peaks).flatten().topk(min(limit,n*h*w))
    c, loc = ids//(h*w), ids%(h*w); yy,xx=loc//w,loc%w
    offsets=box[c,:,yy,xx]; cx=(xx+offsets[:,0].sigmoid())*STRIDE; cy=(yy+offsets[:,1].sigmoid())*STRIDE
    wh=(offsets[:,2:].clamp(-6,6).exp())*STRIDE
    x,y,iw,ih=geometry
    coords=torch.stack(((cx-wh[:,0]/2-x)/iw,(cy-wh[:,1]/2-y)/ih,(cx+wh[:,0]/2-x)/iw,(cy+wh[:,1]/2-y)/ih),dim=1).clamp(0,1)
    active=(vals>0)&(cx>=x)&(cx<x+iw)&(cy>=y)&(cy<y+ih)&(coords[:,0]<coords[:,2])&(coords[:,1]<coords[:,3])
    coords,vals,c=coords[active],vals[active],c[active]
    return [(int(c[i]),float(vals[i]),coords[i].tolist()) for i in batched_nms(coords,vals,c,.35)]


@lru_cache(maxsize=1)
def load_detector():
    state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    torch.set_num_threads(min(torch.get_num_threads(),6))
    model=encoder(False); head=Head()
    model.load_state_dict(state['encoder']); head.load_state_dict(state['head'])
    return model.eval(),head.eval(),state['thresholds']


@lru_cache(maxsize=1)
def dental_policy():
    return json.loads(DENTAL_POLICY.read_text()) if DENTAL_POLICY.exists() else None


@torch.inference_mode()
def detect(image):
    model,head,thresholds=load_detector()
    x,rgb,geometry=preprocess(image)
    heat,box=head(features(model,x[None]))
    preds=decode(heat[0],box[0],geometry)
    policy=dental_policy()
    choices=policy['choices'] if policy else [{'mode':'original','threshold':t} for t in thresholds]
    fused=[]
    if any(v['mode']=='fusion' and v['threshold'] is not None for v in choices):
        fx,_,fg=preprocess(ImageOps.mirror(rgb))
        heat,box=head(features(model,fx[None]))
        fused=fuse_views(preds,decode(heat[0],box[0],fg))
    result=[]
    for i,choice in enumerate(choices):
        threshold=choice['threshold']
        if threshold is None: continue
        for c,p,rect in fused if choice['mode']=='fusion' else preds:
            if c==i and p>=threshold:
                result.append({'finding':list(CLASSES.values())[c],'score':p,'box_xyxy_normalized':rect,'inference':choice['mode']})
    result.sort(key=lambda v:-v['score'])
    return rgb,result
