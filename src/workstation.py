"""Research workstation inference, spatial audit, and evidence-only reports."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF
from modeling import make_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models'
SCOPE = 'General musculoskeletal radiographs (FracAtlas: hand, leg, hip, shoulder)'
DISCLAIMER = 'Research only. This is not a diagnosis and cannot rule out injury. Use de-identified research images only.'
SUPPORTED = 'General bone X-ray (research)'


@lru_cache(maxsize=1)
def model_bundle():
    cfg = json.loads((MODEL / 'config.json').read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = make_model().to(device)
    model.load_state_dict(torch.load(MODEL / 'best_model.pt', map_location=device, weights_only=True))
    return model.eval(), cfg, device


def frame(image, size):
    original = ImageOps.exif_transpose(image).convert('RGB')
    scaled = original.copy()
    scaled.thumbnail((size, size), Image.Resampling.LANCZOS)
    x, y = (size-scaled.width)//2, (size-scaled.height)//2
    canvas = Image.new('RGB', (size, size))
    canvas.paste(scaled, (x, y))
    return original, canvas, (x, y, x+scaled.width, y+scaled.height)


def inspect(image, explain=True):
    model, cfg, device = model_bundle()
    original, canvas, box = frame(image, cfg['input_size'])
    tensor = TF.normalize(TF.to_tensor(canvas), cfg['mean'], cfg['std']).unsqueeze(0).to(device)
    with torch.set_grad_enabled(explain):
        features = model.features(tensor.requires_grad_(explain))
        logit = model.classifier(model.avgpool(features).flatten(1))[0, 0]
        score = torch.sigmoid(logit).item()
        if not explain:
            return score
        grad, = torch.autograd.grad(logit, features)
        cam = (grad.mean((2, 3), keepdim=True) * features).sum(1, keepdim=True).relu()
        cam = torch.nn.functional.interpolate(cam, canvas.size[::-1], mode='bilinear', align_corners=False)
        x, y, right, bottom = box
        cam = cam[0, 0, y:bottom, x:right].detach().cpu().numpy()
    maximum = float(cam.max())
    cam = cam / maximum if maximum > 0 else None
    return score, original, cam


def overlay(original, cam, strength=0.65):
    display = original.copy()
    display.thumbnail((1152, 1152), Image.Resampling.LANCZOS)
    if cam is None:
        return display
    image = Image.fromarray(np.uint8(cam * 255)).resize(display.size, Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255
    alpha = Image.fromarray(np.uint8(values ** 1.6 * strength * 255))
    return Image.composite(Image.new('RGB', display.size, '#ff5935'), display, alpha)


def spatial_features(model, tensor):
    for index, layer in enumerate(model.features[:9]):
        tensor = layer(tensor)
        if index == 3:
            high = tensor
    return torch.cat((high, torch.nn.functional.interpolate(tensor, size=high.shape[-2:], mode='bilinear', align_corners=False)), 1)


def locator_head(channels):
    nn = torch.nn
    return nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(), nn.Conv2d(32, 1, 1))


@lru_cache(maxsize=1)
def locator_bundle():
    model, cfg, device = model_bundle()
    state = torch.load(MODEL / 'research_locator.pt', map_location=device, weights_only=True)
    head = locator_head(state['input_channels']).to(device)
    head.load_state_dict(state['weights'])
    return model, cfg, device, head.eval()


@torch.no_grad()
def locator_point(image):
    model, cfg, device, head = locator_bundle()
    _, canvas, (x0, y0, x1, y1) = frame(image, cfg['input_size'])
    tensor = TF.normalize(TF.to_tensor(canvas), cfg['mean'], cfg['std']).unsqueeze(0).to(device)
    grid = torch.nn.functional.interpolate(head(spatial_features(model, tensor)), canvas.size[::-1], mode='bilinear', align_corners=False)[0, 0]
    y, x = divmod(int(grid[y0:y1, x0:x1].argmax()), x1-x0)
    return ((x+.5)/(x1-x0), (y+.5)/(y1-y0))


def report(score, threshold, source, cam_available=False, *, reference=None, mode=None):
    flagged = score >= threshold if score is not None else None
    if flagged is None:
        finding = 'No model output: the selected anatomy or target is outside the training scope.'
        impression = 'Not assessed.'
    else:
        finding = f'Fracture classifier score {score:.3f}; selected review threshold {threshold:.3f}. '
        finding += ('Grad-CAM shows regions influencing the fracture score; it is not a fracture box.'
                    if cam_available else 'No usable positive Grad-CAM signal was produced.')
        impression = ('Fracture signal above threshold — flagged for research review.' if flagged else
                      'Fracture signal below threshold — fracture is not ruled out.')
    return {'study_type': source, 'model_scope': SCOPE, 'model': 'MobileNetV3 Small / FracAtlas',
            'operating_point': mode, 'fracture_score': score, 'threshold': threshold,
            'review_flag': flagged, 'findings': finding, 'impression': impression,
            'reference_annotation': reference, 'disclaimer': DISCLAIMER,
            'limitations': ['Uncalibrated score, not patient probability.', 'No fracture subtype, side, displacement, or treatment inferred.',
                            'Head/neck fracture, dislocation and foreign bodies are not assessed.']}
