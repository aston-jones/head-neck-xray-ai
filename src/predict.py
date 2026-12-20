import json,argparse
from pathlib import Path
import torch,numpy as np
from PIL import Image
from evaluate import prep,cam
from train import ROOT,DEVICE
from modeling import make_model

def predict_image(path,overlay_path=None):
 cfg=json.loads((ROOT/'models/config.json').read_text()); m=make_model(False).to(DEVICE);m.load_state_dict(torch.load(ROOT/'models/best_model.pt',map_location=DEVICE,weights_only=True));m.eval(); im=Image.open(path).convert('RGB'); x=prep(im,cfg).to(DEVICE)
 with torch.no_grad(): probability=float(torch.sigmoid(m(x)).item())
 h=cam(m,x); base=im.copy();base.thumbnail((224,224)); base=Image.new('RGB',(224,224)); orig=Image.open(path).convert('RGB');orig.thumbnail((224,224));base.paste(orig,((224-orig.width)//2,(224-orig.height)//2)); import matplotlib.pyplot as plt
 overlay_path=Path(overlay_path or ROOT/'outputs/prediction_gradcam.png'); overlay_path.parent.mkdir(parents=True,exist_ok=True); fig,ax=plt.subplots(figsize=(4,4));ax.imshow(base);ax.imshow(h,cmap='jet',alpha=.4);ax.axis('off');fig.savefig(overlay_path,bbox_inches='tight',pad_inches=0);plt.close(fig)
 abnormal=probability>=cfg['threshold']; return {'verdict':'Abnormal – Flagged for Review' if abnormal else 'Normal','probability':probability,'threshold':cfg['threshold'],'triage_flag':bool(abnormal),'disclaimer':'Research prototype only; not for diagnosis or clinical decision-making.','gradcam_overlay':str(overlay_path.resolve())}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--overlay');a=p.parse_args();print(json.dumps(predict_image(a.image,a.overlay),indent=2))
