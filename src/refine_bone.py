"""Train bone ResNet18, compare to the original, lock selection on validation."""
import json
import random

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision import transforms as T
from audit_workstation import ROOT, read_split, stats
from bone_alt import make_bone, predict_bone
from refinement import BONE_ALT,BONE_POLICY,bone_thresholds
from workstation import inspect

NORM=T.Normalize((.485,.456,.406),(.229,.224,.225))
AUG=T.Compose([T.RandomAffine(8,translate=(.025,.025),scale=(.95,1.05),interpolation=T.InterpolationMode.BILINEAR),T.ColorJitter(brightness=.08,contrast=.10)])


class Dataset(torch.utils.data.Dataset):
    def __init__(self,split):
        self.rows=read_split(split); self.augment=split=='train'
        self.images=[]
        for r in self.rows:
            with Image.open(ROOT/r['path']) as im: self.images.append(im.convert('RGB'))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        image=self.images[i]; image=AUG(image) if self.augment else image
        return NORM(T.functional.to_tensor(image)),float(self.rows[i]['label'])


@torch.inference_mode()
def batch_score(model,loader):
    model.eval()
    return np.asarray([p for x,_ in loader for p in model(x).sigmoid().flatten().tolist()])


def score_models(rows,model):
    labels=[]; base=[]; alt=[]
    for r in rows:
        with Image.open(ROOT/r['path']) as im:
            base.append(inspect(im,False)); alt.append(predict_bone(im,model=model)); labels.append(r['label'])
    base,alt=np.array(base),np.array(alt)
    return np.array(labels),{'original':base,'resnet18':alt,'ensemble':.5*(base+alt)}


def performance(y,p,thresholds):
    return {'roc_auc':float(roc_auc_score(y,p)),'operating_points':{name:stats(y,p,t) for name,t in thresholds.items()}}


def main():
    torch.manual_seed(57); np.random.seed(57); random.seed(57); torch.set_num_threads(6); torch.set_num_interop_threads(1)
    train=torch.utils.data.DataLoader(Dataset('train'),batch_size=24,shuffle=True)
    val=torch.utils.data.DataLoader(Dataset('val'),batch_size=32)
    vy=np.array([r['label'] for r in val.dataset.rows]); model=make_bone(True)
    ratio=sum(r['label']==0 for r in train.dataset.rows)/sum(r['label']==1 for r in train.dataset.rows)
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio])); best=-1; history=[]
    for phase,(n,lr) in enumerate(((2,.002),(7,.00035))):
        for name,p in model.named_parameters(): p.requires_grad_(name.startswith('fc') or (phase==1 and name.startswith('layer4')))
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0008)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n)
        for _ in range(n):
            model.eval()
            if phase: model.layer4.train()
            running=[]
            for x,y in train:
                opt.zero_grad(); loss=lossfn(model(x).flatten(),y.float()); loss.backward(); opt.step(); running.append(loss.item())
            scheduler.step(); auc=float(roc_auc_score(vy,batch_score(model,val)))
            if auc>best:
                best=auc; selected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            history.append({'epoch':len(history)+1,'phase':phase+1,'loss':float(np.mean(running)),'val_auc':auc}); print(history[-1],flush=True)
    model.load_state_dict(selected); model.eval()
    previous=json.loads((ROOT/'outputs/workstation_audit.json').read_text())['validation']; old={n:v['threshold'] for n,v in previous.items()}
    y,variants=score_models(read_split('val'),model)
    incumbent=performance(y,variants['original'],old)
    thresholds={name:bone_thresholds(y,p) for name,p in variants.items()}
    measured={name:performance(y,p,thresholds[name]) for name,p in variants.items()}
    eligible=[name for name in ('resnet18','ensemble') if measured[name]['roc_auc']>=incumbent['roc_auc']+.008 and
             measured[name]['operating_points']['Balanced review']['balanced_accuracy']>=incumbent['operating_points']['Balanced review']['balanced_accuracy']-.02]
    method=max(eligible,key=lambda n:measured[n]['roc_auc']) if eligible else 'original'
    actual_thresholds=thresholds[method] if eligible else old
    print('LOCKED',method,actual_thresholds,flush=True)
    test,probs=score_models(read_split('test'),model)
    output={'method':method,'thresholds':actual_thresholds,'validation':{'baseline':incumbent,'candidates':measured},
            'test':{'baseline':performance(test,probs['original'],old),'selected':performance(test,probs[method],actual_thresholds)},
            'test_images':len(test),'training':history,'note':'Selection and thresholds use validation only. Test split was used in earlier releases; not an external validation cohort.'}
    torch.save(selected,BONE_ALT); BONE_POLICY.write_text(json.dumps(output,indent=2)); print(json.dumps(output,indent=2))

if __name__=='__main__': main()
