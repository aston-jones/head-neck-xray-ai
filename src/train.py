import json, random, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image,ImageEnhance
from torchvision import transforms
from sklearn.metrics import roc_auc_score, f1_score
import matplotlib.pyplot as plt
from modeling import make_model
ROOT=Path(__file__).resolve().parents[1]; DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
class Images(Dataset):
 def __init__(self,split,aug=False): self.rows=json.loads((ROOT/'data/processed'/f'{split}.json').read_text()); self.aug=aug
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]; im=Image.open(ROOT/r['path']).convert('RGB')
  if self.aug:
   im=transforms.functional.affine(im,angle=random.uniform(-10,10),translate=(random.randint(-5,5),random.randint(-5,5)),scale=random.uniform(.95,1.05),shear=0)
   im=ImageEnhance.Brightness(im).enhance(random.uniform(.95,1.05)); im=ImageEnhance.Contrast(im).enhance(random.uniform(.95,1.05))
  x=transforms.ToTensor()(im); x=transforms.Normalize([.485,.456,.406],[.229,.224,.225])(x); return x,torch.tensor([r['label']],dtype=torch.float32)
def evaluate(model,loader):
 model.eval(); ys=[]; ps=[]
 with torch.no_grad():
  for x,y in loader: ps.extend(torch.sigmoid(model(x.to(DEVICE))).cpu().numpy().ravel()); ys.extend(y.numpy().ravel())
 return np.array(ys),np.array(ps)
def main():
 torch.manual_seed(31); np.random.seed(31)
 train=DataLoader(Images('train',True),batch_size=24,shuffle=True); val=DataLoader(Images('val'),batch_size=32)
 m=make_model(True).to(DEVICE); counts=[sum(r['label']==i for r in Images('train').rows) for i in (0,1)]; lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([counts[0]/counts[1]],device=DEVICE)); hist={'train_loss':[],'val_auc':[]}
 phases=[(3,True,1e-3),(7,False,1e-4)]
 best=-1; patience=0
 for phase,(epochs,freeze,lr) in enumerate(phases):
  for p in m.features.parameters(): p.requires_grad=not freeze
  opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=lr,weight_decay=1e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
  for ep in range(epochs):
   m.train(); losses=[]
   for x,y in train:
    x=x.to(DEVICE); y=y.to(DEVICE); opt.zero_grad(); loss=lossfn(m(x),y); loss.backward(); opt.step(); losses.append(loss.item())
   sched.step(); yy,pp=evaluate(m,val); auc=roc_auc_score(yy,pp) if len(np.unique(yy))>1 else 0.5; hist['train_loss'].append(float(np.mean(losses))); hist['val_auc'].append(float(auc));
   if auc>best: best=auc; patience=0; torch.save(m.state_dict(),ROOT/'models/best_model.pt')
   else: patience+=1
   print(f'phase {phase+1} epoch {ep+1}: loss={np.mean(losses):.4f} val_auc={auc:.4f}',flush=True)
   if phase==1 and patience>=3: break
 # sensitivity-prioritizing threshold: highest threshold achieving >=0.90 recall and precision >=0.45; otherwise max F1
 yy,pp=evaluate(m,val); candidates=np.linspace(.05,.95,181); valid=[]
 for t in candidates:
  pred=pp>=t; rec=((pred)&(yy==1)).sum()/max(1,(yy==1).sum()); prec=((pred)&(yy==1)).sum()/max(1,pred.sum())
  if rec>=.90 and prec>=.45: valid.append((t,rec,prec))
 threshold=max(valid)[0] if valid else max(candidates,key=lambda t:f1_score(yy,pp>=t,zero_division=0))
 cfg={'backbone':'mobilenet_v3_small','input_size':224,'mean':[.485,.456,.406],'std':[.229,.224,.225],'threshold':float(threshold)}; (ROOT/'models/config.json').write_text(json.dumps(cfg,indent=2))
 fig,ax=plt.subplots(1,2,figsize=(9,3)); ax[0].plot(hist['train_loss']);ax[0].set_title('Train BCE loss');ax[1].plot(hist['val_auc']);ax[1].set_title('Validation ROC-AUC');fig.tight_layout();fig.savefig(ROOT/'outputs/training_curves.png'); plt.close(fig)
 (ROOT/'outputs/history.json').write_text(json.dumps(hist,indent=2)); print('threshold',threshold)
if __name__=='__main__': main()
