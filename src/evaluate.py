import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve,roc_auc_score,average_precision_score,precision_score,recall_score,f1_score
from modeling import make_model
from train import ROOT,DEVICE

def prep(im,cfg):
 im=im.convert('RGB'); im.thumbnail((224,224),Image.Resampling.LANCZOS); c=Image.new('RGB',(224,224)); c.paste(im,((224-im.width)//2,(224-im.height)//2)); x=transforms.ToTensor()(c); return transforms.Normalize(cfg['mean'],cfg['std'])(x).unsqueeze(0)
def cam(model,x):
 feature=[]; grad=[]; layer=model.features[-1]
 def fh(_,__,out): feature.append(out)
 def bh(_,gin,gout): grad.append(gout[0])
 a=layer.register_forward_hook(fh); b=layer.register_full_backward_hook(bh); model.zero_grad(); logit=model(x); logit[0,0].backward(); f=feature[0][0]; g=grad[0][0]; w=g.mean((1,2)); h=torch.relu((w[:,None,None]*f).sum(0)); h=h/(h.max()+1e-8); h=torch.nn.functional.interpolate(h[None,None],(224,224),mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy(); a.remove();b.remove(); return h

def main():
 cfg=json.loads((ROOT/'models/config.json').read_text()); model=make_model(False).to(DEVICE); model.load_state_dict(torch.load(ROOT/'models/best_model.pt',map_location=DEVICE,weights_only=True)); model.eval(); rows=json.loads((ROOT/'data/processed/test.json').read_text()); ys=[];ps=[]; samples=[]
 for r in rows:
  im=Image.open(ROOT/r['path']).convert('RGB'); x=prep(im,cfg).to(DEVICE)
  with torch.no_grad(): p=torch.sigmoid(model(x)).item()
  ys.append(r['label']);ps.append(p);samples.append((im,x,p,r))
 y=np.array(ys); p=np.array(ps); t=cfg['threshold']; pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); metrics={'sensitivity':float(recall_score(y,pred,zero_division=0)),'specificity':float(tn/max(1,tn+fp)),'precision':float(precision_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'roc_auc':float(roc_auc_score(y,p)),'pr_auc':float(average_precision_score(y,p)),'threshold':t,'test_count':len(y),'confusion_matrix':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}}
 (ROOT/'outputs/metrics.json').write_text(json.dumps(metrics,indent=2));
 fig,ax=plt.subplots(); ax.imshow([[tn,fp],[fn,tp]],cmap='Blues');ax.set_xticks([0,1],['Normal','Abnormal']);ax.set_yticks([0,1],['Normal','Abnormal']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');
 for i,v in enumerate([[tn,fp],[fn,tp]]):
  for j,z in enumerate(v): ax.text(j,i,str(z),ha='center',va='center')
 fig.tight_layout();fig.savefig(ROOT/'outputs/confusion_matrix.png');plt.close(fig)
 fpr,tar,_=roc_curve(y,p); pr,re,_=precision_recall_curve(y,p); fig,ax=plt.subplots(1,2);ax[0].plot(fpr,tar,label=f'AUC {metrics["roc_auc"]:.3f}');ax[0].plot([0,1],[0,1],'--');ax[0].set_title('ROC');ax[1].plot(re,pr,label=f'AP {metrics["pr_auc"]:.3f}');ax[1].set_title('Precision–Recall');fig.tight_layout();fig.savefig(ROOT/'outputs/roc_pr_curves.png');plt.close(fig)
 pred_bool=pred; correct=[i for i in range(len(y)) if pred_bool[i]==y[i]]; wrong=[i for i in range(len(y)) if pred_bool[i]!=y[i]]; ids=(correct[:4]+wrong[:4])[:8]
 if len(ids)<4: ids=list(range(min(4,len(y))))
 fig,axs=plt.subplots(len(ids),2,figsize=(7,3*len(ids))); axs=np.array(axs).reshape(-1,2)
 for ax,i in zip(axs,ids):
  im,x,prob,r=samples[i]; h=cam(model,x); ax[0].imshow(im,cmap='gray');ax[0].set_title(f"true={y[i]} pred={int(prob>=t)} p={prob:.2f}"); ax[1].imshow(im,cmap='gray');ax[1].imshow(h,cmap='jet',alpha=.4);ax[1].set_title('Grad-CAM')
 for a in axs.flat:a.axis('off')
 fig.tight_layout();fig.savefig(ROOT/'outputs/gradcam_gallery.png');plt.close(fig); print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
