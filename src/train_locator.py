"""Experimental fracture point localization; supervise on actual FracAtlas boxes."""
import json
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from audit_workstation import annotations, read_split
from workstation import ROOT, model_bundle, frame, locator_head, spatial_features


def extract(split, boxes):
    model,cfg,device = model_bundle()
    xs=[]; ys=[]; refs=[]; bounds=[]
    rows = read_split(split)
    for start in range(0,len(rows),16):
        images=[]
        for row in rows[start:start+16]:
            path = ROOT/row['source']
            with Image.open(path) as im:
                _,canvas,(x0,y0,x1,y1) = frame(im,cfg['input_size'])
                b = boxes[path.name] if row['label'] and im.getexif().get(274,1)==1 else []
            boxes_frame = [(x0+xa*(x1-x0), y0+ya*(y1-y0), x0+xb*(x1-x0), y0+yb*(y1-y0)) for xa,ya,xb,yb in b]
            yy,xx = np.mgrid[4:224:8,4:224:8]
            target = np.zeros((28,28),dtype=np.float32)
            for xa,ya,xb,yb in boxes_frame:
                np.maximum(target,np.exp(-.5*(((xx-(xa+xb)/2)/max((xb-xa)/3,6))**2+((yy-(ya+yb)/2)/max((yb-ya)/3,6))**2)),out=target)
            ys.append(target); refs.append(boxes_frame); bounds.append((x0,y0,x1,y1))
            images.append(TF.normalize(TF.to_tensor(canvas),cfg['mean'],cfg['std']))
        with torch.no_grad():
            xs.append(spatial_features(model,torch.stack(images).to(device)).cpu())
    return torch.cat(xs),torch.from_numpy(np.stack(ys))[:,None],refs,bounds


def peak_hits(logits, refs, bounds):
    n=hit=0; distances=[]
    for p,boxes,(x0,y0,x1,y1) in zip(logits,refs,bounds):
        if not boxes: continue
        p=F.interpolate(p[None],(224,224),mode='bilinear',align_corners=False)[0,0]
        k=int(p[y0:y1,x0:x1].argmax()); y,x=divmod(k,x1-x0); x+=x0+.5; y+=y0+.5
        hit+=any(xa<=x<=xb and ya<=y<=yb for xa,ya,xb,yb in boxes); n+=1
        distances.append(min((((x-(xa+xb)/2)/(x1-x0))**2+((y-(ya+yb)/2)/(y1-y0))**2)**.5 for xa,ya,xb,yb in boxes))
    return {'annotated_positives':n,'peak_inside_any_reference_box':hit,'median_normalized_center_distance':float(np.median(distances))}


def main():
    torch.manual_seed(31)
    boxes=annotations()
    tx,ty,_,_=extract('train',boxes)
    vx,_,vr,vb=extract('val',boxes)
    net=locator_head(tx.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=None; history=[]
    for epoch in range(10):
        net.train(); losses=[]
        for idx in torch.randperm(len(tx)).split(24):
            opt.zero_grad(); target=ty[idx]; pred=net(tx[idx]); loss=F.binary_cross_entropy_with_logits(pred,target,weight=1+18*target); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            val=peak_hits(torch.cat([net(x) for x in vx.split(24)]),vr,vb)
        key=(val['peak_inside_any_reference_box'],-val['median_normalized_center_distance'])
        if best is None or key>best:
            best=key; torch.save({'weights':net.state_dict(),'input_channels':tx.shape[1]},ROOT/'models/research_locator.pt')
        history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'validation':val}); print(history[-1],flush=True)
    net.load_state_dict(torch.load(ROOT/'models/research_locator.pt',weights_only=True)['weights']); net.eval()
    x,_,r,b=extract('test',boxes)
    with torch.no_grad():
        test=peak_hits(torch.cat([net(z) for z in x.split(24)]),r,b)
    record={'model':'Small supervised point head on frozen MobileNet feature maps','test':test,'epochs':history,'caveat':'Pointing only; no detection precision or clinical localization validation. Retrospective image-level test.'}
    (ROOT/'outputs/research_locator.json').write_text(json.dumps(record,indent=2))
    print(test)

if __name__=='__main__': main()
