"""Compare dental view fusion to the deployed detector; select policies on validation."""
import io
import json
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from dental import ARCHIVE, CLASSES, MANIFEST, ROOT, decode, features, load_detector, preprocess
from refinement import DENTAL_POLICY, fuse_views
from train_dental import curve, encode_targets


@torch.inference_mode()
def score_split(z, rows, model, head):
    original=[]; fused=[]; actual=[]
    for start in range(0,len(rows),8):
        images=[]; geometry=[]
        for row in rows[start:start+8]:
            with Image.open(io.BytesIO(z.read(row['image']))) as im:
                x,rgb,g=preprocess(im)
            fx,_,fg=preprocess(ImageOps.mirror(rgb))
            images.extend((x,fx)); geometry.extend((g,fg))
            _,_,labels=encode_targets(row['boxes'],g); actual.append(labels)
        heat,box=head(features(model,torch.stack(images)))
        decisions=[decode(a,b,g) for a,b,g in zip(heat,box,geometry)]
        original.extend(decisions[::2]); fused.extend(fuse_views(a,b) for a,b in zip(decisions[::2],decisions[1::2]))
    return {'original':original,'fusion':fused},actual


def summarize(c,threshold):
    scores,p,r,ap,n=c
    idx=np.flatnonzero(scores>=threshold) if threshold is not None else []
    pp,rr=(float(p[idx[-1]]),float(r[idx[-1]])) if len(idx) else (0.,0.)
    return {'box_ap50':ap,'instances':n,'threshold':threshold,'precision':pp if threshold is not None else None,
            'recall':rr if threshold is not None else None,'f1':(2*pp*rr/(pp+rr) if pp+rr else 0.) if threshold is not None else None}


def qualified(c):
    scores,p,r,ap,n=c
    if not len(scores) or n<15 or ap<.20: return None
    ends=np.r_[scores[1:]!=scores[:-1],True]
    good=np.flatnonzero(ends & (p>=.50) & (r>=.20))
    if not len(good): return None
    k=max(good,key=lambda i:(2*p[i]*r[i]/(p[i]+r[i]),scores[i])); return float(scores[k])


def main():
    rows=json.loads(MANIFEST.read_text())['splits']; model,head,old=load_detector(); torch.set_num_threads(6)
    with ZipFile(ARCHIVE) as z:
        v,y=score_split(z,rows['val'],model,head)
        choices=[]; val_report={}
        for i,name in enumerate(CLASSES.values()):
            c0=curve(v['original'],y,i); c1=curve(v['fusion'],y,i)
            baseline=summarize(c0,old[i]); candidates=[]
            for mode,c in [('original',c0),('fusion',c1)]:
                t=qualified(c)
                if t is not None:
                    metrics=summarize(c,t)
                    if (metrics['f1'] >= (baseline['f1'] or 0)+.01 and
                        (mode=='original' or metrics['box_ap50']>=baseline['box_ap50']+.01)):
                        candidates.append((metrics['f1'],metrics['box_ap50'],mode,t))
            _,_,mode,t=max(candidates,default=(0,0,'original',old[i])); choices.append({'mode':mode,'threshold':t})
            val_report[name]={'baseline':baseline,'fusion':summarize(c1,qualified(c1)),'selected':summarize(c1 if mode=='fusion' else c0,t)}
        print('LOCKED',choices,flush=True)
        v,y=score_split(z,rows['test'],model,head)
    test={}
    for i,name in enumerate(CLASSES.values()):
        policy=choices[i]
        test[name]={'baseline':summarize(curve(v['original'],y,i),old[i]),'selected':summarize(curve(v[policy['mode']],y,i),policy['threshold'])}
    output={'choices':choices,'validation':val_report,'test':test,'test_images':len(y),
            'note':'Chosen only on validation. Reused published internal test split; not independent external validation.'}
    DENTAL_POLICY.write_text(json.dumps(output,indent=2)); print(json.dumps(output,indent=2))

if __name__=='__main__': main()
