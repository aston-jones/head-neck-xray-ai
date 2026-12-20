"""Prepare the public Zenodo cohort and train/evaluate a small two-head detector."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import random
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from dental import (ARCHIVE,CHECKPOINT,CLASSES,MANIFEST,RESULT,ROOT,SIZE,STRIDE,Head,
                    decode,encoder,features,image_hash,parse_boxes,preprocess,verify_manifest)

SOURCE='https://doi.org/10.5281/zenodo.15487430'
SEED=34
IDS=list(CLASSES)


def names(z):
    paths=[PurePosixPath(n.replace('\\','/')) for n in z.namelist() if not n.endswith('/') and not n.startswith('__MACOSX/')]
    labels=defaultdict(list)
    for p in paths:
        if p.suffix.lower()=='.txt': labels[p.stem.casefold()].append(p)
    for p in paths:
        if p.suffix.lower() not in {'.jpg','.jpeg','.png'} or p.stem.casefold() not in labels: continue
        matches=[q for q in labels[p.stem.casefold()] if 'labels' in [x.lower() for x in q.parts]] or labels[p.stem.casefold()]
        if len(matches)>1:
            rank=lambda q: len(set(q.parts[:-1]) & set(p.parts[:-1]))
            matches=sorted(matches,key=rank,reverse=True)
            if rank(matches[0])==rank(matches[1]): raise ValueError(f'Ambiguous annotation pairing: {p}')
        yield p.as_posix(),matches[0].as_posix()


def source_split(path):
    terms=set(PurePosixPath(path).parts[:-1]); terms={t.lower() for t in terms}
    if terms & {'test','testing','external','external_validation','external_test','test_external','test_ext','ext-validation','test_alte_cabinete'}: return 'test'
    if terms & {'val','validation','valid'}: return 'val'
    if terms & {'train','training'}: return 'train'
    return None


def allocate(rows,cap):
    by={s:[r for r in rows if source_split(r['image'])==s] for s in ('train','val','test')}
    known=sum(map(len,by.values()))
    if known==len(rows) and by['train'] and by['test']:
        random.Random(SEED).shuffle(by['train']); random.Random(SEED+1).shuffle(by['test'])
        if not by['val']:
            n=round(.15*len(by['train'])); by['val']=by['train'][:n]; by['train']=by['train'][n:]
        budgets={'val':min(len(by['val']),150),'test':min(len(by['test']),280)}
        budgets['train']=min(len(by['train']),cap-sum(budgets.values()))
        return {s:by[s][:budgets[s]] for s in by},'Publisher test folder kept separate; validation uses publisher folder if present.'
    if known and (by['test'] or by['val']) and known!=len(rows):
        raise ValueError('Incomplete source split mapping; inspect archive folders before assigning splits.')
    rows=rows.copy(); random.Random(SEED).shuffle(rows); rows=rows[:cap]
    a=round(len(rows)*.70); b=round(len(rows)*.85)
    return {'train':rows[:a],'val':rows[a:b],'test':rows[b:]}, 'Deterministic image-level holdout after exact and near-duplicate filtering; no patient IDs used.'


def prepare(z,cap=1000):
    pairs=list(names(z)); print('Archive labeled images:',len(pairs),'path buckets:',Counter(str(PurePosixPath(p).parent) for p,_ in pairs),flush=True)
    if len(pairs)<400: raise ValueError('Archive has fewer than 400 paired radiographs')
    # Preserve held-out data preferentially if duplicates are in official folders.
    pairs.sort(key=lambda p:({'test':0,'val':1}.get(source_split(p[0]),2),p[0]))
    rows=[]; known_ids=set(); known_pixels=set(); hashes=[]; excluded=Counter()
    for path,label in pairs:
        # The external folder supplies a second, inconsistent label legend.
        # Keep it out of published results until the publisher confirms mapping.
        if path.startswith('test_alte_cabinete/'):
            excluded['external_label_legend_ambiguous']+=1; continue
        try:
            target=list(parse_boxes(z.read(label).decode('utf-8-sig')))
        except ValueError:
            excluded['malformed_annotations']+=1; continue
        try:
            with Image.open(io.BytesIO(z.read(path))) as im:
                if im.getexif().get(274,1)!=1: excluded['nonstandard_orientation']+=1; continue
                rgb=ImageOps.exif_transpose(im).convert('RGB'); pixels,dhash=image_hash(rgb)
        except (OSError,ValueError): excluded['decode_failed']+=1; continue
        key=PurePosixPath(path).stem.casefold()
        if key in known_ids or pixels in known_pixels or any((dhash^h).bit_count()<=7 for h in hashes):
            excluded['duplicate_or_near_duplicate']+=1; continue
        known_ids.add(key); known_pixels.add(pixels); hashes.append(dhash)
        rows.append({'key':key,'image':path,'pixels':pixels,'dhash':f'{dhash:064x}',
                     'boxes':[[IDS.index(k),x,y,w,h] for k,x,y,w,h in target if k in IDS]})
    manifest,rule=allocate(rows,cap); verify_manifest(manifest)
    summary={s:{'images':len(v),'positive_images':{name:sum(any(box[0]==i for box in r['boxes']) for r in v) for i,name in enumerate(CLASSES.values())}} for s,v in manifest.items()}
    print('SPLITS:',summary, 'EXCLUDED:',dict(excluded),flush=True)
    MANIFEST.write_text(json.dumps({'source':SOURCE,'rule':rule,'excluded':dict(excluded),'summary':summary,'splits':manifest},indent=2))
    return manifest


def encode_targets(boxes,g):
    w,h=SIZE[0]//STRIDE,SIZE[1]//STRIDE
    heat=np.zeros((len(IDS),h,w),dtype=np.float32); reg=np.zeros((len(IDS),4,h,w),dtype=np.float32)
    xx,yy=np.meshgrid(np.arange(w),np.arange(h)); valid=[]
    left,top,iw,ih=g
    for c,x,y,bw,bh in boxes:
        gx=(x*iw+left)/STRIDE; gy=(y*ih+top)/STRIDE
        i=max(0,min(w-1,int(gx))); j=max(0,min(h-1,int(gy)))
        ww,hh=bw*iw/STRIDE,bh*ih/STRIDE
        radius_x=max(.65,min(4,ww*.23)); radius_y=max(.65,min(4,hh*.23))
        np.maximum(heat[c],np.exp(-.5*((xx-i)/radius_x)**2-.5*((yy-j)/radius_y)**2),out=heat[c])
        reg[c,:,j,i]=[min(.999,max(.001,gx-i)),min(.999,max(.001,gy-j)),np.log(ww),np.log(hh)]
        valid.append((c,[max(0,x-bw/2),max(0,y-bh/2),min(1,x+bw/2),min(1,y+bh/2)]))
    return heat,reg,valid


def extract(z,rows,m):
    cache=[]; geometries=[]; targets=[]; regs=[]; truth=[]
    for start in range(0,len(rows),12):
        tensors=[]
        for row in rows[start:start+12]:
            with Image.open(io.BytesIO(z.read(row['image']))) as im: x,_,g=preprocess(im)
            tensors.append(x); geometries.append(g)
            y,reg,actual=encode_targets(row['boxes'],g); targets.append(y); regs.append(reg); truth.append(actual)
        with torch.inference_mode():
            cache.append(features(m,torch.stack(tensors)).half().clone())
    return torch.cat(cache),torch.from_numpy(np.stack(targets)),torch.from_numpy(np.stack(regs)),truth,geometries


def loss_fn(logits,offsets,heat,reg):
    p=logits.sigmoid(); pos=heat==1; denom=pos.sum().clamp_min(1)
    a=-(F.logsigmoid(logits)*(1-p).square()*pos + F.logsigmoid(-logits)*p.square()*(1-heat).pow(4)*(~pos)).sum()/denom
    estimate=torch.cat((offsets[:,:,:2].sigmoid(),offsets[:,:,2:]),2).permute(0,1,3,4,2)
    actual=reg.permute(0,1,3,4,2)
    b=F.smooth_l1_loss(estimate[pos],actual[pos],reduction='sum')/denom
    return a + .8*b


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:(x[2]-x[0])*(x[3]-x[1])
    return inter/max(1e-10,area(a)+area(b)-inter)


def curve(pred,truth,c):
    reference=[[box for cls,box in scan if cls==c] for scan in truth]; positives=sum(map(len,reference))
    hits=set(); scores=[]; yes=[]
    for p,i,rect in sorted(((p,i,rect) for i,scan in enumerate(pred) for cls,p,rect in scan if cls==c),key=lambda t:-t[0]):
        candidates=[(iou(rect,box),j) for j,box in enumerate(reference[i]) if (i,j) not in hits]
        best=max(candidates,default=(0,None)); good=best[0]>=.5
        if good: hits.add((i,best[1]))
        yes.append(good); scores.append(p)
    tp=np.cumsum(yes,dtype=int); n=np.arange(1,len(yes)+1); precision=tp/n; recall=tp/max(1,positives)
    ap=float(np.sum((recall-np.r_[0.,recall[:-1]])*np.maximum.accumulate(precision[::-1])[::-1])) if len(n) else 0.
    return np.asarray(scores),precision,recall,ap,positives


@torch.no_grad()
def predict_cached(model,bundle):
    x,_,_,_,gg=bundle; out=[]; model.eval()
    for start in range(0,len(x),16):
        heat,box=model(x[start:start+16].float())
        out.extend(decode(a,b,g) for a,b,g in zip(heat,box,gg[start:start+16]))
    return out


def training(z,manifest,epochs):
    torch.manual_seed(SEED); torch.set_num_threads(min(8,torch.get_num_threads())); torch.set_num_interop_threads(1)
    m=encoder(True).eval(); net=Head(); opt=torch.optim.AdamW(net.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00025)
    train=extract(z,manifest['train'],m); print('Cached training features',train[0].shape,flush=True)
    val=extract(z,manifest['val'],m); best=-1.; histories=[]
    for ep in range(epochs):
        net.train(); losses=[]
        for idx in torch.randperm(len(train[0])).split(16):
            x,y,reg=train[0][idx].float(),train[1][idx],train[2][idx]; opt.zero_grad()
            heat,offsets=net(x); loss=loss_fn(heat,offsets,y,reg); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        sched.step(); predictions=predict_cached(net,val); curves=[curve(predictions,val[3],i) for i in range(len(IDS))]; mean=float(np.mean([r[3] for r in curves])); row={'epoch':ep+1,'loss':float(np.mean(losses)),'validation_mAP50':mean}; print(row,flush=True); histories.append(row)
        if mean>best:
            best=mean; best_curves=curves; best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    # Require class-specific signal and measured precision/recall on validation.
    thresholds=[]
    for scores,p,r,ap,n in best_curves:
        ends=np.r_[scores[1:]!=scores[:-1],True] if len(scores) else np.zeros(0,dtype=bool)
        ids=np.flatnonzero(ends & (p>=.50) & (r>=.20)) if n>=15 and ap>=.20 else []
        ix=max(ids,key=lambda i:(2*p[i]*r[i]/(p[i]+r[i]),scores[i])) if len(ids) else None
        thresholds.append(float(scores[ix]) if ix is not None else None)
    net.load_state_dict(best_state); del train,val
    test=extract(z,manifest['test'],m); pred=predict_cached(net,test); metrics={}
    for i,name in enumerate(CLASSES.values()):
        scores,p,r,ap,n=curve(pred,test[3],i); eligible=np.flatnonzero(scores>=thresholds[i]) if thresholds[i] is not None else []
        ix=eligible[-1] if len(eligible) else None
        actuals=[any(c==i for c,_ in t) for t in test[3]]; max_scores=[max((p for c,p,_ in t if c==i),default=0.) for t in pred]
        metrics[name]={'test_localization_AP50':ap,'test_annotated_instances':n,'test_image_average_precision':float(average_precision_score(actuals,max_scores)) if any(actuals) else None,'threshold':thresholds[i],
                       'test_localization_precision':float(p[ix]) if ix is not None else (0. if thresholds[i] is not None else None),
                       'test_localization_recall':float(r[ix]) if ix is not None else (0. if thresholds[i] is not None else None)}
    torch.save({'encoder':m.state_dict(),'head':best_state,'thresholds':thresholds},CHECKPOINT)
    sample_dir=ROOT/'data/dental_examples'; sample_dir.mkdir(exist_ok=True)
    examples=[]
    for i,name in enumerate(CLASSES.values()):
        if thresholds[i] is None: continue
        for index,row in enumerate(manifest['test']):
            if any(c==i and p>=thresholds[i] and any(cc==i and iou(rect,bb)>=.5 for cc,bb in test[3][index]) for c,p,rect in pred[index]):
                file=sample_dir/(f'dental_{i}.jpg'); file.write_bytes(z.read(row['image'])); examples.append({'finding':name,'path':file.relative_to(ROOT).as_posix(),'selection':'Illustrative matching test example, not a random sample'}); break
    artifact={'classes':metrics,'training':histories,'best_validation_mAP50':best,'test_images':len(test[3]),'source':SOURCE,'examples':examples,'gating':'Class enabled only if validation AP50 >=.20 and an operating point with precision >=.50 and recall >=.20 was found with >=15 annotated boxes. Held-out test not used to select thresholds.'}
    RESULT.write_text(json.dumps(artifact,indent=2)); print(json.dumps(artifact,indent=2))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--epochs',type=int,default=12); parser.add_argument('--reuse-manifest',action='store_true'); a=parser.parse_args()
    with ZipFile(ARCHIVE) as z:
        if a.reuse_manifest:
            manifest=json.loads(MANIFEST.read_text())['splits']; verify_manifest(manifest)
        else:
            with ARCHIVE.open('rb') as f:
                if hashlib.file_digest(f,'md5').hexdigest()!='18d5acaea021f4f3b05b76e9a27fbd42': raise ValueError('Archive does not match publisher checksum')
            manifest=prepare(z)
        training(z,manifest,a.epochs)

if __name__=='__main__': main()
