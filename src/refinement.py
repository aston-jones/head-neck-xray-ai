"""Pure validation policy and normalized-box view fusion."""
from pathlib import Path
from statistics import fmean

ROOT=Path(__file__).resolve().parents[1]
DENTAL_POLICY=ROOT/'outputs/dental_refinement.json'
BONE_POLICY=ROOT/'outputs/bone_refinement.json'
BONE_ALT=ROOT/'models/bone_resnet18.pt'


def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda v:(v[2]-v[0])*(v[3]-v[1])
    return inter/max(1e-10,area(a)+area(b)-inter)


def fuse_views(original,mirrored):
    flipped=[(c,p,[1-b[2],b[1],1-b[0],b[3]]) for c,p,b in mirrored]
    used=set(); merged=[]
    for c,p,box in sorted(original,key=lambda d:-d[1]):
        iou,idx=max(((overlap(box,b),i) for i,(k,_,b) in enumerate(flipped) if k==c and i not in used),default=(0,-1))
        if iou>=.35:
            used.add(idx); _,q,other=flipped[idx]
            merged.append((c,fmean((p,q)),[(p*a+q*b)/(p+q) for a,b in zip(box,other)]))
        else: merged.append((c,p*.75,box))
    merged.extend((c,p*.75,b) for i,(c,p,b) in enumerate(flipped) if i not in used)
    kept=[]
    for c,p,b in sorted(merged,key=lambda d:-d[1]):
        if not any(c==k and overlap(b,other)>.40 for k,_,other in kept): kept.append((c,p,b))
    return kept


def bone_thresholds(labels,scores):
    y=list(labels); scores=list(scores)
    pos=sum(y); neg=len(y)-pos
    if not pos or not neg: raise ValueError('Both validation classes are required')
    def statistics(t):
        s=sum(bool(a) and b>=t for a,b in zip(y,scores))/pos
        c=sum(not a and b<t for a,b in zip(y,scores))/neg
        return s,c
    thresholds=sorted(set(scores))
    sensitive=max(t for t in thresholds if statistics(t)[0]>=.90)
    balanced=max((t for t in thresholds if t>=sensitive and statistics(t)[0]>=.80),key=lambda t:(sum(statistics(t)),t))
    return {'Sensitivity first':sensitive,'Balanced review':balanced}
