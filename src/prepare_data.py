from pathlib import Path
import hashlib, json, random
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/FracAtlas/images'; OUT=ROOT/'data/processed'; SUMMARY=ROOT/'outputs/dataset_summary.json'
SEED=31; LIMIT=800

def letterbox(im,size=224):
    im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((size,size),Image.Resampling.LANCZOS)
    canvas=Image.new('RGB',(size,size),(0,0,0)); canvas.paste(im,((size-im.width)//2,(size-im.height)//2)); return canvas

def main():
    rows=[]; seen=set()
    for folder,label in [('Non_fractured',0),('Fractured',1)]:
        for p in sorted((RAW/folder).glob('*')):
            try:
                digest=hashlib.md5(p.read_bytes()).hexdigest()
                if digest in seen: continue
                seen.add(digest); rows.append((p,label,digest))
            except (OSError,ValueError): pass
    # Balanced deterministic sample, capped at 800; split only after dedup.
    rng=random.Random(SEED); groups={y:[r for r in rows if r[1]==y] for y in (0,1)}
    n=min(LIMIT//2,len(groups[0]),len(groups[1])); chosen=[]
    for y in (0,1): rng.shuffle(groups[y]); chosen.extend(groups[y][:n])
    rng.shuffle(chosen); splits={'train':[], 'val':[], 'test':[]}
    for row in chosen:
        u=rng.random(); split='train' if u<.70 else ('val' if u<.85 else 'test'); splits[split].append(row)
    # Ensure deterministic balanced class stratification per split by allocating per class.
    splits={s:[] for s in ('train','val','test')}
    for y in (0,1):
        arr=[r for r in chosen if r[1]==y]; rng.shuffle(arr); a=round(.70*len(arr)); b=round(.15*len(arr));
        splits['train']+=arr[:a]; splits['val']+=arr[a:a+b]; splits['test']+=arr[a+b:]
    OUT.mkdir(parents=True,exist_ok=True); summary={'dataset_id':'FracAtlas (Figshare DOI 10.6084/m9.figshare.22363012.v7)','scope_limitation':'General musculoskeletal radiographs, not head/neck/cervical images; fracture vs non-fracture only.','seed':SEED,'unique_md5_images_before_sampling':len(rows),'selected_images':sum(map(len,splits.values())),'splits':{}}
    hashes={s:set() for s in splits}
    for s,items in splits.items():
        manifest=[]; counts={'0_normal':0,'1_abnormal':0}
        for i,(p,y,h) in enumerate(items):
            name=f'{i:04d}_{p.stem}.png'; dest=OUT/s/name; dest.parent.mkdir(parents=True,exist_ok=True)
            try:
                with Image.open(p) as im: letterbox(im).save(dest)
            except (OSError,ValueError):
                continue
            manifest.append({'path':str(dest.relative_to(ROOT)),'label':y,'source':str(p.relative_to(ROOT)),'md5':h}); counts['1_abnormal' if y else '0_normal']+=1; hashes[s].add(h)
        (OUT/f'{s}.json').write_text(json.dumps(manifest,indent=2)); summary['splits'][s]={'total':len(items),'class_counts':counts}
    summary['selected_images']=sum(v['total'] for v in summary['splits'].values())
    for v in summary['splits'].values(): v['total']=sum(v['class_counts'].values())
    summary['selected_images']=sum(v['total'] for v in summary['splits'].values())
    overlaps=[list(hashes[a]&hashes[b]) for a,b in [('train','val'),('train','test'),('val','test')]]
    summary['zero_hash_overlap']=not any(overlaps)
    SUMMARY.parent.mkdir(exist_ok=True); SUMMARY.write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
    if not summary['zero_hash_overlap']: raise RuntimeError('Hash leakage')
if __name__=='__main__': main()
