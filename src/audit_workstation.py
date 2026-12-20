"""Lock an optional balanced operating point on validation, then audit the existing test set."""
from collections import defaultdict
import csv
import json
import numpy as np
from PIL import Image
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, roc_auc_score, roc_curve)
from workstation import ROOT, inspect, model_bundle

DATA = ROOT / 'data/raw/FracAtlas'


def read_split(split):
    return json.loads((ROOT / 'data/processed' / f'{split}.json').read_text())


def annotations():
    coco = json.loads((DATA / 'Annotations/COCO JSON/COCO_fracture_masks.json').read_text())
    imgs = {i['id']: i for i in coco['images']}
    boxes = defaultdict(list)
    for a in coco['annotations']:
        i = imgs[a['image_id']]
        x, y, w, h = a['bbox']
        boxes[i['file_name']].append([x/i['width'], y/i['height'], (x+w)/i['width'], (y+h)/i['height']])
    return boxes


def stats(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {'threshold': threshold, 'sensitivity': tp/(tp+fn), 'specificity': tn/(tn+fp),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred)),
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}


def run():
    val = read_split('val')
    _, cfg, _ = model_bundle()
    probabilities = []
    for row in val:
        with Image.open(ROOT / row['path']) as im:
            probabilities.append(inspect(im, False))
    vy = np.array([r['label'] for r in val]); vp = np.array(probabilities)
    fpr, tpr, thresholds = roc_curve(vy, vp, drop_intermediate=False)
    eligible = np.flatnonzero(np.isfinite(thresholds) & (tpr >= .80) & (thresholds >= cfg['threshold']))
    best = max(eligible, key=lambda i: (tpr[i]-fpr[i], tpr[i])) if len(eligible) else None
    points = {'Sensitivity first': cfg['threshold'], 'Balanced review': float(thresholds[best]) if best is not None else cfg['threshold']}
    boxes = annotations(); test = read_split('test'); scores = []; eligible_cam = hits = available = 0; area_sum = 0.
    for row in test:
        path = ROOT / row['source']
        with Image.open(path) as im:
            score, _, cam = inspect(im)
            score_boxes = boxes[path.name] if row['label'] else []
            if score_boxes and im.getexif().get(274, 1) == 1:
                eligible_cam += 1
                grid = np.zeros(cam.shape if cam is not None else (224,224), dtype=bool)
                yy, xx = np.ogrid[:grid.shape[0], :grid.shape[1]]
                xx, yy = (xx+.5)/grid.shape[1], (yy+.5)/grid.shape[0]
                for x0,y0,x1,y1 in score_boxes:
                    grid |= (xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1)
                area_sum += float(grid.mean())
                if cam is not None:
                    available += 1
                    hits += bool(grid.flat[int(cam.argmax())])
        scores.append(score)
    y = np.array([r['label'] for r in test]); scores = np.array(scores)
    summary = {'selection_rule': 'Maximize validation balanced accuracy with recall >=0.80 and threshold no lower than the original. No test labels used for threshold selection.',
               'validation_n': len(val), 'test_n': len(test), 'test_roc_auc': float(roc_auc_score(y, scores)),
               'validation': {k:stats(vy,vp,v) for k,v in points.items()},
               'test': {k:stats(y,scores,v) for k,v in points.items()},
               'gradcam_peak_audit': {'test_positives': int(y.sum()), 'eligible_annotated_positives': eligible_cam,
                                      'usable_heatmaps': available, 'peak_inside_any_reference_box': hits,
                                      'mean_reference_box_area_fraction': area_sum/eligible_cam if eligible_cam else None},
               'caveat': 'Retrospective check on the original, previously reported holdout; not independent external validation. Image-level splits only.'}
    (ROOT / 'outputs/workstation_audit.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    run()
