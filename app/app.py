"""Local radiograph research workstation. PNG/JPEG only."""
import csv
import json
import sys
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from workstation import DISCLAIMER, ROOT, SUPPORTED, locator_point, overlay, report
from audit_workstation import DATA, annotations, read_split
from bone_alt import refined_inspect
from refinement import BONE_ALT, BONE_POLICY

STUDIES = [SUPPORTED, 'Mandible / skull X-ray', 'Cervical spine X-ray', 'Neck / foreign-body study', 'Other / unsure']
AUDIT_PATH = ROOT / 'outputs/workstation_audit.json'
AUDIT = json.loads(AUDIT_PATH.read_text()) if AUDIT_PATH.is_file() else {}
BONE = json.loads(BONE_POLICY.read_text()) if BONE_POLICY.is_file() and BONE_ALT.is_file() else {}
BONE_METHOD = BONE.get('method','original')
BONE_NAME = {'original':'MobileNetV3 Small','resnet18':'ResNet18','ensemble':'MobileNetV3 Small + ResNet18'}[BONE_METHOD]
LOCATOR_PATH = ROOT / 'outputs/research_locator.json'
LOCATOR = json.loads(LOCATOR_PATH.read_text()) if LOCATOR_PATH.is_file() and (ROOT/'models/research_locator.pt').is_file() else {}
REPORTS = tempfile.TemporaryDirectory(prefix='xray-reports-')
POINTS = {k:v['threshold'] for k,v in AUDIT.get('validation', {}).items()}
if BONE:
    POINTS = BONE['thresholds']
if not POINTS:
    POINTS = {'Sensitivity first': json.loads((ROOT/'models/config.json').read_text())['threshold']}


def samples():
    if not (DATA/'dataset.csv').is_file():
        return {}
    with (DATA/'dataset.csv').open(newline='') as stream:
        meta = {r['image_id']:r for r in csv.DictReader(stream)}
    result = {}
    rows = read_split('test')
    for region, label in [('hand',1), ('leg',1), ('shoulder',0)]:
        for r in rows:
            path = ROOT / r['source']
            if path.is_file() and r['label'] == label and meta.get(path.name, {}).get(region) == '1':
                result[f'{region.title()} · {"fracture reference" if label else "non-fracture reference"} · {path.stem}'] = (path, r)
                break
    return result


CASES = samples()


def reference_for(path, row, im):
    boxes = annotations().get(path.name, []) if row['label'] and im.getexif().get(274,1) == 1 else []
    return {'source':'FracAtlas / original annotations', 'image_id':path.name,
            'dataset_label':'fracture' if row['label'] else 'non-fracture', 'boxes_normalized_xyxy':boxes}


def render_score(result):
    score, point = result['fracture_score'], result['threshold']
    if score is None:
        return '<div class="score-module"><strong>NOT ASSESSED</strong><p>No score calculated.</p></div>'
    return (f'<div class="score-module"><strong>FRACTURE SCORE&nbsp; {score:.3f}</strong>'
            f'<div class="meter" role="img" aria-label="Score {score:.3f}, threshold {point:.3f}">'
            f'<span style="width:{100*score:.4f}%"></span><i style="left:{100*point:.4f}%"></i></div>'
            f'<p>Threshold {point:.3f} · Uncalibrated model score, not patient probability</p></div>')


def review(upload, case, study, mode, strength):
    if not case and not upload:
        raise gr.Error('Upload a PNG/JPEG or pick a public reference case.')
    # Explicit input controls are not an automatic anatomy classifier.
    path, row = (Path(upload), None) if upload else CASES[case]
    if row is not None:
        study = SUPPORTED
    try:
        with Image.open(path) as im:
            if im.format not in {'PNG','JPEG'} or im.width*im.height > 16_000_000:
                raise gr.Error('Use a PNG or JPEG under 16 megapixels.')
            ref = reference_for(path, row, im) if row else None
            if study == SUPPORTED:
                score, original, cam = refined_inspect(im,BONE_METHOD)
                result = report(score, POINTS[mode], study, cam is not None, reference=ref, mode=mode)
                result['model'] = BONE_NAME+' / FracAtlas'
            else:
                from PIL import ImageOps
                original = ImageOps.exif_transpose(im).convert('RGB')
                score, cam = None, None
                result = report(None,None,study)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise gr.Error('This file could not be decoded as a supported image.') from exc
    original.thumbnail((1152,1152), Image.Resampling.LANCZOS)
    reference_image = None
    if ref and ref['boxes_normalized_xyxy']:
        reference_image = original.copy(); draw = ImageDraw.Draw(reference_image)
        for x0,y0,x1,y1 in ref['boxes_normalized_xyxy']:
            draw.rectangle((x0*original.width,y0*original.height,x1*original.width,y1*original.height), outline='#67efdc',width=3)
        if LOCATOR:
            with Image.open(path) as source_image:
                px, py = locator_point(source_image)
            x, y = px*original.width, py*original.height
            draw.ellipse((x-7, y-7, x+7, y+7), outline='#ffad62',width=4)
            result['experimental_research_point_xy'] = [px,py]
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=REPORTS.name, prefix='xray-research-', suffix='.json', delete=False) as f:
        json.dump(result,f,indent=2)
    summary = f"### Impression\n{result['impression']}\n\n### Findings\n{result['findings']}"
    if ref:
        summary += f"\n\n**Dataset reference:** {ref['dataset_label']}. Any reference boxes come from the dataset, not the model."
    summary += f'\n\n{DISCLAIMER}'
    return original, (overlay(original,cam,float(strength)) if cam is not None else None), reference_image, render_score(result), summary, f.name


def model_card():
    if not AUDIT:
        return 'Audit not available. Run `python3 src/audit_workstation.py`.'
    rows = ['| Operating point | Sensitivity | Specificity | F1 |', '|---|---:|---:|---:|']
    metrics=BONE['test']['selected']['operating_points'] if BONE else AUDIT['test']
    auc=BONE['test']['selected']['roc_auc'] if BONE else AUDIT['test_roc_auc']
    rows += [f"| {k} | {v['sensitivity']:.1%} | {v['specificity']:.1%} | {v['f1']:.3f} |" for k,v in metrics.items()]
    a = AUDIT['gradcam_peak_audit']
    return (f"**{BONE_NAME} · FracAtlas · {AUDIT['test_n']} test images · ROC-AUC {auc:.3f}**\n\n"+'\n'.join(rows)
            +f"\n\nIn the original MobileNet audit, the heatmap peak was inside a reference box on "
            f"{a['peak_inside_any_reference_box']}/{a['eligible_annotated_positives']} annotated positives. "
            "Grad-CAM is not a validated locator."
            + (f" The separate supervised point model hit a reference box on {LOCATOR['test']['peak_inside_any_reference_box']}/{LOCATOR['test']['annotated_positives']} annotated positives. It is illustrated only on public fracture examples and is not a validated detector." if LOCATOR else '')
            + f"\n\n{AUDIT['caveat']}")


CSS = '''body{background:#0d1518}.gradio-container{max-width:1500px!important;background:#0d1518;color:#dce7e6}
#mast{padding:20px 12px 14px;border-bottom:1px solid #325558}#mast h1{font-size:clamp(1.7rem,3vw,3.2rem);letter-spacing:-.04em;margin:.25rem 0;color:#edf7f3}
#mast small,.stages b{font-family:Consolas,monospace;color:#7ee2ce;letter-spacing:.12em}
.stages{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}.stages div{border:1px solid #355255;padding:10px;color:#dce7e6}.stages span{display:block;color:#acbfbd;font-size:.82em}
.score-module{padding:12px;background:#142529;color:#e8f4f2}.score-module strong{font:600 15px Consolas,monospace}.score-module p{color:#bdd0cb;font-size:12px}.meter{height:10px;background:#2d4143;position:relative;margin:9px 0}.meter span{height:100%;display:block;background:#71dbbf}.meter i{height:16px;position:absolute;top:-3px;width:2px;background:#ffb071}
@media(max-width:620px){.stages{grid-template-columns:repeat(2,1fr)}}'''

from dental_ui import build_tab

with gr.Blocks(title='X-ray AI | Research Workstation', delete_cache=(3600,3600)) as demo:
    gr.HTML('<header id="mast"><small>RADIOGRAPHY / RESEARCH WORKSTATION</small><h1>X-ray Triage Review</h1><p>Separate research models for dental findings and general bone screening. Jaw fractures and cervical trauma are not assessed.</p></header>')
    with gr.Tabs():
        with gr.Tab("Dental findings"):
            build_tab()
        with gr.Tab("General bone research"):
            gr.HTML('<div class="stages"><div><b>01 INGEST</b><span>Upload PNG/JPEG</span></div><div><b>02 COMPARE</b><span>Explore annotated reference cases</span></div><div><b>03 DETECT</b><span>Score + model attention</span></div><div><b>04 REPORT</b><span>Research findings &amp; impression</span></div></div>')
            with gr.Row():
                with gr.Column(scale=1, min_width=275):
                    upload = gr.File(file_types=['.png','.jpg','.jpeg'],label='De-identified radiograph')
                    case = gr.Radio(list(CASES), value=None, label='Public reference case', info='Clear the upload to review a reference case.')
                    study = gr.Dropdown(STUDIES, value=STUDIES[-1], label='Study type for uploads', info='Select anatomy manually. Public cases select their own scope.')
                    mode = gr.Dropdown(list(POINTS), value=next(iter(POINTS)), label='Review threshold')
                    strength = gr.Slider(0,1,value=.65,step=.05,label='Heatmap opacity for next run')
                    go = gr.Button('Run research review', variant='primary')
                with gr.Column(scale=3):
                    card = gr.HTML('<div class="score-module">No study evaluated</div>')
                    with gr.Row():
                        original = gr.Image(label='Radiograph', interactive=False, height=360)
                        heatmap = gr.Image(label='Grad-CAM · model attention', interactive=False, height=360)
                    with gr.Accordion('Dataset reference boxes (public fracture examples only)',open=False):
                        ref = gr.Image(label='Teal box: dataset annotation · Orange circle: experimental model point',interactive=False,height=350)
                    summary = gr.Markdown('### Research impression\nAwaiting a study. Not for diagnosis or treatment.')
                    download = gr.File(label='Download JSON research report', interactive=False)
            with gr.Accordion('Model evidence & limitations',open=False):
                gr.Markdown(model_card())
            go.click(review,[upload,case,study,mode,strength],[original,heatmap,ref,card,summary,download],api_name='review')

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', share=False, css=CSS, theme=gr.themes.Base(primary_hue='teal', neutral_hue='slate'))
