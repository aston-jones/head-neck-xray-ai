"""Dental tab for the local Gradio research workstation."""
import json
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from dental import CHECKPOINT, RESULT, ROOT, dental_policy, detect

READY=CHECKPOINT.exists() and RESULT.exists()
INFO=json.loads(RESULT.read_text()) if READY else {}
REFINED=dental_policy() if READY else None
EXAMPLES={row['finding']:ROOT/row['path'] for row in INFO.get('examples',[]) if (ROOT/row['path']).is_file()}
NOT_ASSESSED=['Mandibular fracture','Cervical spine injury','Swallowed foreign bodies']
NOTICE='Research only. This report is not a diagnosis; a missing box does not rule out any dental condition.'
COLORS={'Dental implant':'#77ffe5','Prosthetic restoration':'#ffd16c','Periodontal bone loss':'#ff959a','Impacted tooth':'#cfd0ff'}


def draw_boxes(original,findings):
    canvas=original.copy(); painter=ImageDraw.Draw(canvas)
    font=ImageFont.load_default(size=max(14,canvas.width//70))
    for f in findings:
        x0,y0,x1,y1=f['box_xyxy_normalized']; x0,x1=x0*canvas.width,x1*canvas.width; y0,y1=y0*canvas.height,y1*canvas.height
        color=COLORS[f['finding']]; painter.rectangle((x0,y0,x1,y1),outline=color,width=max(2,canvas.width//300))
        text=f['finding']; bounds=painter.textbbox((0,0),text,font=font); w=bounds[2]+10; h=bounds[3]+7
        x=max(0,min(canvas.width-w,x0)); y=max(0,y0-h)
        painter.rectangle((x,y,x+w,y+h),fill=color); painter.text((x+4,y+1),text,fill='#101617',font=font)
    return canvas


def dental_review(upload,example,confirmed):
    if not READY: raise gr.Error('The dental model is not available yet.')
    if not upload and not example: raise gr.Error('Upload a panoramic dental X-ray or select a public example.')
    source=Path(upload) if upload else EXAMPLES[example]
    evaluated=bool(confirmed or not upload)
    try:
        with Image.open(source) as im:
            if im.format not in {'PNG','JPEG'} or im.width*im.height>16_000_000:
                raise gr.Error('Use a PNG or JPEG under 16 megapixels.')
            if evaluated: original, findings=detect(im)
            else: original, findings=ImageOps.exif_transpose(im).convert('RGB'), []
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise gr.Error('This file could not be decoded.') from exc
    original.thumbnail((1400,900),Image.Resampling.LANCZOS)
    count={}
    for finding in findings: count[finding['finding']]=count.get(finding['finding'],0)+1
    if not evaluated: impression='Not assessed — confirm that the upload is a panoramic dental X-ray.'
    elif count: impression='Candidate findings for review: '+', '.join(f'{n} × {k.lower()}' for k,n in count.items())+'.'
    else: impression='No supported finding exceeded its threshold. This is not a normal result or a rule-out.'
    text='### Research impression\n'+impression+'\n\n'+NOTICE
    report={'status':'screened' if evaluated else 'not_assessed','scope':'Adult panoramic dental radiograph (user-declared for uploads)',
            'model':'ResNet18 dental research detector','dataset':INFO['source'], 'public_example':None if upload else example,
            'findings':findings,'impression':impression,'not_assessed':NOT_ASSESSED,'disclaimer':NOTICE,
            'score_definition':'Uncalibrated detection score; not a probability of disease.'}
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',suffix='.json',prefix='dental-research-',dir=REPORTS.name,delete=False) as f:
        json.dump(report,f,indent=2)
    return original,draw_boxes(original,findings) if evaluated else None,text,f.name


REPORTS=tempfile.TemporaryDirectory(prefix='dental-reports-')


def model_card():
    if not READY: return 'No measured results are available.'
    rows=['| Finding | Enabled | Test box AP50 | Test box precision | Test box recall |','|---|---|---:|---:|---:|']
    fmt=lambda x: '—' if x is None else f'{x:.1%}'
    for label,v in INFO['classes'].items():
        if REFINED:
            metrics=REFINED['test'][label]['selected']
            rows.append(f"| {label} | {'Yes' if metrics['threshold'] is not None else 'No'} | {fmt(metrics['box_ap50'])} | {fmt(metrics['precision'])} | {fmt(metrics['recall'])} |")
        else:
            rows.append(f"| {label} | {'Yes' if v['threshold'] is not None else 'No'} | {fmt(v['test_localization_AP50'])} | {fmt(v['test_localization_precision'])} | {fmt(v['test_localization_recall'])} |")
    return f"**{INFO['test_images']} held-out images.** A predicted box counts as a match only when it overlaps the annotated box by at least 50% IoU.\n\n"+'\n'.join(rows)+"\n\nSingle public release; this is not clinical validation. [Dataset and license](https://zenodo.org/records/15487430)."


def build_tab():
    gr.Markdown('## Panoramic dental findings\nAdult dental X-rays only. Not a diagnostic service. Jaw fractures, neck injuries, and swallowed objects are **not assessed**.')
    with gr.Row():
        with gr.Column(scale=1,min_width=270):
            upload=gr.File(file_types=['.jpg','.jpeg','.png'],label='Upload de-identified panoramic X-ray')
            example=gr.Radio(list(EXAMPLES),value=None,label='Public demonstration examples',info='Selected examples illustrate matching detections; not representative. Uploads take precedence.')
            confirmed=gr.Checkbox(label='I confirm this upload is a panoramic dental X-ray',value=False)
            go=gr.Button('Detect dental findings',variant='primary',interactive=READY)
        with gr.Column(scale=3):
            original=gr.Image(label='Original panoramic radiograph',interactive=False,height=300)
            marked=gr.Image(label='Candidate findings · model-predicted boxes',interactive=False,height=300)
            impression=gr.Markdown('Awaiting a study.' if READY else 'The dental model is unavailable.')
            download=gr.File(label='Download research JSON',interactive=False)
    with gr.Accordion('Held-out evidence and limitations',open=False): gr.Markdown(model_card())
    go.click(dental_review,[upload,example,confirmed],[original,marked,impression,download],api_name='dental_review')
