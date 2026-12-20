# X-ray Triage Review

Local research workstation: **Ingest → Compare → Detect → Report**. Open `http://127.0.0.1:7860`. Upload a de-identified PNG/JPEG or pick a bundled public reference case. The JSON report includes the score, review threshold, research findings and impression. The score is uncalibrated and is not a patient probability. Reference boxes are annotations, not model detections. An experimental model point is shown only on public fracture examples for comparison.

## Run locally

This repository contains source code and tests. It does not distribute radiographs, checkpoints, generated reports, or the files produced by training. On a fresh clone, install the dependencies, create the local artifact directories, and follow the training instructions below before launching the app:

```bash
python -m pip install -r requirements.txt
python -c "from pathlib import Path; [Path(p).mkdir(exist_ok=True) for p in ('data', 'models', 'outputs')]"
```

With the trained artifacts available:

```bash
python3 app/app.py
python3 tests/smoke_workstation.py  # in a second terminal while the app is running
```

## Panoramic dental findings

The **Dental findings** tab uses a separate ResNet18-based box detector on adult panoramic dental radiographs. Choose a public example or upload a de-identified PNG/JPEG and confirm the modality. It shows thresholded candidate boxes and exports a research JSON report. It does not assess jaw fractures, cervical injury, swallowed objects, or any untrained dental condition.

Training source: Mureșanu, Hedeșiu and Iacob, [Zenodo 15487430](https://doi.org/10.5281/zenodo.15487430), CC BY 4.0; cite [the companion paper](https://doi.org/10.3390/diagnostics14202336). The official archive was checked against the publisher checksum. The working subset preserves the publisher's internal train/validation/test folders and removes duplicate image IDs, decoded pixel duplicates and very close perceptual hashes before sampling. The separately packaged external folder is not used because it carries a conflicting class legend. Patient independence and external performance have not been established. Training and threshold selection use no test labels.

To reproduce locally, save [the official archive](https://zenodo.org/records/15487430/files/panoramic_radiography_yolo_dataset_14_classes.zip?download=1) as `data/dental_15487430.zip`, then run:

```bash
python3 src/train_dental.py --epochs 12
python3 app/app.py
python3 tests/smoke_dental.py  # run separately once the app is up
```

`outputs/dental_manifest.json` records source and split counts; `outputs/dental_metrics.json` records test metrics and operating points. AP50 measures the ranked quality of predicted boxes against the supplied annotations, using an intersection-over-union cutoff of 0.50. Per-class precision and recall reflect the actual validation-selected thresholds. Findings that fail the validation gate are not shown. Example cases are selected to illustrate the feature, not to estimate model performance.

## Reproduce the general bone model

From a clean Python environment install `requirements.txt`. If raw data are absent, download [the original ZIP](https://ndownloader.figshare.com/files/65518038) to `data/FracAtlas.zip` and extract it to `data/raw/` (the resulting directory must be `data/raw/FracAtlas/`). Then run:

```bash
python src/prepare_data.py
python src/train.py
python src/evaluate.py
python src/audit_workstation.py
python src/train_locator.py
python app/app.py
```

Original standalone CLI: `python src/predict.py data/processed/test/0000_IMG0000655.png`. It uses the original classifier interface; use the workstation for scope checks, the structured research impression and threshold options. The classifier starts from torchvision ImageNet weights, which may download on the first run.

## Measured performance

The refinement scripts are `python3 src/refine_bone.py` and `python3 src/refine_dental.py`. Run them after the original models and audits, then restart the demo. `outputs/bone_refinement.json` and `outputs/dental_refinement.json` log the baseline, the validation-selected policy and the held-out comparison. The dental policy can combine original and left-right mirrored predictions, mapping boxes back into the original coordinates before matching them. This mirrors pixels for inference only; it does not infer laterality. The bone script tries a fine-tuned ResNet18 and an ensemble with the original MobileNet, retaining the incumbent if neither clears the validation rule. The comparisons reuse the historical held-out splits; they are not external validation. Re-run refinements if the underlying checkpoints are rebuilt.

FracAtlas (CC BY 4.0, DOI [10.6084/m9.figshare.22363012.v7](https://doi.org/10.6084/m9.figshare.22363012.v7)): 558 train / 120 validation / 119 test. On the reused image-level holdout, the updated ResNet18 reached ROC-AUC 0.899 versus 0.837 for the original MobileNet. At the updated sensitivity-first threshold, sensitivity was 86.7% and specificity 72.9%. The task is fracture vs non-fracture; a negative result does not mean otherwise normal. MD5 overlap is zero, but patient IDs are unavailable and near-duplicates are not ruled out.

On 98 held-out panoramic X-rays, the updated dental model's box precision/recall were 78.9%/60.0% for implants and 82.4%/73.7% for impacted teeth. Prosthetic restoration and periodontal bone loss remain disabled. These are internal retrospective comparisons, not external or clinical validation.

The Grad-CAM peak landed inside a source annotation box on 0/60 annotated test positives. A separate supervised point head trained on actual FracAtlas boxes hit 22/60. These are positive-only pointing results, not a bounding-box detector or a measure of detection precision. Artifacts: `outputs/workstation_audit.json`, `outputs/research_locator.json`, `models/research_locator.pt`.

## PDF roadmap coverage

- **Works:** local PNG/JPEG review, public reference cases, binary classifier, score meter, attention map, real annotation comparison and short structured research reports.
- **Not assessed:** jaw/skull, cervical spine, dislocations, foreign bodies and other unsupported studies. Upload scope is declared by the user, not verified by a model. DICOM, automated case retrieval, lesion measurements, clinical recommendations and clinical diagnosis are not implemented.
- **Why:** FracAtlas targets hand, leg, hip and shoulder. [VinDr-SpineXR](https://physionet.org/content/vindr-spinexr/1.0.0/) is access-restricted; the [Cervical Spine X-ray Atlas](https://doi.org/10.1038/s41597-024-03383-0) contains landmarks and symptom/alignment labels, not the required trauma labels; [RSNA Cervical Spine Fracture Detection](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection) uses CT. No suitable ready-made, anonymous-download labeled head/neck plain-X-ray dataset was verified under the project constraints. Before enabling head/neck, use an appropriate labeled radiograph cohort, train/test by patient, and validate externally with radiology expert review.

**This software is not for diagnosis, treatment, or ruling out injury. Only use de-identified research images.**
