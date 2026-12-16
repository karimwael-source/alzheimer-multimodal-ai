# MRI and clinical assessment text classification

Ahmed Barakat — **202200168**; Karim Wael — **202202212**

**Status: the real 72-patient experiment executed successfully in Google Colab. Eleven software tests and eight saved-model replay checks passed. Results below are measured, with severe limitations described explicitly.**

This project combines original **CN/MCI diagnoses from MiND** with **clinically diagnosed probable AD and nondemented controls from OASIS-1**. Both modalities belong to the same person. MiND supplies actual baseline MoCA; OASIS-1 supplies actual MMSE and an MRI-session clinical table. The original OASIS factsheet explicitly states that its participants with CDR>0 were diagnosed with probable AD; none are relabelled as MCI. CDR and diagnosis are excluded from model inputs. No synthetic patient records are used as scientific data.

**This is a severely confounded multi-cohort demonstration, not a clinically validated diagnostic model.** AD appears only in OASIS-1 and MCI only in MiND; CN is included from both. MRI acquisition and preprocessing differ. The words MMSE/MoCA and their missingness identify source. These instruments are retained separately and are never equated, converted or invented. A training-only source/instrument baseline and source-specific test metrics quantify part of this problem. Patient-level splitting prevents repeated-patient leakage but cannot remove source confounding. MiND does not supply exact assessment dates, so its pairing is explicitly baseline participant-level, not claimed same-day.

## Data sources and acquisition

- MiND OpenNeuro `ds007857`, CC0: [dataset](https://openneuro.org/datasets/ds007857/versions/1.0.3), [clinical dictionary](https://raw.githubusercontent.com/OpenNeuroDatasets/ds007857/main/participants.json). One `ses-placebo` structural MRI per person and original neuropsychological diagnostic group. Source metadata and image hashes are retained.
- OASIS-1: [original study factsheet](https://bpb-us-e2.wpmucdn.com/sites.wustl.edu/dist/6/4383/files/2024/03/oasis_cross-sectional_facts-bcc7a002dfb104f4.pdf), [original WUSTL MRI archives](https://download.nrg.wustl.edu/data/). The original atlas-registered, gain-field-corrected T1 image is converted from Analyze format to canonical NIfTI. Tissue segmentation is not used. The original clinical CSV is obtained through a documented mirror because the source website did not respond; no mirror MRI preprocessing is used.
- The prespecified target is 24 patients per class, with 12 CN from each source, age 60+ and observed cognitive scores. Selection uses original ID ordering, not model performance. This convenience sample is not population-representative. The manifest records the actual final counts.
- `data/exploratory/metadata/` records source URLs, original data dictionaries, clinical tables, acquisition receipts and hashes. `paired_manifest.json` records every same-person join and its temporal limitations.

## Implemented architecture

- MRI: a frozen ImageNet ResNet18 and a frozen ImageNet ViT B16 encode up to 12 uniformly distributed central slices per patient. Mean and standard deviation pooling yields 1,024 CNN plus 1,536 ViT values. Both encoders receive the same patient's real MRI. Their features are concatenated; training-only standardization and PCA reduce the high-dimensional vector to at most eight components, which are scaled using training data only.
- Clinical text: deterministic descriptions of **actual** recorded assessment values. TF-IDF uses unigrams/bigrams and a training-only vocabulary. This is assessment-derived text, not a fabricated clinical narrative or a claim of clinician-authored prose. Diagnosis, CDR, identifiers and arbitrary free-text fields are excluded.
- Deep classifier: each available feature branch projects to 32 units with layer normalization, ReLU and dropout. Feature concatenation feeds a 16-unit hidden layer and a three-class softmax output. MRI-only, text-only and fused networks are independently trained. Logistic baselines are also supplied.
- Evaluation: one common patient-level approximately 60/20/20 partition, stratified by class and source to keep both CN sources in every partition; validation early stopping; identical test patients for every model; accuracy, balanced accuracy, macro precision/recall/F1, per-class scores, confusion matrices, macro ROC AUC, Wilson accuracy limits and a paired stratified patient bootstrap. Fusion repeats training seeds 43 and 44 on the same split; this is initialization sensitivity, not cross-validation.

The CNN/ViT are frozen feature extractors, not MRI-specialized encoders trained end-to-end on this cohort. No common skull stripping, registration or scanner harmonization is performed: OASIS has source-provided atlas registration, while MiND is canonicalized from original NIfTI. Cognitive scores may overlap diagnostic criteria. Neither high test performance nor an apparent fusion gain establishes clinical generalization.

## Actual measured outcomes

The cohort contains 24 patients per class. The fixed patient/source-stratified split is 44 training, 14 validation and 14 test participants. Every model below uses those identical 14 test patients.

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| CNN+ViT MRI, deep classifier | 71.43% | 0.5556 |
| TF-IDF clinical text, deep classifier | 64.29% | 0.6370 |
| CNN+ViT+TF-IDF deep fusion | 71.43% | 0.6566 |
| MRI logistic baseline | 64.29% | 0.6043 |
| Text logistic baseline | 71.43% | 0.7000 |
| Fused logistic baseline | 57.14% | 0.5778 |

**No convincing fusion benefit was demonstrated.** The validation-selected unimodal comparator is logistic text; fusion's macro F1 difference is −0.0434, with a paired-bootstrap 95% interval of −0.2572 to 0.1364. The source/instrument-only diagnostic reaches 71.43% accuracy without MRI pixels or cognitive scores. MRI-only has zero CN recall and exactly the source-only confusion pattern. Fusion correctly recognizes only 1 of 4 CN test participants. These results expose substantial source shortcuts and cannot support a clinical diagnosis claim. Primary seed 42 is retained; seeds 43/44 are reported only as sensitivity checks, not used to select favorable test results.

The executed cloud environment recorded Python 3.13.18, PyTorch 2.14.1+cpu, NumPy 2.4.6 and scikit-learn 1.6.1. The local requirements provide a Python 3.11-compatible inference environment; numerical replay is checked against saved probabilities rather than assuming bit-identical retraining across library versions.

## Strict data intake

Create a JSON list or an object containing `records`. Each record must contain:

| Field | Meaning |
|---|---|
| `patient_id` | A stable pseudonymous identifier; exactly one selected paired visit per patient |
| `visit_id` | The selected MRI and clinical assessment visit |
| `label` | Original `CN`, `MCI` or `AD` diagnosis |
| `mri_paths` | Ordered paths to the patient's MRI files, relative to the supplied data root |
| `clinical` | Whitelisted actual numeric fields and recorded sex |
| `provenance` | Dataset URL and matching `mri_patient_id`, `clinical_patient_id`, `mri_visit_id`, `clinical_visit_id` |

Clinical fields currently supported: `mmse` (0–30), `moca` (0–30), `adas_cog` (0–85, with the version documented by the source), `age_years`, `sex`, `weight_kg`, and `education_years`. At least one genuine cognitive assessment is required for every included patient. Missing values are not invented. Adapt the allowed-field schema only using a real source's data dictionary.

The pairing fields use canonical pseudonyms after a documented source-ID join; they must agree with `patient_id` and `visit_id`. This checks the prepared manifest, but does not replace an audit of the original join and visit dates. MRI file paths and identifiers never enter either model as features. Identical MRI files assigned to different patients are rejected before splitting.

Supported MRI inputs: canonicalized 3D NIfTI (`.nii`/`.nii.gz`), an ordered sequence of single-frame grayscale DICOM files, grayscale image slices, or a pixel-only `.npy` array shaped `slices × height × width`. The code does not print DICOM headers. Review source permissions and de-identification before distributing any data.

## Run locally with genuine data

Use Python 3.11 and an isolated environment. CUDA is optional; a GPU accelerates frozen MRI encoding.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/acquire_exploratory.py
python scripts/prepare_exploratory.py
python -m alzheimer.features --manifest data/exploratory/paired_manifest.json
python -m alzheimer.train --seed 42
python -m alzheimer.train --seed 43
python -m alzheimer.train --seed 44
python -m alzheimer.evaluate
python scripts/verify_results.py
```

The acquisition step cannot be replaced with fake rows. The pipeline intentionally stops when required real data are absent or when only demographics are supplied. Tests use clearly labelled synthetic fixtures to check software contracts; test fixture performance is not a research result.

## Google Colab

`Alzheimer_Colab.ipynb` contains source and dependency setup. The acquisition version obtains original public MRI and prepares the real cohort in Colab; the compact reproduction builder can embed the resulting real CNN+ViT features with SHA256 checks so classifier training and evaluation can be rerun on CPU. The full raw-data acquisition and extraction source remains available. Consult the notebook's execution outputs and provenance to distinguish where feature extraction and classifier fitting ran. No unauthorized ADNI data or fabricated cognitive values are included. Uploading a notebook alone is not evidence that it executed.

`Alzheimer_Colab_Executed.ipynb` preserves the actual acquisition, execution and completion outputs from the connected Colab runtime. `results/scientific_review.md` documents an independent source-record audit, training-only transform checks, checkpoint replays, and a fresh-MRI inference replay on a separate machine.

For a new research inference using actual recorded values, run `python -m alzheimer.infer --mri path/to/scan.nii.gz --moca 27 --age 74 --sex male` (replace every example value with the person's real record). MMSE is supplied with `--mmse` instead. No diagnosis label is required for inference. The output is exploratory and must not be interpreted as a clinical diagnosis.

The original ADNI route requires approval and prohibits ordinary redistribution of participant-level data. Do not upload ADNI records to public-facing AI tools or a public Google Drive folder. A suitable alternative must meet the same three-class, patient-alignment and genuine-assessment requirements.

## Outputs after a real successful run

- `data/processed/features.npz`, `patients.json`, `extraction.json`: aligned real features, partition and provenance.
- `models/seed_*/`: fitted preprocessors and classifier checkpoints.
- `results/seed_42/metrics.csv`, `detailed_metrics.json`, prediction tables and figures: actual measured outcomes.
- `results/seed_42/paired_comparison.json`: fusion versus the validation-selected unimodal comparator.
- `results/seed_42/verification.json`: independent checkpoint replay and metric recomputation.
- `results/seed_42/report_evidence.json`: evidence for the final Word report.
- `results/seed_42/confounding_audit.json`, `cohort_metrics.csv`: source/instrument-only diagnostic and source-specific held-out results.

The result files are from the completed real Colab experiment. Dataset transfer, final Word report and submission packaging have separate completion checks. Original clinical definitions also differ across cohorts: OASIS very-mild probable AD is not harmonized to MiND's modern MCI definition.

Fresh research inference accepts real supplied measurements without needing a true label:

```text
python -m alzheimer.infer --mri path/to/scan.nii.gz --mmse 27 --age 75 --sex female
```

Use an actually recorded score; the displayed example is command syntax, not a study participant or a fabricated research result. The output remains an exploratory model prediction, not a medical diagnosis.
