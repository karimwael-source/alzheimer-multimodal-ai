# Multimodal CN/MCI/AD experiment

Ahmed Barakat — 202200168; Karim Wael — 202202212

This is an exploratory two-cohort study using original MiND CN/MCI diagnoses and OASIS-1 documented probable Alzheimer diagnoses. MRI and actual recorded cognitive assessments are paired within each patient. CN controls come from both sources. The text is generated deterministically from recorded fields, not invented clinical prose.

**Interpretation:** AD occurs only in OASIS-1 and MCI only in MiND. Scanner, recruitment and MMSE-versus-MoCA differences are confounded with class. This study demonstrates the requested three-class multimodal pipeline; it does not establish generalizable clinical diagnosis. The exact MiND assessment-to-MRI interval is unavailable. These limitations and the measured source-only baseline must accompany the reported scores.

The Word report, Python code, genuine feature cache, split, trained classifiers, predictions and metrics are in this package. Results are reported only after actual training and checkpoint verification. Every model is evaluated on exactly the same test patients. The package excludes large MRI files and pretrained encoder downloads to stay below 20 MB.

Colab notebook: https://colab.research.google.com/drive/1rkIcUJkNQPZxOkPfAGOzFfu5AFlohMbF

Selected-patient dataset folder: https://drive.google.com/drive/folders/1YpZJU1mSCGXkd5Z958gL9yMjSDWkBfYp

Upload completeness and sharing status are recorded in docs/cloud_delivery.json. Drive access permissions have not been changed. Source metadata, diagnosis evidence and hashes accompany the dataset. For full reproduction use the acquisition and preparation scripts; for classifier replay use the supplied measured feature cache.
