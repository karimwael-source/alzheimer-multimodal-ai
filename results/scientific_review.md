# Independent scientific review

The experiment is reproducible, but the small combined cohort does not establish clinical diagnostic performance or a fusion benefit.

All 72 selected people were independently joined to the original clinical tables. Recorded age, sex, MMSE/MoCA and source diagnoses agree with the manifest. MiND provides genuine CN/MCI diagnostic groups. OASIS1 probable AD follows its original study definition; no MCI label was invented from CDR or MMSE. The diagnostic definitions across the two studies are not harmonized. MiND does not supply the exact interval between its baseline assessment and MRI.

The common patient split contains 44 training, 14 validation and 14 test participants. Every partition has all three classes and CN participants from both cohorts. Patient identifiers, original MRI checksums and normalized image hashes are unique. The fitted image scaler and PCA saw only the 44 training patients; the TF-IDF vocabulary and inverse document frequencies independently match a training-only refit. Source, patient identifiers, CDR and diagnosis names are excluded from model inputs.

All eight saved models reproduce their original predictions and metrics in an independent local environment. A held-out MiND MRI was also read and encoded again from its original NIfTI file on a different machine/GPU. Its maximum feature difference from the Colab CPU cache was 0.00001316 and its fusion probability difference was 0.000000954. This is a reproducibility check on an existing test participant, not a new generalization experiment. Original Colab verification and the separate local replay are preserved.

The primary neural fusion obtained 10/14 correct (71.43%) and macro F1 0.6566. The validation-selected best unimodal baseline, logistic text, obtained the same accuracy with macro F1 0.7000. Their paired macro F1 difference is -0.0434, with a wide patient-bootstrap 95% interval of approximately [-0.2572, 0.1364]. The evidence does not demonstrate improved fusion performance. Seeds 43 and 44 are reported as sensitivity checks; seed 42 remains the predefined primary result.

The most serious limitation is source confounding: all AD cases are OASIS1 and all MCI cases are MiND. MRI acquisition/processing and MMSE-versus-MoCA instrument names reveal source. A classifier using source alone achieves the same 71.43% accuracy as the primary fusion. The MRI-only classifier has exactly the source-only confusion matrix and recognizes none of the four CN test participants; fusion recognizes only one. These findings must accompany any headline accuracy. Cognitive scores also overlap the diagnostic criteria. This is an exploratory implementation demonstration, not a validated clinical tool.

Machine-readable evidence: `seed_42/independent_audit.json`, `seed_42/verification_colab.json`, `seed_42/verification_local.json`, `seed_42/report_evidence.json`, and original archived Colab results.
