"""Create the Word report from completed, verified experiment outputs only.

Run with the bundled document Python runtime. Rendering is a separate QA step.
"""
import json
from pathlib import Path
import csv
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/seed_42'
NAMES = {
    'neural_video': 'Video neural network', 'neural_audio': 'Audio neural network',
    'neural_text': 'Text neural network', 'neural_fusion': 'Deep multimodal fusion',
    'logistic_video': 'Video logistic regression', 'logistic_audio': 'Audio logistic regression',
    'logistic_text': 'Text logistic regression', 'logistic_fusion': 'Fusion logistic regression',
    'no_video': 'Deep fusion without video', 'no_audio': 'Deep fusion without audio',
    'no_text': 'Deep fusion without text',
}
CLASSES = {'changing_tire': 'Changing a tire', 'coffee': 'Making coffee',
           'cpr': 'Performing CPR', 'jump_car': 'Jump starting a car', 'repot': 'Repotting a plant'}


def load(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def pct(value):
    return f'{100 * value:.1f}%'


def shade(cell, fill):
    element = OxmlElement('w:shd'); element.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(element)


def table(doc, headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for cell, title, width in zip(t.rows[0].cells, headers, widths):
        cell.width = Inches(width); cell.text = title; shade(cell, 'E7EDF2')
        for r in cell.paragraphs[0].runs: r.bold = True
    repeat = OxmlElement('w:tblHeader'); t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = t.add_row().cells
        for cell, value, width in zip(cells, row, widths):
            cell.width = Inches(width); cell.text = str(value)
    for row in t.rows:
        no_split = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(no_split)
        for j, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            prop = cell._tc.get_or_add_tcPr()
            borders = OxmlElement('w:tcBorders')
            for edge in ['top', 'left', 'bottom', 'right']:
                b = OxmlElement('w:' + edge)
                for key, value in [('val', 'single'), ('sz', '4'), ('color', 'D9D9D9')]:
                    b.set(qn('w:' + key), value)
                borders.append(b)
            prop.append(borders)
            margins = OxmlElement('w:tcMar')
            for edge in ['top', 'left', 'bottom', 'right']:
                m = OxmlElement('w:' + edge); m.set(qn('w:w'), '90'); m.set(qn('w:type'), 'dxa'); margins.append(m)
            prop.append(margins)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                if j: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs: run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def paragraph(doc, text):
    return doc.add_paragraph(text)


def figure(doc, name, caption, width=6.35):
    path = RESULTS / 'figures' / name
    if not path.exists(): raise FileNotFoundError(path)
    p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for drawing in p._p.iter(qn('wp:docPr')): drawing.set('descr', caption)
    p = doc.add_paragraph(caption, style='Caption')
    p.paragraph_format.space_after = Pt(8)


def heading(doc, title, page=False):
    if page: doc.add_page_break()
    doc.add_heading(title, level=1)



NAMES = {'neural_mri':'CNN + ViT neural classifier', 'neural_text':'TF-IDF neural classifier', 'neural_fusion':'Multimodal neural classifier', 'logistic_mri':'MRI logistic regression', 'logistic_text':'Text logistic regression', 'logistic_fusion':'Fusion logistic regression'}

def main():
    evidence=load('report_evidence.json'); proof=load('verification.json')
    if proof.get('status')!='PASS':raise RuntimeError('Verified actual results required')
    metrics=evidence['metrics']; config=evidence['config']; data=evidence['data']
    patients=json.loads((ROOT/'data/processed/patients.json').read_text())
    manifest=json.loads((ROOT/'data/exploratory/paired_manifest.json').read_text())
    doc=Document(); doc.core_properties.title='Multimodal CN/MCI/AD Classification: An Exploratory Two-Cohort Study'
    doc.core_properties.author='Ahmed Barakat; Karim Wael'
    section=doc.sections[0];section.page_width=Inches(8.27);section.page_height=Inches(11.69)
    section.top_margin=section.bottom_margin=Inches(.65);section.left_margin=section.right_margin=Inches(.7)
    normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(10)
    normal.paragraph_format.space_after=Pt(6)
    for style in ['Title','Heading 1','Heading 2']:
        doc.styles[style].font.name='Calibri';doc.styles[style].font.color.rgb=RGBColor.from_string('17324D')
    for style in doc.styles:
        if hasattr(style,'element'):
            for border in list(style.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('Ahmed Barakat 202200168 | Karim Wael 202202212 | ').font.size=Pt(8)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.add_heading('Multimodal Alzheimer’s Disease Classification',0)
    paragraph(doc,'Project 1 | MRI and clinical assessment-derived text | 29 November 2026')
    paragraph(doc,'Ahmed Barakat — 202200168\nKarim Wael — 202202212')
    doc.add_heading('Scope and principal result',1)
    paragraph(doc,'This is an exploratory CN/MCI/AD classification experiment using real MRI scans and real cognitive assessments matched to the same individuals. It combines openly accessible MiND and OASIS-1 records because access to a single suitable three-class cohort was unavailable. It implements the requested CNN + ViT image branch, TF-IDF text branch and feature-level neural fusion, with exactly the same held-out patients for all models.')
    paragraph(doc,'The important limitation is confounding: AD cases come from OASIS-1 and MCI cases from MiND. Controls come from both cohorts. MRI acquisition and cognitive instruments differ, so a classifier can exploit source-related signals. Patient-level separation prevents patient overlap but does not eliminate this problem. The scores demonstrate this pipeline on the assembled cohort; they do not establish reliable clinical diagnosis or a generalizable benefit of fusion.')
    table(doc,['Model','Accuracy','Macro F1','Macro AUC'],[[NAMES[n],pct(metrics[n]['accuracy']),f"{metrics[n]['macro_f1']:.3f}",f"{metrics[n]['macro_ovr_auc']:.3f}"] for n in ['neural_mri','neural_text','neural_fusion']],[3.1,1,1,1.1])
    n=data['patients'];split=data['split_counts']
    paragraph(doc,f"The analyzed cohort contains {n} unique patients: "+', '.join(f'{v} {k}' for k,v in data['class_counts'].items())+f". The fixed split contains {split['train']} training, {split['validation']} validation and {split['test']} test patients. No simulated patient measurements are used.")
    heading(doc,'Data, labels and modality alignment',page=True)
    paragraph(doc,'MiND (OpenNeuro ds007857) supplies original CN and MCI diagnostic groups from the source neuropsychological assessment, structural MRI and recorded Montreal Cognitive Assessment (MoCA) scores. One ses-placebo structural scan is selected per participant and joined to the baseline participant record by source ID. The source does not provide the exact assessment-to-MRI interval; same-day alignment is not claimed. Repeated scans are not treated as independent patients.')
    paragraph(doc,'OASIS-1 supplies structural MRI and clinical data linked by the original MRI session ID. The original study factsheet explicitly states that all participants with CDR greater than zero were clinically diagnosed with probable Alzheimer’s disease. Those documented diagnoses define AD here; nondemented participants with CDR zero define controls. CDR is never converted into an MCI label and never supplied to a classifier. MMSE is the recorded cognitive assessment in this cohort.')
    counts={}
    for r in patients:counts[(r['cohort'],r['label'],r['split'])]=counts.get((r['cohort'],r['label'],r['split']),0)+1
    table(doc,['Cohort / class','Train','Validation','Test'],[[f'{cohort} / {label}']+[counts.get((cohort,label,s),0) for s in ['train','validation','test']] for cohort,label in sorted({(r['cohort'],r['label']) for r in patients})],[3.4,1,1,1])
    paragraph(doc,'MRI files are downloaded from the original public repositories. OASIS Analyze volumes are converted into canonical NIfTI without generating pixels. MRI file hashes and normalized-pixel hashes are checked for duplicates across patient IDs. The manifest preserves the source ID, selected session, source URL, cognitive instrument, label evidence and original-file hash. Selected patients are older adults with available original imaging and a real cognitive score; selection is performed before model outcomes are inspected.')
    paragraph(doc,'Clinical text is a deterministic rendering of actual recorded age, sex and MMSE or MoCA. It is assessment-derived text, not a clinician-written narrative. Missing measurements are not invented. Diagnosis, CDR, patient IDs, cohort names, filenames and paths are excluded from model text. MMSE and MoCA retain their distinct names and scales; they are not converted into one another. Instrument identity can nevertheless reveal source, which is tested separately.')
    paragraph(doc,'The two modalities remain aligned within each patient. Combining cohorts does not mean combining one person’s scan with another person’s clinical record. Source-level and timing limitations remain explicit in the manifest and in this report.')
    heading(doc,'Architecture and experimental protocol',page=True)
    paragraph(doc,'MRI branch: each volume is represented by up to 12 central, uniformly sampled slices. Each slice is normalized using its first and 99th intensity percentiles, repeated into three color channels, and passed through frozen ImageNet-pretrained ResNet18 and ViT-B/16 encoders. Slice-wise mean and standard deviation pooling produces 1,024 CNN and 1,536 ViT values, concatenated into 2,560 MRI features. These are generic pretrained image encoders, not MRI-specialized networks trained end to end on this small cohort.')
    paragraph(doc,'Text branch: a TF-IDF vocabulary of unigrams and bigrams is fitted only on training patients. MRI standardization, dimensionality reduction and subsequent component scaling are also fitted only on training patients. MRI PCA retains at most eight components. No test patients contribute to vocabulary fitting, preprocessing, early stopping or model selection.')
    paragraph(doc,'The neural MRI-only, text-only and fused models are trained separately. Each active branch projects its feature vector into 32 units with layer normalization, ReLU and dropout 0.4. Fusion concatenates the two feature vectors and applies a 16-unit hidden layer followed by a three-class softmax. AdamW uses learning rate 0.001, weight decay 0.05 and batches of 16. Training runs for at most 300 epochs with patience 40 on validation cross-entropy. Training-derived class weights and gradient clipping are used. Logistic regression provides additional modality and fusion baselines.')
    paragraph(doc,'The split is at patient level and stratified by class and source where available. All modalities and all slices for a patient remain in one partition. Every evaluated classifier uses the identical test patients. Validation macro F1, followed by validation log loss, selects the strongest unimodal comparator. Fusion is additionally trained with seeds 43 and 44 on the same split; these repeats measure initialization sensitivity, not independent cross-validation.')
    paragraph(doc,'Reported metrics are accuracy, balanced accuracy, macro precision/recall/F1, one-versus-rest macro ROC AUC, per-class scores and confusion matrices. Wilson intervals describe accuracy uncertainty. A paired stratified patient bootstrap compares fusion with the validation-selected unimodal model. These intervals are conditional on this small assembled cohort and do not measure uncertainty from changing institutions or acquisition protocols.')
    figure(doc,'learning_curves.png','Validation histories for the independently trained neural classifiers. Early stopping uses validation loss.')
    heading(doc,'Measured performance on identical test patients',page=True)
    table(doc,['Model','Accuracy','Precision','Recall','F1','AUC'],[[NAMES.get(name,name),pct(m['accuracy'])]+[f"{m[k]:.3f}" for k in ['macro_precision','macro_recall','macro_f1','macro_ovr_auc']] for name,m in metrics.items()],[2.45,.8,.8,.7,.7,.7])
    figure(doc,'confusion_matrices.png','Test confusion matrices. Rows are original diagnostic labels; columns are model predictions.')
    base=evidence['selection']['best_unimodal'];m=metrics['neural_fusion'];delta=m['macro_f1']-metrics[base]['macro_f1'];interval=evidence['paired_comparison']['macro_f1_difference']
    paragraph(doc,f"The validation-selected unimodal comparator is {NAMES.get(base,base)}. Fusion minus comparator test macro F1 is {delta:+.3f}; the paired bootstrap 95% interval is [{interval['low']:+.3f}, {interval['high']:+.3f}]. "+('The interval includes zero, so this experiment does not establish an improvement from fusion.' if interval['low']<=0<=interval['high'] else 'The interval excludes zero on this particular split; source confounding prevents interpreting this as a clinical advantage.'))
    table(doc,['Fusion seed','Accuracy','Macro F1'],[[r['seed'],pct(r['accuracy']),f"{r['macro_f1']:.3f}"] for r in evidence['seed_sensitivity']],[3.2,1.2,1.2])
    heading(doc,'Source confounding and limitations',page=True)
    paragraph(doc,'AD is available only in OASIS-1 and MCI only in MiND. Even with controls in both cohorts, class and source are structurally associated. Scanner, preprocessing, recruitment and MMSE-versus-MoCA differences can encode this association. Explicitly excluding the cohort name from model inputs does not remove those indirect signals. A class-balanced external three-class cohort is needed before making clinical generalization claims.')
    audit=evidence.get('confounding_audit')
    if audit:
        paragraph(doc,'A training-only source/instrument baseline and source-specific test breakdown accompany the main comparisons. Their complete measured outputs are preserved in the experiment evidence; they diagnose shortcuts rather than repair the underlying study design.')
        shortcut=audit['test_metrics']
        table(doc,['Source/instrument only','Accuracy','Macro F1','Macro AUC'],[['No MRI or cognitive score',pct(shortcut['accuracy']),f"{shortcut['macro_f1']:.3f}",f"{shortcut['macro_ovr_auc']:.3f}"]],[3.1,1,1,1.1])
        table(doc,['Model / source','Patients','Accuracy','F1*'],[[NAMES.get(r['model'],r['model'])+' / '+r['cohort'],r['n'],pct(r['accuracy']),f"{r['macro_f1_over_present_labels']:.3f}"] for r in audit['subgroup_metrics'] if r['model'].startswith('neural')],[3.65,.7,.9,.9])
        paragraph(doc,'* Source-specific F1 averages only labels present in that source and is not directly comparable to the three-class macro F1. A source-only baseline uses training class frequencies with fixed Laplace smoothing; it sees neither MRI pixels nor cognitive-score values.')
    paragraph(doc,'Diagnostic boundaries also differ historically: OASIS-1 documents probable AD for CDR greater than zero, including 0.5, while MiND uses its own neuropsychological MCI definitions. Published diagnoses are preserved, but the MCI versus very mild AD boundary is not harmonized across these sources.')
    paragraph(doc,'The MRI-only model correctly classified no CN patients (0 of 4). Its confusion matrix matches the source-only baseline. Fusion correctly classified one of four CN patients. These results show why overall accuracy alone is insufficient and why the dataset-source shortcut is a major limitation.')
    paragraph(doc,'The clinical assessments may overlap the criteria used to assign diagnoses. Text performance therefore measures contemporaneous association, not prediction of future disease. MMSE and MoCA are different instruments and are not interchangeable. No common skull stripping, scanner harmonization or common spatial registration is claimed. MiND’s exact cognitive-assessment date relative to MRI is unavailable. Small sample size, convenience selection and one split further restrict precision.')
    paragraph(doc,'The required scientific question is whether fusion improves performance. The numerical answer is determined by the held-out comparison above. A higher score alone cannot establish that MRI and clinical information add disease-specific value when cohort shortcuts are available. This work must be interpreted as an exploratory implementation with documented design limitations, not a diagnostic tool.')
    heading(doc,'Reproduction, evidence and references',page=True)
    paragraph(doc,'The package includes the acquisition and preparation scripts, source provenance, paired manifest, feature extraction and training code, identical patient split, fitted classifiers, saved probabilities, measured metrics and this Word report. The saved real feature cache supports classifier replay without redownloading raw MRI. Fresh feature extraction requires the source images and pretrained encoder weights. The Google Colab notebook runs the same training and evaluation workflow; the measurements in this report were produced by actual Google Colab acquisition, feature extraction, training and evaluation. Exported checkpoints were also replayed independently locally.')
    paragraph(doc,'Run scripts/acquire_exploratory.py, scripts/prepare_exploratory.py, alzheimer.features, alzheimer.train with seeds 42/43/44, alzheimer.evaluate and scripts/verify_results.py in that order. Source hashes and checks are retained. Verification restores saved models and recomputes predictions and metrics. Passing software checks verifies this implementation and its recorded outputs; it does not resolve clinical confounding.')
    paragraph(doc,'Runtime: '+json.dumps({k:config.get(k) for k in ['python','torch','numpy','sklearn']})+'. Feature extraction device: '+str(data.get('device'))+'.')
    for ref in [
        '[1] MiND public dataset, OpenNeuro ds007857. https://openneuro.org/datasets/ds007857 . Clinical dictionary and participant records: https://github.com/OpenNeuroDatasets/ds007857 . CC0 license is recorded in dataset_description.json.',
        '[2] Marcus et al. Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle aged, nondemented, and demented older adults. Journal of Cognitive Neuroscience, 2007. Original OASIS-1 factsheet and download records are included in source metadata.',
        '[3] Official OASIS-1 factsheet: https://bpb-us-w2.wpmucdn.com/sites.wustl.edu/dist/6/4383/files/2024/03/oasis_cross-sectional_facts-bcc7a002dfb104f4.pdf . Original MRI archive: https://download.nrg.wustl.edu/data/ .',
        '[4] He et al. Deep Residual Learning for Image Recognition. CVPR 2016. https://arxiv.org/abs/1512.03385 .',
        '[5] Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021. https://arxiv.org/abs/2010.11929 .']:
        paragraph(doc,ref)
    out=ROOT/'docs/Ahmed_Barakat_Karim_Wael_Alzheimer_Report.docx';out.parent.mkdir(exist_ok=True);doc.save(out);print(out)

if __name__=='__main__':main()
