"""Create a transparent cross-cohort manifest from original recorded diagnoses."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from alzheimer.data import validate_records
DATA=ROOT/'data/exploratory';META=DATA/'metadata'

def main():
    oasis=pd.read_csv(META/'oasis_cross-sectional.csv')
    available={p.parent.name:p for p in (DATA/'oasis').glob('*/*.img') if p.with_suffix('.hdr').is_file()}
    oasis=oasis[oasis.ID.isin(available)&oasis.MMSE.notna()&(oasis.Age>=60)]
    ad=oasis[oasis.CDR>0].sort_values('ID');cn=oasis[oasis.CDR==0].sort_values('ID')
    # Diagnosis mapping follows the original OASIS study: all CDR>0 participants
    # had probable AD. CDR is excluded from model inputs; no CDR-based MCI label.
    n=min(24,len(ad));n_cn_oasis=n//2
    if n<20:raise SystemExit(f'Only {n} original AD images ready; wait for at least20')
    if len(cn)<n_cn_oasis:raise SystemExit('Insufficient older OASIS controls')
    mind=pd.read_csv(META/'mind_participants.tsv',sep='\t')
    for col in ['age','moca']:mind[col]=pd.to_numeric(mind[col],errors='coerce')
    downloads=json.loads((META/'mind_downloads.json').read_text());lookup={r['patient_id']:r for r in downloads}
    mind=mind[mind.participant_id.isin(lookup)&mind.moca.notna()&(mind.age>=60)]
    chosen=[('CN',mind[mind.group=='CN'].sort_values('participant_id').head(n-n_cn_oasis)),
            ('MCI',mind[mind.group=='MCI'].sort_values('participant_id').head(n))]
    if len(chosen[0][1])!=n-n_cn_oasis or len(chosen[1][1])!=n:raise SystemExit('MiND downloads insufficient')
    records=[];dest=DATA/'paired_mri';dest.mkdir(exist_ok=True)
    for label,frame in [('AD',ad.head(n)),('CN',cn.head(n_cn_oasis))]:
        for _,r in frame.iterrows():
            source=available[r.ID];pid='OASIS1_'+r.ID.split('_MR')[0];visit='MR1'
            # Convert the original documented Analyze image to canonical NIfTI;
            # no learned processing, diagnostic masks or generated pixels.
            image=nib.as_closest_canonical(nib.load(source));target=dest/(r.ID+'.nii.gz')
            pixels=image.get_fdata(dtype=np.float32)
            if pixels.ndim==4 and pixels.shape[3]==1:pixels=pixels[:,:,:,0]
            if pixels.ndim!=3:raise ValueError('Original OASIS image is not a single3Dvolume')
            nib.save(nib.Nifti1Image(pixels,image.affine),target)
            clinical=dict(age_years=float(r.Age),sex='male' if r['M/F']=='M' else 'female',mmse=float(r.MMSE))
            provenance=dict(dataset_url='https://sites.wustl.edu/oasisbrains/home/oasis-1/',
                original_mri_url='https://download.nrg.wustl.edu/data/',original_session_id=r.ID,
                clinical_source='metadata/oasis_cross-sectional.csv',clinical_source_note='Original table mirrored because source website unavailable; original study factsheet independently verified',
                diagnosis_evidence='Original OASIS1 factsheet: all participants with CDR>0 diagnosed probableAD; CDR0 nondemented. CDR excluded as input.',
                pairing_evidence='Original clinical table ID equals original MRI session directory ID',
                mri_patient_id=pid,clinical_patient_id=pid,mri_visit_id=visit,clinical_visit_id=visit,
                cognitive_instrument='MMSE',cohort='OASIS1',source_mri_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                license='OASIS1 noncommercial academic research; original factsheet permits distribution of anonymized data; cite Marcus etal2007')
            records.append(dict(patient_id=pid,visit_id=visit,label=label,cohort='OASIS1',clinical=clinical,
                mri_paths=[str(target.relative_to(DATA)).replace('\\','/')],provenance=provenance))
    for label,frame in chosen:
        for _,r in frame.iterrows():
            pid='MiND_'+r.participant_id;visit='baseline_participant_record_with_ses-placebo_MRI';item=lookup[r.participant_id]
            provenance=dict(dataset_url='https://openneuro.org/datasets/ds007857/versions/1.0.3',
                original_patient_id=r.participant_id,original_mri_url='https://s3.amazonaws.com/openneuro.org/ds007857/'+item['source_path'],
                clinical_source='metadata/mind_participants.tsv',cognitive_instrument='MoCA',cohort='MiND',license='CC0',
                diagnosis_evidence='participants.json group: cognitive status diagnostic group from neuropsychological evaluation',
                pairing_evidence='Same participantID; one ses-placebo structural MRI plus recorded baseline MoCA. Exact assessment-to-MRI interval is not supplied by source.',
                temporal_pairing_limitation='Baseline participant-level association; exact assessment date unavailable, not claimed same-day',
                mri_patient_id=pid,clinical_patient_id=pid,mri_visit_id=visit,clinical_visit_id=visit,
                source_mri_sha256=item['sha256'])
            records.append(dict(patient_id=pid,visit_id=visit,label=label,cohort='MiND',
                clinical=dict(age_years=float(r.age),sex='male' if r.sex=='M' else 'female',moca=float(r.moca)),
                mri_paths=[item['local_path'].replace('\\','/')],provenance=provenance))
    records.sort(key=lambda r:r['patient_id']);counts=validate_records(records,DATA)
    document=dict(status='REAL_EXPLORATORY_MULTI_COHORT',selection='First available original IDs from OASIS official discs1–3 and MiND older adults; no scores or outcomes used to optimize selection',
        class_counts=counts,cohort_class_counts=pd.crosstab([r['cohort'] for r in records],[r['label'] for r in records]).to_dict(),
        limitations=['AD appears only in OASIS1 and MCI only in MiND; source and diagnosis are confounded despite CN in both sources.',
        'MMSE and MoCA are different instruments; retained as separately named recorded scores, never converted or equated.',
        'MRI protocols/preprocessing differ between cohorts; no claim of clinical generalization.',
        'MiND assessment-to-MRI interval is unavailable; baseline participant pairing only.'],records=records)
    (DATA/'paired_manifest.json').write_text(json.dumps(document,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in document.items() if k!='records'},indent=2))

if __name__=='__main__':main()
