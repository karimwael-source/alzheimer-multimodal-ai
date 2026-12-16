"""Strict patient/visit alignment and clinical-field contracts."""
import json
from pathlib import Path
import numpy as np

CLASSES=['CN','MCI','AD']
ASSESSMENTS={'mmse','moca','adas_cog'}
LABELS={'sex':'Recorded sex','weight_kg':'Recorded weight','age_years':'Recorded age',
        'education_years':'Recorded education','mmse':'Mini Mental State Examination score',
        'moca':'Montreal Cognitive Assessment score','adas_cog':'ADAS cognitive score'}
SUFFIXES={'weight_kg':'kilograms','age_years':'years','education_years':'years'}


def clinical_text(fields, omit_cognitive=False):
    unexpected=set(fields)-set(LABELS)
    if unexpected:
        raise ValueError('Unapproved clinical fields; diagnosis, IDs, notes and label proxies are forbidden')
    parts=[]
    for key in LABELS:
        value=fields.get(key)
        if value is None or (omit_cognitive and key in ASSESSMENTS): continue
        if key=='sex':
            if str(value).lower() not in ['male','female','other','unknown']:
                raise ValueError('Invalid recorded sex category')
            value=str(value).lower()
        else:
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
                raise ValueError('Clinical measurements must be finite numeric values')
            if key in ['mmse','moca'] and not 0<=value<=30: raise ValueError('Cognitive score outside valid range')
            if key=='adas_cog' and not 0<=value<=85: raise ValueError('ADAS score outside supported range')
            if key in ['weight_kg','age_years'] and value<=0: raise ValueError('Invalid nonpositive demographic measurement')
            if key=='education_years' and value<0: raise ValueError('Education years cannot be negative')
            value=f'{value:g}'
        parts.append(' '.join([LABELS[key],str(value),SUFFIXES.get(key,'')]).strip()+'.')
    if not parts: raise ValueError('No actual usable clinical fields')
    return ' '.join(parts)


def validate_records(records, root=None, check_files=True):
    if not records: raise ValueError('No aligned patient records supplied')
    patients=set();counts={c:0 for c in CLASSES}
    for row in records:
        required={'patient_id','visit_id','label','mri_paths','clinical','provenance'}
        if not required.issubset(row): raise ValueError('Manifest lacks required alignment/provenance fields')
        if row['patient_id'] in patients: raise ValueError('Duplicate patient: select one paired visit per participant')
        patients.add(row['patient_id'])
        if row['label'] not in CLASSES: raise ValueError('Labels must be original CN, MCI or AD diagnoses')
        counts[row['label']]+=1
        if not row['visit_id'] or not row['provenance']: raise ValueError('Missing visit or source evidence')
        provenance=row['provenance']
        if not provenance.get('dataset_url'): raise ValueError('Missing dataset provenance URL')
        if (provenance.get('mri_patient_id')!=row['patient_id'] or provenance.get('clinical_patient_id')!=row['patient_id']
                or provenance.get('mri_visit_id')!=row['visit_id'] or provenance.get('clinical_visit_id')!=row['visit_id']):
            raise ValueError('MRI and clinical patient/visit pairing mismatch or missing pairing evidence')
        if not isinstance(row['clinical'],dict): raise ValueError('Clinical fields must be a dictionary')
        if not any(row['clinical'].get(k) is not None for k in ASSESSMENTS):
            raise ValueError('A demographic-only branch does not meet the requested clinical/cognitive task')
        clinical_text(row['clinical'])
        if not row['mri_paths']: raise ValueError('MRI missing for a clinical record')
        if check_files:
            for name in row['mri_paths']:
                path=Path(name)
                if not path.is_absolute(): path=Path(root or '.')/path
                if not path.is_file(): raise FileNotFoundError('A referenced MRI file is missing')
    if min(counts.values())<4:
        raise ValueError('At least four independent patients per original class are required for this demonstration split')
    return counts


def patient_split(y,seed=42,cohorts=None):
    """Per-class split guarantees at least one validation/test participant per class."""
    y=np.asarray(y);rng=np.random.default_rng(seed);split=np.full(len(y),'',dtype='<U10')
    strata=y if cohorts is None else np.array([f'{label}_{cohort}' for label,cohort in zip(y,cohorts)])
    for c in np.unique(strata):
        ix=np.flatnonzero(strata==c)
        if len(ix)<4: raise ValueError('Insufficient independent patients in a class')
        ix=rng.permutation(ix);n_test=max(1,int(round(len(ix)*.2)));n_val=max(1,int(round(len(ix)*.2)))
        if len(ix)-n_test-n_val<2: raise ValueError('Insufficient training patients')
        split[ix[:n_test]]='test';split[ix[n_test:n_test+n_val]]='validation';split[ix[n_test+n_val:]]='train'
    return split


def load_manifest(path,root=None):
    payload=json.loads(Path(path).read_text(encoding='utf-8'))
    records=payload['records'] if isinstance(payload,dict) else payload
    validate_records(records,root=root or Path(path).parent)
    return records


def assert_patient_split(ids, labels, split):
    if len(set(ids))!=len(ids): raise AssertionError('Patient repeated in experimental rows')
    if set(split)!= {'train','validation','test'}: raise AssertionError('Missing partition')
    for s in set(split):
        if set(np.asarray(labels)[np.asarray(split)==s])!={0,1,2}: raise AssertionError('Class missing in a partition')
