"""Independently join source records, inspect fitted transforms and replay one MRI."""
import sys
# These optional, inherited local packages are not required by this audit.
for optional in ['pyarrow','numexpr','bottleneck']:sys.modules[optional]=None
import json,zipfile,platform,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import sklearn,joblib,torch
from sklearn.feature_extraction.text import TfidfVectorizer
from alzheimer.data import clinical_text
from alzheimer.infer import image_features
from alzheimer.predict import predict

def main():
    out=ROOT/'results/seed_42';out.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/'data/colab_results.zip') as archive:
        names=[n for n in archive.namelist() if n.endswith('results/seed_42/verification.json')]
        assert len(names)==1
        original=archive.read(names[0])
    (out/'verification_colab.json').write_bytes(original)
    try:
        runpy.run_path(str(ROOT/'scripts/verify_results.py'),run_name='__main__')
        replay=json.loads((out/'verification.json').read_text())
        replay['environment']=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__)
        (out/'verification_local.json').write_text(json.dumps(replay,indent=2))
    finally:
        (out/'verification.json').write_bytes(original)
    records=json.loads((ROOT/'data/exploratory/paired_manifest.json').read_text())['records']
    patients=json.loads((ROOT/'data/processed/patients.json').read_text())
    mind=pd.read_csv(ROOT/'data/exploratory/metadata/mind_participants.tsv',sep='\t').set_index('participant_id')
    oasis=pd.read_csv(ROOT/'data/exploratory/metadata/oasis_cross-sectional.csv').set_index('ID')
    for r in records:
        c=r['clinical'];p=r['provenance']
        if r['cohort']=='MiND':
            s=mind.loc[p['original_patient_id']]
            assert r['label']==s.group and c['moca']==float(s.moca) and c['age_years']==float(s.age)
            assert c['sex']=={'M':'male','F':'female'}[s.sex]
        else:
            s=oasis.loc[p['original_session_id']]
            assert r['label']==('AD' if float(s.CDR)>0 else 'CN')
            assert c['mmse']==float(s.MMSE) and c['age_years']==float(s.Age)
            assert c['sex']=={'M':'male','F':'female'}[s['M/F']]
    assert len(set(r['patient_id'] for r in records))==72
    z=np.load(ROOT/'data/processed/features.npz',allow_pickle=False)
    train=np.flatnonzero(z['split']=='train');prep=joblib.load(ROOT/'models/seed_42/preprocessing.joblib')
    assert int(prep['scaler'].n_samples_seen_)==44
    np.testing.assert_allclose(prep['scaler'].mean_,z['images'][train].astype(np.float64).mean(0),atol=1e-12)
    assert prep['pca'].n_samples_==44 and int(prep['component_scaler'].n_samples_seen_)==44
    texts=[p['text'] for p in patients]
    vectorizer=TfidfVectorizer(**prep['tfidf'].get_params()).fit([texts[i] for i in train])
    assert vectorizer.vocabulary_==prep['tfidf'].vocabulary_
    np.testing.assert_allclose(vectorizer.idf_,prep['tfidf'].idf_,atol=1e-12)
    for p in patients:assert p['text']==clinical_text(p['clinical'])
    counts={}
    for partition in ['train','validation','test']:
        rows=[p for p in patients if p['split']==partition]
        assert {p['cohort'] for p in rows if p['label']=='CN'}=={'MiND','OASIS1'}
        counts[partition]={c:sum(p['label']==c for p in rows) for c in ['CN','MCI','AD']}
    proof=dict(status='PASS',source_records_joined=72,clinical_scores_and_original_labels_verified=True,
        train_only_preprocessing_verified=True,split_counts=counts,local_checkpoint_checks=replay['model_checks'],
        environment=replay['environment'],limitations=['MiND exact assessment date unavailable.','Original OASIS probable AD mapping is not a harmonized modern diagnostic rule.','AD and MCI remain source-confounded.'])
    (out/'independent_audit.json').write_text(json.dumps(proof,indent=2))
    print('SOURCE_AND_PREPROCESSING_AUDIT_PASS',flush=True)
    i=next(i for i,p in enumerate(patients) if p['cohort']=='MiND' and p['split']=='test')
    row=next(r for r in records if r['patient_id']==patients[i]['patient_id'])
    paths=[str(ROOT/'data/exploratory'/p) for p in row['mri_paths']]
    fresh=image_features(paths,'cuda' if torch.cuda.is_available() else 'cpu')
    cached=z['images'][i:i+1];delta=float(np.max(np.abs(fresh-cached)))
    np.testing.assert_allclose(fresh,cached,rtol=1e-3,atol=1e-3)
    p1=predict(ROOT/'models/seed_42','neural_fusion',fresh,[texts[i]])
    p2=predict(ROOT/'models/seed_42','neural_fusion',cached,[texts[i]])
    difference=float(np.max(np.abs(p1-p2)));assert difference<1e-4
    proof['fresh_mri_replay']=dict(patient_id=row['patient_id'],partition='test',device='cuda' if torch.cuda.is_available() else 'cpu',
        feature_max_absolute_difference=delta,probability_max_absolute_difference=difference,
        predicted_class=['CN','MCI','AD'][int(p1.argmax())],probabilities=p1.tolist(),
        interpretation='Reproducibility check on one existing held-out participant; not additional generalization evidence.')
    (out/'independent_audit.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))

if __name__=='__main__':main()
