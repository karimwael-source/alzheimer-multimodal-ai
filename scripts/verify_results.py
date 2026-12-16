"""Replay saved classifiers and independently recompute all required test metrics."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,roc_auc_score
from alzheimer.data import CLASSES,assert_patient_split
from alzheimer.predict import predict


def main():
    torch.set_num_threads(4)
    path=ROOT/'data/processed/features.npz'
    if not path.exists():raise SystemExit('No genuine paired experiment is available to verify.')
    z=np.load(path,allow_pickle=False);patients=json.loads((ROOT/'data/processed/patients.json').read_text())
    assert_patient_split(z['ids'],z['labels'],z['split']);assert np.isfinite(z['images']).all()
    assert [r['patient_id'] for r in patients]==z['ids'].tolist()
    owners={};pixels={}
    for row in patients:
        if row['pixel_sha256'] in pixels:assert pixels[row['pixel_sha256']]==row['patient_id'],'Duplicate normalized MRI across patients'
        pixels[row['pixel_sha256']]=row['patient_id']
        for digest in row['mri_hashes']:
            if digest in owners:assert owners[digest]==row['patient_id'],'Duplicate MRI across patients'
            owners[digest]=row['patient_id']
    checks=[];text=[r['text'] for r in patients]
    for seed in [42,43,44]:
        folder=ROOT/f'results/seed_{seed}'
        if not folder.exists():raise AssertionError('A required seed experiment is absent')
        for path in sorted(folder.glob('*_predictions.csv')):
            name=path.name.removesuffix('_predictions.csv');saved=pd.read_csv(path)
            assert np.array_equal(saved.patient_id.to_numpy(str),z['ids']);assert np.array_equal(saved.label,z['labels']);assert np.array_equal(saved.split,z['split'])
            p=predict(ROOT/f'models/seed_{seed}',name,z['images'],text)
            delta=float(np.max(np.abs(p-saved[['p_'+c for c in CLASSES]].to_numpy())))
            assert delta<2e-6;assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6) and (p>=0).all() and (p<=1).all()
            mask=z['split']=='test';y=z['labels'][mask];pred=p[mask].argmax(1)
            metric_p=p[mask].astype(np.float64);metric_p=metric_p/metric_p.sum(axis=1,keepdims=True)
            m=dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro')),
                   macro_precision=float(precision_score(y,pred,average='macro',zero_division=0)),macro_recall=float(recall_score(y,pred,average='macro')),
                   macro_ovr_auc=float(roc_auc_score(y,metric_p,multi_class='ovr')))
            if seed==42:
                reported=pd.read_csv(folder/'metrics.csv').set_index('model').loc[name]
                for key,value in m.items():assert abs(value-reported[key])<2e-6
            checks.append(dict(seed=seed,model=name,max_probability_difference=delta,metrics=m))
    proof=dict(status='PASS',patients=len(patients),model_checks=len(checks),checkpoint_results=checks,
        feature_cache_sha256=hashlib.sha256((ROOT/'data/processed/features.npz').read_bytes()).hexdigest())
    (ROOT/'results/seed_42/verification.json').write_text(json.dumps(proof,indent=2))
    print(json.dumps({k:proof[k] for k in ['status','patients','model_checks']},indent=2))


if __name__=='__main__':main()
