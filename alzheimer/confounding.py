"""Measure source shortcuts without mistaking them for disease biology."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from .data import CLASSES
from .metrics import summarize

ROOT=Path(__file__).resolve().parents[1]

def main():
    cache=np.load(ROOT/'data/processed/features.npz',allow_pickle=False)
    y=cache['labels'];cohort=cache['cohorts'];split=cache['split'];train=split=='train';test=split=='test'
    probabilities=np.zeros((len(y),3));rules={}
    for source in sorted(set(cohort)):
        counts=np.bincount(y[train&(cohort==source)],minlength=3)
        # Laplace smoothing is fixed in advance and uses training labels only.
        distribution=(counts+1)/(counts.sum()+3);probabilities[cohort==source]=distribution
        rules[source]=dict(training_class_counts=counts.tolist(),class_probability=distribution.tolist())
    result=dict(title='Source/instrument-only diagnostic, not an Alzheimer disease model',
        method='Training-only class frequencies conditional on source; Laplace smoothing+1. No MRI or cognitive score is used.',
        instrument_equivalence='In this assembled dataset, MMSE identifies OASIS1 and MoCA identifies MiND; therefore instrument-only and cohort-only predictions coincide.',
        rules=rules,test_metrics=summarize(y[test],probabilities[test]),
        cohort_class_split_counts=pd.crosstab([cohort,split],y).to_dict(),
        limitation='AD exists only in OASIS1 and MCI only in MiND. Random patient splitting preserves this shortcut. It cannot establish cross-cohort clinical generalization.')
    rows=[];folder=ROOT/'results/seed_42'
    for path in folder.glob('*_predictions.csv'):
        frame=pd.read_csv(path)
        if frame.patient_id.tolist()!=cache['ids'].tolist():raise AssertionError('Patient ordering changed')
        predicted=frame[['p_'+c for c in CLASSES]].to_numpy().argmax(1)
        for source in sorted(set(cohort)):
            mask=test&(cohort==source);labels=np.unique(y[mask])
            rows.append(dict(model=path.name.removesuffix('_predictions.csv'),cohort=source,n=int(mask.sum()),
                available_labels='/'.join(CLASSES[i] for i in labels),accuracy=float(accuracy_score(y[mask],predicted[mask])),
                macro_f1_over_present_labels=float(f1_score(y[mask],predicted[mask],labels=labels,average='macro',zero_division=0)),
                confusion_matrix=confusion_matrix(y[mask],predicted[mask],labels=[0,1,2]).tolist()))
    # JSON cannot serialize tuple dictionary keys from pandas multi-index tables.
    result['cohort_class_split_counts']=[dict(cohort=s,split=p,counts=np.bincount(y[(cohort==s)&(split==p)],minlength=3).tolist())
        for s in sorted(set(cohort)) for p in ['train','validation','test']]
    result['subgroup_metrics']=rows
    (folder/'confounding_audit.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame([{k:v for k,v in r.items() if k!='confusion_matrix'} for r in rows]).to_csv(folder/'cohort_metrics.csv',index=False)
    print('Cohort/instrument-only test accuracy:',result['test_metrics']['accuracy'])

if __name__=='__main__':main()
