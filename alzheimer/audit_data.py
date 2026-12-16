"""Aggregate real cohort description, preserving distinct cognitive instruments."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load_manifest

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',default=str(ROOT/'data/exploratory/paired_manifest.json'));args=parser.parse_args()
    records=load_manifest(args.manifest)
    frame=pd.DataFrame([dict(label=r['label'],cohort=r['cohort'],**r['clinical']) for r in records])
    rows=[]
    for (cohort,label),group in frame.groupby(['cohort','label']):
        item=dict(cohort=cohort,label=label,n=len(group),female=int((group.sex=='female').sum()),male=int((group.sex=='male').sum()))
        for field in ['age_years','mmse','moca']:
            values=group[field].dropna() if field in group else pd.Series(dtype=float)
            item[field]=dict(observed=len(values),mean=float(values.mean()) if len(values) else None,
                std=float(values.std(ddof=1)) if len(values)>1 else None,
                min=float(values.min()) if len(values) else None,max=float(values.max()) if len(values) else None)
        rows.append(item)
    evidence=dict(patients=len(records),unique_patient_ids=len({r['patient_id'] for r in records}),
        missing_cognitive_records=sum(not any(r['clinical'].get(k) is not None for k in ['mmse','moca','adas_cog']) for r in records),
        source_class_descriptives=rows,
        age_selection='Age60orolder with recorded score; convenience selection ordered by originalID',
        cognitive_measurement='Actual MMSE and MoCA retained separately; no numeric crosswalk or invented narrative',
        label_provenance='MiND original neuropsychological group CN/MCI; OASIS original study documents probableAD for allCDR>0; noCDR input or inventedMCI',
        temporal_pairing='OASIS MRI-sessionID join; MiND baseline participant record plus ses-placeboMRI, exact interval unavailable')
    folder=ROOT/'data/processed';folder.mkdir(exist_ok=True)
    (folder/'cohort_description.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
