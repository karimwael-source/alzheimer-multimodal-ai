"""Same-patient test evaluation from frozen saved probabilities."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import CLASSES
from .metrics import summarize,paired_bootstrap

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':12,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})


def main():
    folder=ROOT/'results/seed_42'
    if not (folder/'selection.json').exists():raise SystemExit('No real fitted experiment exists; no metrics can be generated.')
    selection=json.loads((folder/'selection.json').read_text());config=json.loads((folder/'config.json').read_text())
    data=np.load(ROOT/'data/processed/features.npz',allow_pickle=False);test=data['split']=='test';expected_ids=data['ids'][test];y=data['labels'][test]
    rows=[];details={};predictions={};figures=folder/'figures';figures.mkdir(exist_ok=True)
    for path in sorted(folder.glob('*_predictions.csv')):
        frame=pd.read_csv(path);frame=frame[frame.split=='test']
        if not np.array_equal(frame.patient_id.to_numpy(str),expected_ids):raise AssertionError('Unequal patient test cohort')
        if not np.array_equal(frame.label,y):raise AssertionError('Test labels changed')
        name=path.name.removesuffix('_predictions.csv');p=frame[['p_'+c for c in CLASSES]].to_numpy();m=summarize(y,p)
        predictions[name]=p;details[name]=m;rows.append(dict(model=name,**{k:v for k,v in m.items() if k not in ['confusion_matrix','per_class']}))
    metrics=pd.DataFrame(rows);metrics.to_csv(folder/'metrics.csv',index=False)
    (folder/'detailed_metrics.json').write_text(json.dumps(details,indent=2))
    paired=paired_bootstrap(y,predictions['neural_fusion'],predictions[selection['best_unimodal']])
    paired.update(fusion='neural_fusion',baseline=selection['best_unimodal'],method='Paired stratified patient bootstrap; conditional on one fitted split; small samples may produce degenerate intervals.')
    (folder/'paired_comparison.json').write_text(json.dumps(paired,indent=2))
    f,ax=plt.subplots(figsize=(9,5));plot=metrics.sort_values('macro_f1');ax.barh(plot.model,plot.macro_f1,color=['#df8a31' if n=='neural_fusion' else '#237e8d' for n in plot.model])
    ax.set(xlim=(0,1.02),xlabel='Held-out patient macro F1',title=f'Identical {len(y)}-patient test cohort');f.tight_layout();f.savefig(figures/'model_comparison.png');plt.close(f)
    f,axes=plt.subplots(1,3,figsize=(12,4))
    for name,ax in zip(['neural_mri','neural_text','neural_fusion'],axes):
        cm=np.array(details[name]['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(cm.max(),1))
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,title=name,xlabel='Predicted',ylabel='True')
    f.tight_layout();f.savefig(figures/'confusion_matrices.png');plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ['neural_mri','neural_text','neural_fusion']:
        h=pd.read_csv(folder/f'{name}_history.csv');axes[0].plot(h.epoch,h.validation_loss,label=name);axes[1].plot(h.epoch,h.validation_macro_f1,label=name)
    axes[0].set(xlabel='Epoch',ylabel='Validation cross-entropy');axes[1].set(xlabel='Epoch',ylabel='Validation macro F1');axes[1].legend(fontsize=9)
    f.tight_layout();f.savefig(figures/'learning_curves.png');plt.close(f)
    seeds=[]
    for seed in [42,43,44]:
        path=ROOT/f'results/seed_{seed}/neural_fusion_predictions.csv'
        if path.exists():
            d=pd.read_csv(path);d=d[d.split=='test']
            if not np.array_equal(d.patient_id.to_numpy(str),expected_ids):raise AssertionError('Different test patients in seed repeat')
            m=summarize(y,d[['p_'+c for c in CLASSES]].to_numpy());seeds.append(dict(seed=seed,accuracy=m['accuracy'],macro_f1=m['macro_f1']))
    pd.DataFrame(seeds).to_csv(folder/'seed_sensitivity.csv',index=False)
    evidence=dict(author={'name':'Ahmed Barakat','student_id':'202200168'},status='ACTUAL_MEASURED_RESULTS',
        authors=[dict(name='Ahmed Barakat',student_id='202200168'),dict(name='Karim Wael',student_id='202202212')],
        data=json.loads((ROOT/'data/processed/extraction.json').read_text()),config=config,selection=selection,metrics=details,
        paired_comparison=paired,seed_sensitivity=seeds,
        limitations=['Cognitive scores may overlap diagnostic criteria; this is contemporaneous classification, not prospective diagnosis.',
                    'Structured-record text is not a clinician narrative.',
                    'Patient-level split prevents slice leakage; cohort/site/scanner confounding may remain.',
                    'ImageNet-pretrained CNN/ViT are frozen and are not specialized MRI encoders.',
                    'One split and a small cohort limit generalizability; seed repetitions measure optimization sensitivity only.',
                    'No clinical deployment claim; no calibration or prospective external validation.'])
    from .confounding import main as audit_confounding
    audit_confounding()
    evidence['confounding_audit']=json.loads((folder/'confounding_audit.json').read_text())
    evidence['limitations'][:0]=['EXPLORATORY MULTI-COHORT DEMONSTRATION: source is confounded with diagnosis; results do not establish clinical diagnostic generalization.',
        'AD is only in OASIS1 and MCI only in MiND. MMSE versus MoCA identifies source; instruments were not equated or converted.',
        'MiND clinical baseline date interval relative to structural MRI is unavailable.']
    (folder/'report_evidence.json').write_text(json.dumps(evidence,indent=2))
    print(metrics[['model','n','accuracy','macro_f1']].to_string(index=False))


if __name__=='__main__':main()
