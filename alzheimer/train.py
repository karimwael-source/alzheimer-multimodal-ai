"""Train MRI-only, clinical-text-only and fused models without test selection."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(key,'4')
import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.linear_model import LogisticRegression
from .data import CLASSES,assert_patient_split,clinical_text
from .learning import MultimodalNet,fit_preprocessing,transform_preprocessing
from .metrics import summarize

ROOT=Path(__file__).resolve().parents[1]
BRANCHES={'neural_mri':(0,),'neural_text':(1,),'neural_fusion':(0,1)}


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)


def fit_network(arrays,y,train,validation,branches,seed):
    set_seed(seed);model=MultimodalNet([a.shape[1] for a in arrays],branches)
    x=[torch.from_numpy(a) for a in arrays];target=torch.from_numpy(y).long()
    weights=len(train)/(3*np.bincount(y[train],minlength=3))
    lossfn=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    history=[];best=float('inf');state=None;stale=0;best_epoch=0
    for epoch in range(1,301):
        model.train();losses=[]
        order=np.random.permutation(train)
        for start in range(0,len(order),16):
            ix=order[start:start+16];opt.zero_grad();loss=lossfn(model([a[ix] for a in x]),target[ix]);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            logits=model([a[validation] for a in x]);val_loss=float(torch.nn.functional.cross_entropy(logits,target[validation]))
            p=logits.softmax(1).numpy()
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=val_loss,validation_macro_f1=summarize(y[validation],p)['macro_f1']))
        if val_loss<best-1e-5:best=val_loss;state=copy.deepcopy(model.state_dict());stale=0;best_epoch=epoch
        else:stale+=1
        if stale>=40:break
    model.load_state_dict(state);model.eval()
    with torch.no_grad():prob=model(x).softmax(1).numpy()
    return model,prob,history,best_epoch


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
    set_seed(args.seed)
    path=ROOT/'data/processed/features.npz'
    if not path.exists():raise SystemExit('No genuine paired MRI/clinical feature cache. Supply approved real data and run alzheimer.features first.')
    data=np.load(path,allow_pickle=False);patients=json.loads((ROOT/'data/processed/patients.json').read_text())
    ids=data['ids'];y=data['labels'];split=data['split'];x=data['images'];assert_patient_split(ids,y,split)
    if [r['patient_id'] for r in patients]!=ids.tolist():raise AssertionError('Patient ordering mismatch')
    if [CLASSES.index(r['label']) for r in patients]!=y.tolist():raise AssertionError('Label ordering mismatch')
    train=np.flatnonzero(split=='train');validation=np.flatnonzero(split=='validation');text=[r['text'] for r in patients]
    out=ROOT/f'results/seed_{args.seed}';models=ROOT/f'models/seed_{args.seed}';out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True)
    prep=fit_preprocessing(x,text,train);joblib.dump(prep,models/'preprocessing.joblib')
    arrays=transform_preprocessing(prep,x,text);selection={};started=time.time()
    config=dict(author='Ahmed Barakat',student_id='202200168',classes=CLASSES,seed=args.seed,split_seed=42,
                authors=[dict(name='Ahmed Barakat',student_id='202200168'),dict(name='Karim Wael',student_id='202202212')],
                task='Original CN/MCI/AD patient diagnosis classification using MRI and real clinical/cognitive assessment text',
                python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                feature_dimensions=[a.shape[1] for a in arrays],raw_mri_dimensions=x.shape[1],pca='Training-only standardized PCA up to8components, then training-only component scaling',
                learning_rate=.001,weight_decay=.05,dropout=.4,max_epochs=300,patience=40,batch_size=16,projector_width=32,head_width=16,
                cnn_frozen=True,vit_frozen=True,stopping='Minimum validation cross-entropy',selection='Validation macroF1 then validation logloss, never test',
                clinical_text_origin='Deterministic rendering of actual structured records, not clinician narrative',
                clinical_score_overlap='Cognitive scores can overlap diagnosis criteria; sensitivity analysis excludes them where other records exist')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    logistic={'logistic_mri':(0,),'logistic_text':(1,),'logistic_fusion':(0,1)} if args.seed==42 else {}
    specifications={**logistic,**(BRANCHES if args.seed==42 else {'neural_fusion':(0,1)})}
    for name,branches in specifications.items():
        if name.startswith('logistic'):
            inputs=np.concatenate([arrays[i] for i in branches],axis=1)
            model=LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=args.seed)
            model.fit(inputs[train],y[train]);prob=model.predict_proba(inputs)
            joblib.dump(dict(model=model,branches=branches),models/f'{name}.joblib');extra={}
        else:
            model,prob,history,best_epoch=fit_network(arrays,y,train,validation,branches,args.seed)
            torch.save(dict(state_dict=model.state_dict(),dimensions=[a.shape[1] for a in arrays],branches=branches),models/f'{name}.pt')
            pd.DataFrame(history).to_csv(out/f'{name}_history.csv',index=False)
            extra=dict(best_epoch=best_epoch,parameters=sum(p.numel() for p in model.parameters()))
        m=summarize(y[validation],prob[validation]);selection[name]=dict(validation_macro_f1=m['macro_f1'],validation_log_loss=m['log_loss'],validation_accuracy=m['accuracy'],**extra)
        frame=pd.DataFrame(dict(patient_id=ids,label=y,split=split,predicted_label=prob.argmax(1)))
        for i,c in enumerate(CLASSES):frame['p_'+c]=prob[:,i]
        frame.to_csv(out/f'{name}_predictions.csv',index=False)
        print(name,selection[name],flush=True)
    uni=[n for n in selection if n in ['neural_mri','neural_text','logistic_mri','logistic_text']]
    key=lambda n:(selection[n]['validation_macro_f1'],-selection[n]['validation_log_loss'])
    (out/'selection.json').write_text(json.dumps(dict(models=selection,best_unimodal=max(uni,key=key) if uni else None,
         selected_model=max(selection,key=key),fusion_model='neural_fusion',seconds=time.time()-started),indent=2))


if __name__=='__main__':main()
