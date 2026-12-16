"""Three-class metrics and paired patient bootstrap, with honest small-N limits."""
import numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,roc_auc_score,log_loss


def summarize(y,p):
    y=np.asarray(y);p=np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or p.shape!=(len(y),3) or not np.isfinite(p).all():raise ValueError('Invalid probability matrix')
    totals=p.sum(axis=1,keepdims=True)
    if (p < -1e-7).any() or (p > 1+1e-7).any() or np.any(np.abs(totals-1)>1e-5):
        raise ValueError('Probabilities are not normalized within float32 serialization tolerance')
    # CSV promotes float32 softmax values to float64. Remove rounding-only row
    # sum drift before sklearn's stricter float64 ROC/log-loss validation.
    p=np.clip(p,0,1);p=p/p.sum(axis=1,keepdims=True);pred=p.argmax(1)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    accuracy=float(accuracy_score(y,pred));n=len(y);z=1.959963984540054
    center=(accuracy+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n,accuracy=accuracy,balanced_accuracy=float(recall.mean()),macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),
                macro_ovr_auc=float(roc_auc_score(y,p,multi_class='ovr',labels=[0,1,2])) if len(np.unique(y))==3 else None,
                log_loss=float(log_loss(y,p,labels=[0,1,2])),accuracy_wilson_low=float(center-half),accuracy_wilson_high=float(center+half),
                confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
                per_class=[dict(label=i,precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])) for i in range(3)])


def paired_bootstrap(y,fusion,baseline,n_boot=2000,seed=42):
    y=np.asarray(y);rng=np.random.default_rng(seed);groups=[np.flatnonzero(y==c) for c in range(3)]
    if any(len(g)==0 for g in groups):raise ValueError('All classes required in paired test cohort')
    samples=[]
    for _ in range(n_boot):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        f=precision_recall_fscore_support(y[ix],fusion[ix].argmax(1),labels=[0,1,2],zero_division=0)[2].mean()
        b=precision_recall_fscore_support(y[ix],baseline[ix].argmax(1),labels=[0,1,2],zero_division=0)[2].mean()
        samples.append(f-b)
    return dict(macro_f1_difference=dict(low=float(np.quantile(samples,.025)),high=float(np.quantile(samples,.975)),replicates=n_boot))
