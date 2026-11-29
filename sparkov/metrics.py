import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,confusion_matrix

def threshold(y,p):
    precision,recall,cutoffs=precision_recall_curve(y,p)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    return float(cutoffs[np.flatnonzero(f1==f1.max())[-1]])

def evaluate(y,p,cutoff):
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=cutoff,labels=[0,1]).ravel())
    return dict(threshold=cutoff, prevalence=float(np.mean(y)),average_precision=float(average_precision_score(y,p)),
        roc_auc=float(roc_auc_score(y,p)),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
        f1=2*tp/max(1,2*tp+fp+fn),tn=tn,fp=fp,fn=fn,tp=tp)

def report(y,p,cutoff):
    return {"default":evaluate(y,p,0.5),"selected":evaluate(y,p,cutoff)}
