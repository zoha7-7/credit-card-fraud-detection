import copy
import gc
import time
import platform
from importlib.metadata import version
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from check_history import check
from data import ROOT,CUT,TIME,LABEL,INPUTS,load_audited,summary,save
from features import fit_maps,make_features,BASE,HISTORY
from metrics import report,threshold
from inference import digest

def train():
    art=ROOT/"artifacts"
    reports=ROOT/"reports"
    if any(art.iterdir()) or (reports/"final.json").exists():
        raise FileExistsError("Use a fresh run directory to preserve existing artifacts")
    check()
    data,audit=load_audited("fraudTrain.csv")
    boundary=int(data[TIME].searchsorted(CUT))
    tr,val=data.iloc[:boundary],data.iloc[boundary:]
    audit.update(training=summary(tr),validation=summary(val),cutoff=str(CUT))
    save(reports/"development_audit.json",audit)
    maps=fit_maps(tr)
    state={}
    x=make_features(tr[INPUTS],maps,state)
    v=make_features(val[INPUTS],maps,state)
    y=tr[LABEL].to_numpy()
    vy=val[LABEL].to_numpy()
    del data,tr,val
    weight=(len(y)-y.sum())/y.sum()
    common=dict(n_estimators=100,learning_rate=0.1,n_jobs=2,random_state=42)
    specs=[
        ("lightgbm",LGBMClassifier,dict(verbosity=-1,force_col_wise=True,max_bin=127)),
        ("lightgbm_weighted",LGBMClassifier,dict(verbosity=-1,force_col_wise=True,max_bin=127,scale_pos_weight=float(weight))),
        ("xgboost",XGBClassifier,dict(tree_method="hist",enable_categorical=True,max_bin=128,max_depth=6))]
    best_score=-1
    results=[]
    for family,cls,options in specs:
        for history in [False,True]:
            start=time.monotonic()
            cols=BASE+(HISTORY if history else [])
            model=cls(**common,**options)
            model.fit(x[cols],y)
            p=model.predict_proba(v[cols])[:,1]
            cut=threshold(vy,p)
            row=dict(family=family,history=history,options={**common,**options},
                     validation=report(vy,p,cut),seconds=round(time.monotonic()-start,2))
            results.append(row)
            save(reports/"comparison.json",results)
            ap=row["validation"]["selected"]["average_precision"]
            print(f"{family} history={history} validation AP={ap:.6f}",flush=True)
            if ap>best_score:
                best_score=ap
                best=dict(model=model,maps=maps,columns=cols,history=history,threshold=cut,
                          state=state if history else {},family=family)
                scores=p.copy()
            del model
            gc.collect()
    train_scores=best["model"].predict_proba(x[best["columns"]])[:,1]
    save(reports/"selected.json",dict(family=best["family"],history=best["history"],
         training=report(y,train_scores,best["threshold"]),validation=report(vy,scores,best["threshold"])))
    joblib.dump(best,art/"pipeline.joblib",compress=3)
    # Reference probabilities for a clean-process reload. No customer identifiers.
    joblib.dump((v[best["columns"]].iloc[:128],scores[:128]),art/"reload_check.joblib")
    files=["artifacts/pipeline.joblib","artifacts/reload_check.joblib","features.py","data.py","inference.py","metrics.py","train.py","evaluate_final.py","requirements.txt"]
    save(art/"freeze.json",dict(sha256={p:digest(ROOT/p) for p in files},threshold=best["threshold"],
        columns=best["columns"],family=best["family"],cutoff=str(CUT),history_watermark=str(audit["last"]),
        python=platform.python_version(),versions={p:version(p) for p in ["numpy","pandas","scikit-learn","lightgbm","xgboost-cpu","scipy","joblib"]}))

if __name__=="__main__":
    train()
