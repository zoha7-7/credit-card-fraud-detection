"""One bounded development-only round. Run with the existing Sparkov environment."""
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE))
import copy
import gc
import hashlib
import json
import platform
import time
from importlib.metadata import version
import joblib
import numpy as np
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier
from data import load_audited, TIME, LABEL, INPUTS, CUT, summary
from features import make_features
from metrics import evaluate, report
from check_history import check

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def write(path,value):
    with open(path,"x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")

def verify_baseline(config):
    for name,h in config["baseline_hashes"].items():
        if sha(BASE/name)!=h:
            raise ValueError(f"Baseline changed: {name}")

def operating_points(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    precision,recall=precision[:-1],recall[:-1]
    f1=2*precision*recall/np.maximum(precision+recall,1e-15)
    def pick(mask,objective):
        indices=np.flatnonzero(mask)
        if not len(indices):
            return None
        best=max(indices,key=lambda i:(objective[i],precision[i],thresholds[i]))
        return evaluate(y,p,float(thresholds[best]))
    feasible=pick((precision>=.9)&(recall>=.8),f1)
    return dict(target=feasible,
                best_f1=pick(np.ones(len(f1),dtype=bool),f1),
                best_recall_at_90_precision=pick(precision>=.9,recall),
                best_precision_at_80_recall=pick(recall>=.8,precision))

def main():
    config=json.loads((HERE/"config.json").read_text())
    verify_baseline(config)
    if any((HERE/"artifacts").iterdir()) or (HERE/"reports/validation.json").exists():
        raise FileExistsError("Run already exists")
    check()
    baseline=joblib.load(BASE/"artifacts/pipeline.joblib")
    frame,audit=load_audited("fraudTrain.csv")
    boundary=int(frame[TIME].searchsorted(CUT))
    tr,va=frame.iloc[:boundary],frame.iloc[boundary:]
    state={}
    x=make_features(tr[INPUTS],baseline["maps"],state)
    v=make_features(va[INPUTS],baseline["maps"],state)
    assert list(x)==list(v)==baseline["columns"]
    assert state==baseline["state"], "Reconstructed development history differs from frozen baseline"
    y=tr[LABEL].to_numpy()
    vy=va[LABEL].to_numpy()
    partitions=dict(training=summary(tr),validation=summary(va))
    del frame,tr,va
    gc.collect()
    bp=baseline["model"].predict_proba(v)[:,1]
    baseline_metrics=report(vy,bp,baseline["threshold"])
    baseline_points=operating_points(vy,bp)
    results=[]
    winner=None
    best_key=None
    for order,spec in enumerate(config["candidates"]):
        params={**config["common"],**{k:value for k,value in spec.items() if k!="name"}}
        started=time.monotonic()
        model=XGBClassifier(**params)
        model.fit(x,y,eval_set=[(v,vy)],verbose=False)
        p=model.predict_proba(v)[:,1]
        points=operating_points(vy,p)
        selected=points["target"] or points["best_f1"]
        key=(points["target"] is not None, selected["f1"], selected["average_precision"],
             selected["precision"],selected["threshold"],-order)
        row=dict(name=spec["name"],params=params,best_iteration=int(model.best_iteration),
                 fitted_rounds=model.get_booster().num_boosted_rounds(),
                 validation_default=evaluate(vy,p,.5),operating_points=points,
                 selected_validation=selected,seconds=time.monotonic()-started)
        results.append(row)
        print(json.dumps(row),flush=True)
        if best_key is None or key>best_key:
            best_key=key
            winner=dict(model=model,maps=baseline["maps"],columns=baseline["columns"],
                        history=True,state=copy.deepcopy(state),threshold=selected["threshold"],
                        family="xgboost",name=spec["name"])
            winner_p=p.copy()
        del model
        gc.collect()
    result=dict(partitions=partitions,baseline_validation=baseline_metrics,
                baseline_operating_points=baseline_points,candidates=results,selected=winner["name"],
                selected_threshold=winner["threshold"],target_achieved=bool(best_key[0]),
                selection_rule=config["selection"],
                selected_training=report(y,winner["model"].predict_proba(x)[:,1],winner["threshold"]),
                selected_validation=report(vy,winner_p,winner["threshold"]))
    write(HERE/"reports/validation.json",result)
    # Preserve the full end-of-development state for chronological test replay.
    joblib.dump(winner,HERE/"artifacts/pipeline.joblib",compress=3)
    files=[HERE/"config.json",HERE/"tune.py",HERE/"evaluate_final.py",
           HERE/"artifacts/pipeline.joblib",HERE/"reports/validation.json",
           BASE/"data.py",BASE/"features.py",BASE/"metrics.py",BASE/"requirements.txt"]
    write(HERE/"artifacts/freeze.json",
          dict(sha256={str(p.relative_to(BASE)):sha(p) for p in files},
               columns=winner["columns"],threshold=winner["threshold"],name=winner["name"],
               history_watermark=audit["last"],partitions=partitions,
               python=platform.python_version(),versions={p:version(p) for p in
                   ["numpy","pandas","scikit-learn","xgboost-cpu","joblib","scipy"]}))
    verify_baseline(config)
    print("Pipeline and threshold frozen; test data not read.",flush=True)

if __name__=="__main__":
    main()
