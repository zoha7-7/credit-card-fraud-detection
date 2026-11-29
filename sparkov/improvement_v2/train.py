"""Final two-candidate round. All model development is restricted to fraudTrain.csv."""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
REPO=BASE.parent
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(BASE/"improvement_v1"))
import copy
import gc
import hashlib
import json
import platform
import time
from importlib.metadata import version
import joblib
import numpy as np
from xgboost import XGBClassifier
from data import load_audited,TIME,LABEL,INPUTS,CUT,summary
from features import make_features
from metrics import report,evaluate
from tune import operating_points
from check_history import check

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()

def write(path,value):
    with open(path,"x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")

def verify(config):
    for name,h in config["preservation_hashes"].items():
        if sha(REPO/name)!=h:raise ValueError(f"Existing file changed: {name}")

def measure(model,train_x,train_y,val_x,val_y,split,cut=None):
    p=model.predict_proba(val_x)[:,1]
    points=operating_points(val_y,p)
    cutoff=cut if cut is not None else (points["target"] or points["best_f1"])["threshold"]
    training=report(train_y,model.predict_proba(train_x)[:,1],cutoff)
    validation=report(val_y,p,cutoff)
    halves=[evaluate(val_y[s],p[s],cutoff) for s in [slice(None,split),slice(split,None)]]
    return dict(training=training,validation=validation,operating_points=points,temporal_halves=halves,
        worst_half_ap=min(m["average_precision"] for m in halves),
        ap_gap=training["selected"]["average_precision"]-validation["selected"]["average_precision"])

def main():
    config=json.loads((HERE/"config.json").read_text())
    verify(config)
    if any((HERE/"artifacts").iterdir()) or (HERE/"reports/validation.json").exists():
        raise FileExistsError("This version already has outputs")
    check()
    old=joblib.load(BASE/"artifacts/pipeline.joblib")
    v1=joblib.load(BASE/"improvement_v1/artifacts/pipeline.joblib")
    frame,audit=load_audited("fraudTrain.csv")
    boundary=int(frame[TIME].searchsorted(CUT))
    tr,va=frame.iloc[:boundary],frame.iloc[boundary:]
    half_boundary=va[TIME].iloc[len(va)//2]
    half=int(va[TIME].searchsorted(half_boundary))
    partitions=dict(training=summary(tr),validation=summary(va),
        validation_early=summary(va.iloc[:half]),validation_late=summary(va.iloc[half:]),
        split_boundary=str(CUT),validation_slice_boundary=str(half_boundary))
    state={}
    x=make_features(tr[INPUTS],v1["maps"],state)
    v=make_features(va[INPUTS],v1["maps"],state)
    assert list(x)==list(v)==v1["columns"]==old["columns"]
    assert state==v1["state"]==old["state"]
    y,vy=tr[LABEL].to_numpy(),va[LABEL].to_numpy()
    # Compact validation matrix fixture verifies fresh-process model reload.
    fixture=(v.iloc[:128].copy(),v1["model"].predict_proba(v.iloc[:128])[:,1])
    del tr,va,frame
    gc.collect()
    baseline=measure(old["model"],x,y,v,vy,half,old["threshold"])
    reference=measure(v1["model"],x,y,v,vy,half,v1["threshold"])
    recorded=json.loads((BASE/"improvement_v1/reports/validation.json").read_text())
    assert reference["validation"]==recorded["selected_validation"]
    rows=[]
    choice=copy.deepcopy(v1)
    choice["name"]="retained_v1"
    winner_metrics=reference
    winner_key=None
    gates=config["selection"]
    for order,spec in enumerate(config["candidates"]):
        params={**config["common"],**{k:value for k,value in spec.items() if k not in ["name","hypothesis"]}}
        model=XGBClassifier(**params)
        start=time.monotonic()
        model.fit(x,y,eval_set=[(v,vy)],verbose=False)
        seconds=time.monotonic()-start
        measured=measure(model,x,y,v,vy,half)
        m=measured["validation"]["selected"];r=reference["validation"]["selected"]
        tests=dict(ap=m["average_precision"]>=r["average_precision"]+gates["min_ap_gain"],
            f1=m["f1"]>=r["f1"]+gates["min_f1_gain"],
            recall=m["recall"]>=r["recall"]+gates["min_recall_gain"],
            precision=m["precision"]>=gates["min_precision"],
            gap=measured["ap_gap"]<=reference["ap_gap"]+gates["max_gap_increase"],
            temporal_stability=measured["worst_half_ap"]>=reference["worst_half_ap"]-gates["max_worst_half_ap_loss"])
        row=dict(name=spec["name"],hypothesis=spec["hypothesis"],parameters=params,training_seconds=seconds,
            best_iteration=int(model.best_iteration),fitted_rounds=model.get_booster().num_boosted_rounds(),
            gates=tests,eligible=all(tests.values()),**measured)
        rows.append(row)
        print(json.dumps(dict(name=spec["name"],metrics=m,gates=tests,best_iteration=row["best_iteration"])),flush=True)
        key=(measured["operating_points"]["target"] is not None,measured["worst_half_ap"],m["average_precision"],m["f1"],-order)
        if row["eligible"] and (winner_key is None or key>winner_key):
            winner_key=key;winner_metrics=measured
            choice=dict(model=model,maps=v1["maps"],columns=v1["columns"],state=copy.deepcopy(state),
                        history=True,threshold=m["threshold"],family="xgboost",name=spec["name"])
        del model
        gc.collect()
    # Store the selected model with exactly the same bundle representation.
    choice["verification_fixture"]=dict(features=v.iloc[:128].copy(),
        probabilities=choice["model"].predict_proba(v.iloc[:128])[:,1])
    result=dict(baseline=baseline,v1=reference,candidates=rows,selected=choice["name"],
        selected_metrics=winner_metrics,selection_rule=gates,partitions=partitions,
        historical_training_times=json.loads((BASE/"improvement_v1/reports/validation.json").read_text())["candidates"],
        target_achieved=winner_metrics["operating_points"]["target"] is not None,
        fraudTest_used_for_development=False)
    write(HERE/"reports/validation.json",result)
    joblib.dump(choice,HERE/"artifacts/pipeline.joblib",compress=3)
    sources=[HERE/"config.json",HERE/"train.py",HERE/"evaluate.py",HERE/"reports/validation.json",
             HERE/"artifacts/pipeline.joblib",BASE/"data.py",BASE/"features.py",BASE/"metrics.py",
             BASE/"improvement_v1/tune.py",BASE/"requirements.txt"]
    write(HERE/"artifacts/freeze.json",dict(selected=choice["name"],threshold=choice["threshold"],
        columns=choice["columns"],history_watermark=audit["last"],partitions=partitions,
        dataset_hashes={n:h for n,h in config["preservation_hashes"].items() if n.startswith("external_data/")},
        training_audit=audit,parameters={k:value for k,value in choice["model"].get_params().items()
            if value is not None and k!="missing"},
        best_iteration=int(choice["model"].best_iteration),sha256={str(p.relative_to(BASE)):sha(p) for p in sources},
        python=platform.python_version(),versions={p:version(p) for p in
        ["numpy","pandas","scikit-learn","scipy","xgboost-cpu","joblib"]},seed=42,threads=2))
    verify(config)
    print("Frozen selection: "+choice["name"],flush=True)

if __name__=="__main__":main()
