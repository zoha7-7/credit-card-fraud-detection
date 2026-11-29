import joblib
import numpy as np
import pandas as pd
from data import ROOT,LABEL,TIME,INPUTS,load_audited,save
from inference import Predictor,digest
from metrics import report
import json

def evaluate():
    path=ROOT/"reports/final.json"
    if path.exists():
        raise FileExistsError("Final evaluation already recorded")
    pred=Predictor()
    b=pred.bundle
    x,expected=joblib.load(ROOT/"artifacts/reload_check.joblib")
    np.testing.assert_allclose(b["model"].predict_proba(x)[:,1],expected,rtol=1e-7)
    print("Frozen reload passed",flush=True)
    frame,audit=load_audited("fraudTest.csv")
    dev=json.loads((ROOT/"reports/development_audit.json").read_text())
    if frame[TIME].min()<=pd.Timestamp(dev["last"]):
        raise ValueError("Final data overlaps development time")
    scores=np.concatenate([pred.predict(frame.iloc[i:i+50000][INPUTS]).fraud_probability.to_numpy()
                           for i in range(0,len(frame),50000)])
    result=report(frame[LABEL],scores,b["threshold"])
    save(path,dict(metrics=result,audit=audit,freeze_sha256=digest(ROOT/"artifacts/freeze.json"),
         validation_prevalence=dev["validation"]["prevalence"],
         category_share_change={k:audit["categories"].get(k,0)/len(frame)-dev["categories"].get(k,0)/dev["rows"]
             for k in sorted(set(audit["categories"])|set(dev["categories"]))},
         unseen_merchants=sorted(set(audit["merchant_counts"])-set(b["maps"]["merchant"]))))
    print(result,flush=True)

if __name__=="__main__":
    evaluate()
