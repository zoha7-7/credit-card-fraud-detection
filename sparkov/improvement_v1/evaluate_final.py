"""Single retrospective comparison on the previously evaluated test period."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.dont_write_bytecode=True
from tune import BASE, sha, write, verify_baseline
import json
import joblib
import numpy as np
import pandas as pd
from data import load_audited, TIME, INPUTS, LABEL
from features import make_features
from metrics import report

def main():
    output=HERE/"reports/final.json"
    if output.exists():
        raise FileExistsError("Retrospective comparison already recorded")
    config=json.loads((HERE/"config.json").read_text())
    verify_baseline(config)
    frozen=json.loads((HERE/"artifacts/freeze.json").read_text())
    for name,h in frozen["sha256"].items():
        if sha(BASE/name)!=h:
            raise ValueError(f"Frozen component changed: {name}")
    b=joblib.load(HERE/"artifacts/pipeline.joblib")
    assert b["columns"]==frozen["columns"] and b["threshold"]==frozen["threshold"]
    assert b["model"].n_jobs==2 and b["model"].random_state==42
    frame,audit=load_audited("fraudTest.csv")
    if frame[TIME].min()<=pd.Timestamp(frozen["history_watermark"]):
        raise ValueError("Test overlaps development")
    scores=[]
    for start in range(0,len(frame),50000):
        x=make_features(frame.iloc[start:start+50000][INPUTS],b["maps"],b["state"],True)
        if list(x)!=b["columns"]:
            raise ValueError("Feature order mismatch")
        scores.append(b["model"].predict_proba(x)[:,1])
    measured=report(frame[LABEL],np.concatenate(scores),b["threshold"])
    baseline=json.loads((BASE/"reports/final.json").read_text())["metrics"]
    deltas={k:measured["selected"][k]-baseline["selected"][k] for k in
            ["precision","recall","f1","average_precision","roc_auc","tp","fp","fn","tn"]}
    write(output,dict(evaluation_type="Retrospective comparison on previously evaluated fraudTest.csv",
          independent_final_evaluation=False,metrics=measured,baseline=baseline,
          selected_minus_baseline=deltas,audit=audit,
          freeze_sha256=sha(HERE/"artifacts/freeze.json")))
    verify_baseline(config)
    print(json.dumps(dict(metrics=measured,deltas=deltas)),flush=True)

if __name__=="__main__":
    main()
