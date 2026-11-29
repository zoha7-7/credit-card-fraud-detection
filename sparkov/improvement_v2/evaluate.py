"""Frozen inference with the existing predict(frame) interface; optional retrospective scoring."""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from train import BASE,sha,write,verify
import copy
import json
import argparse
import joblib
import numpy as np
import pandas as pd
from data import load_audited,INPUTS,TIME,LABEL
from features import make_features
from metrics import report

class Predictor:
    def __init__(self):
        self.manifest=json.loads((HERE/"artifacts/freeze.json").read_text())
        for name,h in self.manifest["sha256"].items():
            if sha(BASE/name)!=h:raise ValueError("Frozen component changed: "+name)
        self.bundle=joblib.load(HERE/"artifacts/pipeline.joblib")
        self.state=self.bundle.pop("state")
        fixture=self.bundle.pop("verification_fixture")
        np.testing.assert_allclose(self.bundle["model"].predict_proba(fixture["features"])[:,1],
                                   fixture["probabilities"],rtol=1e-7)
    def predict(self,frame):
        state=copy.deepcopy(self.state)
        x=make_features(frame[INPUTS],self.bundle["maps"],state,True)
        if list(x)!=self.bundle["columns"]:raise ValueError("Feature order mismatch")
        p=self.bundle["model"].predict_proba(x)[:,1]
        self.state=state
        return pd.DataFrame(dict(fraud_probability=p,prediction=(p>=self.bundle["threshold"]).astype("uint8")))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--retrospective",action="store_true")
    args=parser.parse_args()
    predictor=Predictor()
    config=json.loads((HERE/"config.json").read_text())
    verify(config)
    if not args.retrospective:
        print("Frozen hashes and clean-process validation prediction fixture verified.")
        return
    output=HERE/"reports/retrospective.json"
    if output.exists():raise FileExistsError("Retrospective comparison already exists")
    if predictor.manifest["selected"]=="retained_v1":
        raise ValueError("v1 retained; reuse its recorded retrospective results")
    frame,audit=load_audited("fraudTest.csv")
    if frame[TIME].min()<=pd.Timestamp(predictor.manifest["history_watermark"]):
        raise ValueError("Test overlaps development")
    p=np.concatenate([predictor.predict(frame.iloc[i:i+50000]).fraud_probability.to_numpy()
                      for i in range(0,len(frame),50000)])
    write(output,dict(evaluation_type="Retrospective comparison on previously evaluated synthetic fraudTest.csv",
        independent_test=False,metrics=report(frame[LABEL],p,predictor.bundle["threshold"]),audit=audit,
        baseline=json.loads((BASE/"reports/final.json").read_text())["metrics"],
        v1=json.loads((BASE/"improvement_v1/reports/final.json").read_text())["metrics"],
        freeze_sha256=sha(HERE/"artifacts/freeze.json")))
    verify(config)
    print("Single retrospective comparison recorded; selection remains frozen.")

if __name__=="__main__":main()
