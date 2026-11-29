"""Score ordered Sparkov CSV batches with a private, in-memory history per process."""
import argparse
import hashlib
import json
import joblib
import pandas as pd
from data import ROOT,INPUTS,TIME
from features import make_features

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Predictor:
    def __init__(self):
        manifest=json.loads((ROOT/"artifacts/freeze.json").read_text())
        for name, expected in manifest["sha256"].items():
            if digest(ROOT/name)!=expected:
                raise ValueError(f"Frozen component changed: {name}")
        self.bundle=joblib.load(ROOT/"artifacts/pipeline.joblib")
        self.state=self.bundle.pop("state")

    def predict(self,frame):
        b=self.bundle
        # Stage label-free replay on a snapshot. Commit only once the batch scores.
        # Per-card entries are immutable tuples, so a shallow mapping copy suffices.
        next_state = dict(self.state)
        if "cards" in next_state:
            next_state["cards"] = self.state["cards"].copy()
        x=make_features(frame[INPUTS],b["maps"],next_state,b["history"])
        if list(x)!=b["columns"]:
            raise ValueError("Unexpected feature order")
        p=b["model"].predict_proba(x)[:,1]
        self.state = next_state
        return pd.DataFrame({"fraud_probability":p,"prediction":(p>=b["threshold"]).astype("uint8")})

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("output")
    args=parser.parse_args()
    predictor=Predictor()
    with open(args.output,"x") as output:
        for i,chunk in enumerate(pd.read_csv(args.csv,usecols=INPUTS,chunksize=50000,dtype={"cc_num":"string"})):
            predictor.predict(chunk).to_csv(output,index=False,header=i==0)
