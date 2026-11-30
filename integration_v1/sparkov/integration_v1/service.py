"""Single-stream, in-memory Sparkov v2 integration for a controlled offline trial."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import copy
import hashlib
import json
import math
import re
import threading
import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
REPO=BASE.parent
# Frozen feature source uses imports named data/features. This offline service
# refuses conflicting modules instead of replacing another application's imports.
for name in ["data","features"]:
    module=sys.modules.get(name)
    if module is not None and Path(module.__file__).resolve()!=BASE/(name+".py"):
        raise RuntimeError("Sparkov must run in its own process: conflicting module "+name)
sys.path.insert(0,str(BASE))
from data import INPUTS,TIME
from features import make_features
COLUMNS=["amount","hour","weekday","month","distance_km","city_pop","category","merchant",
         "card_count","card_mean_amount","seconds_since_card","amount_over_prior_mean"]
NOTICE="This is a prediction from a model trained on synthetic transactions, not a guarantee of fraud or legitimacy."

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()

class InputError(ValueError):
    def __init__(self,message,status=400):
        super().__init__(message)
        self.status=status

def strict_json(text):
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:raise InputError("Duplicate JSON keys are unsupported.")
            result[k]=v
        return result
    def invalid(value):
        raise InputError("Non-finite JSON numbers are unsupported.")
    try:
        return json.loads(text,object_pairs_hook=pairs,parse_constant=invalid)
    except (json.JSONDecodeError,UnicodeDecodeError,RecursionError):
        raise InputError("Provide a valid JSON object.") from None

class SparkovService:
    def __init__(self):
        self.config=json.loads((HERE/"config.json").read_text())
        freeze_path=BASE/"improvement_v2/artifacts/freeze.json"
        if sha(freeze_path)!=self.config["freeze_sha256"]:
            raise RuntimeError("Frozen metadata hash mismatch.")
        frozen=json.loads(freeze_path.read_text())
        for name,h in frozen["sha256"].items():
            if sha(BASE/name)!=h:raise RuntimeError("Frozen component hash mismatch: "+name)
        path=REPO/self.config["pipeline"]
        if sha(path)!=self.config["pipeline_sha256"]:
            raise RuntimeError("Pipeline hash mismatch.")
        bundle=joblib.load(path)
        if bundle["columns"]!=COLUMNS or bundle["threshold"]!=self.config["threshold"]:
            raise RuntimeError("Frozen feature order or threshold mismatch.")
        if bundle["name"]!="sampled_regularized" or bundle["model"].best_iteration!=197:
            raise RuntimeError("Unexpected selected model.")
        fixture=bundle.pop("verification_fixture")
        np.testing.assert_allclose(bundle["model"].predict_proba(fixture["features"])[:,1],
                                   fixture["probabilities"],rtol=1e-7)
        self.bundle=bundle
        self.state=bundle.pop("state")
        self.initial_watermark=self.state["watermark"]
        self.requests={}
        self.transactions=set()
        self.lock=threading.Lock()

    def _validate(self,payload):
        if not isinstance(payload,dict) or set(payload)!={"request_id","transactions"}:
            raise InputError("Expected request_id and transactions only.")
        request_id=payload["request_id"]
        if not isinstance(request_id,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",request_id):
            raise InputError("request_id must be 1–80 letters, digits or . _ : -.")
        rows=payload["transactions"]
        if not isinstance(rows,list) or not 1<=len(rows)<=self.config["maximum_batch"]:
            raise InputError("Provide between 1 and 100 transactions.")
        ids=[]
        normalized=[]
        previous=None
        for row in rows:
            if not isinstance(row,dict) or set(row)!=set(INPUTS)|{"transaction_id"}:
                raise InputError("Each transaction requires exactly the Sparkov input fields and transaction_id.")
            ident=row["transaction_id"]
            if not isinstance(ident,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",ident):
                raise InputError("Invalid transaction_id.")
            ids.append(ident)
            if not isinstance(row["cc_num"],str) or not re.fullmatch(r"[0-9]{1,32}",row["cc_num"]):
                raise InputError("cc_num must be a digit string, used only as a grouping key.")
            for col in ["merchant","category"]:
                if not isinstance(row[col],str) or not row[col].strip() or len(row[col])>200:
                    raise InputError(col+" must be a non-empty string of at most 200 characters.")
            stamp=row[TIME]
            if not isinstance(stamp,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",stamp):
                raise InputError("Timestamp format must be YYYY-MM-DD HH:MM:SS without a timezone.")
            try:
                t=pd.Timestamp(stamp)
                seconds=int(t.as_unit("ns").value//1_000_000_000)
                t.as_unit("ns")
            except (ValueError,TypeError,OverflowError):
                raise InputError("Invalid or unsupported timestamp.") from None
            if previous is not None and seconds<previous:
                raise InputError("Transactions must be in chronological order.")
            previous=seconds
            for col in ["amt","city_pop","lat","long","merch_lat","merch_long"]:
                number=row[col]
                try:
                    valid=type(number) in [int,float] and math.isfinite(number)
                except OverflowError:
                    valid=False
                if not valid:raise InputError(col+" must be a finite JSON number.")
            if not 0<=row["amt"]<=np.finfo(np.float32).max:
                raise InputError("amt must be nonnegative and representable as float32.")
            if not 0<=row["city_pop"]<=2147483647 or row["city_pop"]%1:
                raise InputError("city_pop must be a nonnegative int32 integer.")
            for col,limit in [("lat",90),("merch_lat",90),("long",180),("merch_long",180)]:
                if not -limit<=row[col]<=limit:raise InputError(col+" is outside its geographic range.")
            normalized.append({k:row[k] for k in INPUTS})
        if len(set(ids))!=len(ids):raise InputError("Duplicate transaction_id within the batch.",409)
        frame=pd.DataFrame(normalized)
        frame[TIME]=pd.to_datetime(frame[TIME])
        for col in ["amt","lat","long","merch_lat","merch_long"]:
            frame[col]=frame[col].astype("float32")
        frame["city_pop"]=frame.city_pop.astype("int32")
        return request_id,ids,frame

    def predict(self,payload):
        request_id,ids,frame=self._validate(payload)
        fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
        with self.lock:
            if request_id in self.requests:
                old,answer=self.requests[request_id]
                if old!=fingerprint:raise InputError("request_id was already used for different input.",409)
                return copy.deepcopy(answer)
            if set(ids)&self.transactions:
                raise InputError("A transaction_id has already been scored in this session.",409)
            if len(self.transactions)+len(ids)>self.config["maximum_session_transactions"]:
                raise InputError("Offline session capacity reached. Preserve your replay stream before restarting.",409)
            first=int(frame[TIME].iloc[0].as_unit("ns").value//1_000_000_000)
            watermark=self.state["watermark"]
            if first<watermark or (not self.transactions and first<=self.initial_watermark):
                raise InputError("Input predates the current stream or frozen development history.",409)
            next_state=copy.deepcopy(self.state)
            x=make_features(frame,self.bundle["maps"],next_state,True)
            if list(x)!=COLUMNS:raise RuntimeError("Feature schema mismatch.")
            p=self.bundle["model"].predict_proba(x)[:,1]
            if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
                raise RuntimeError("Invalid model output.")
            results=[]
            for ident,probability in zip(ids,p):
                flagged=bool(probability>=self.config["threshold"])
                results.append(dict(transaction_id=ident,fraud_probability=float(probability),
                    classification="fraud" if flagged else "legitimate",
                    risk_category="elevated" if flagged else "below_alert_threshold"))
            unknown={col:int((~frame[col].isin(self.bundle["maps"][col])).sum()) for col in ["category","merchant"]}
            answer=dict(model="sparkov_v2_sampled_regularized",threshold=self.config["threshold"],
                        request_id=request_id,results=results,notice=NOTICE,unseen_categories=unknown)
            json.dumps(answer,allow_nan=False)
            # Commit state only after validation, feature generation and all predictions succeed.
            self.state=next_state
            self.transactions.update(ids)
            self.requests[request_id]=(fingerprint,copy.deepcopy(answer))
            return answer
