"""Read the raw CSV in chunks, retaining only compact modelling inputs."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "external_data" / "Sparkov"
CUT = pd.Timestamp("2020-03-06 07:16:43")
TIME = "trans_date_trans_time"
LABEL = "is_fraud"
INPUTS = [TIME, "cc_num", "category", "merchant", "amt", "city_pop", "lat", "long", "merch_lat", "merch_long"]
SCHEMA = ["Unnamed: 0", TIME, "cc_num", "merchant", "category", "amt", "first", "last", "gender", "street", "city", "state", "zip", "lat", "long", "city_pop", "job", "dob", "trans_num", "unix_time", "merch_lat", "merch_long", LABEL]

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

def summary(frame):
    fraud = int(frame[LABEL].sum())
    return dict(rows=len(frame), fraud=fraud, legitimate=len(frame)-fraud,
                prevalence=fraud/len(frame), first=str(frame[TIME].min()), last=str(frame[TIME].max()))

def load_audited(name):
    pieces, seen_ids, seen_rows, seen_content = [], set(), set(), set()
    counts, missing, categories, merchants = Counter(), Counter(), Counter(), Counter()
    minimum, maximum, previous = float("inf"), -float("inf"), None
    anomalies = []
    for chunk in pd.read_csv(DATA / name, chunksize=50000, dtype={"cc_num":"string","zip":"string"}):
        if list(chunk) != SCHEMA:
            raise ValueError("Unexpected Sparkov schema")
        types = chunk.dtypes.astype(str).to_dict()
        missing.update(chunk.isna().sum().to_dict())
        for key, values, seen in [("duplicate_ids",chunk.trans_num,seen_ids),
                                  ("duplicate_rows",chunk,seen_rows),
                                  ("duplicate_except_index",chunk.iloc[:,1:],seen_content)]:
            hashes = set(pd.util.hash_pandas_object(values,index=False).to_numpy())
            counts[key] += len(chunk)-len(hashes)+len(hashes & seen)
            seen.update(hashes)
        categories.update(chunk.category.value_counts().to_dict())
        merchants.update(chunk.merchant.value_counts().to_dict())
        ts = pd.to_datetime(chunk[TIME], errors="raise")
        prev = ts.shift()
        prev.iloc[0] = previous
        for idx in ts.index[ts < prev]:
            anomalies.append(dict(row=int(idx), before=str(prev[idx]), after=str(ts[idx])))
        previous = ts.iloc[-1]
        minimum, maximum = min(minimum,chunk.amt.min()), max(maximum,chunk.amt.max())
        if (not chunk[LABEL].isin([0,1]).all() or chunk[INPUTS].isna().any().any()
            or not np.isfinite(chunk[["amt","lat","long","merch_lat","merch_long","city_pop"]]).all().all()
            or (chunk.amt < 0).any() or (chunk.city_pop < 0).any()
            or (chunk[["lat","merch_lat"]].abs()>90).any().any()
            or (chunk[["long","merch_long"]].abs()>180).any().any()):
            raise ValueError("Invalid transaction data")
        frame = chunk[INPUTS+[LABEL]].copy()
        frame[TIME] = ts
        for col in ["amt","lat","long","merch_lat","merch_long"]:
            frame[col] = frame[col].astype("float32")
        for col in ["category","cc_num","merchant"]:
            frame[col] = frame[col].astype("category")
        frame[LABEL] = frame[LABEL].astype("uint8")
        frame["city_pop"] = frame.city_pop.astype("int32")
        pieces.append(frame)
    for col in ["cc_num","category","merchant"]:
        dtype = pd.CategoricalDtype(sorted(set().union(*(p[col].cat.categories for p in pieces))))
        for p in pieces:
            p[col] = p[col].astype(dtype)
    frame = pd.concat(pieces,ignore_index=True).sort_values(TIME,kind="stable",ignore_index=True)
    audit = dict(source=name, **summary(frame), **counts, missing=dict(missing), raw_types=types,
                 amount_range=[minimum,maximum], backward_times=anomalies, categories=dict(categories),
                 merchant_counts=dict(merchants))
    if counts["duplicate_ids"] or counts["duplicate_except_index"]:
        raise ValueError("Duplicate transaction records require review")
    return frame,audit
