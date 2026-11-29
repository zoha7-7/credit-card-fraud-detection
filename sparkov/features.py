"""Shared batch and streaming transformations. State never stores labels."""
import hashlib
import numpy as np
import pandas as pd
from data import TIME

CATS = ["category","merchant"]
BASE = ["amount","hour","weekday","month","distance_km","city_pop",*CATS]
HISTORY = ["card_count","card_mean_amount","seconds_since_card","amount_over_prior_mean"]

def fit_maps(train):
    return {c:sorted(train[c].dropna().unique().tolist()) for c in CATS}

def make_features(frame, maps, state, history=True):
    ts = pd.to_datetime(frame[TIME])
    if ts.isna().any() or not ts.is_monotonic_increasing:
        raise ValueError("Transactions must arrive in timestamp order")
    lat,lon,mlat,mlon = [np.radians(frame[c].to_numpy(dtype="float32").astype("float64")) for c in ["lat","long","merch_lat","merch_long"]]
    h = np.sin((mlat-lat)/2)**2 + np.cos(lat)*np.cos(mlat)*np.sin((mlon-lon)/2)**2
    result = pd.DataFrame(dict(amount=frame.amt.to_numpy(), hour=ts.dt.hour.to_numpy(),
        weekday=ts.dt.weekday.to_numpy(), month=ts.dt.month.to_numpy(),
        distance_km=12742*np.arcsin(np.sqrt(np.clip(h,0,1))),city_pop=frame.city_pop.to_numpy()),dtype="float32")
    for c in CATS:
        result[c] = pd.Categorical(frame[c], categories=maps[c])
    if history and len(frame):
        times = ts.to_numpy(dtype="datetime64[s]").astype("int64")
        if times[0] < state.get("watermark",-1):
            raise ValueError("Batch predates history watermark")
        cards = state.setdefault("cards",{})
        codes,unique = pd.factorize(frame.cc_num)
        if (codes<0).any():
            raise ValueError("Missing card key")
        keys = [hashlib.sha256(str(x).encode()).hexdigest() for x in unique]
        out = np.empty((len(frame),4),dtype="float32")
        # Per card, pending observations at the latest timestamp remain invisible,
        # even when that timestamp spans inference calls.
        for i,(code,t,amt) in enumerate(zip(codes,times,frame.amt.to_numpy(dtype="float32"))):
            key = keys[code]
            n,total,last,pending_t,pn,ps = cards.get(key,(0,0.,-1,-1,0,0.))
            if pending_t < t and pn:
                n,total,last,pn,ps = n+pn,total+ps,pending_t,0,0.
            mean = total/n if n else np.nan
            out[i] = n,mean,t-last if n else np.nan,amt/mean if mean>0 else np.nan
            cards[key] = n,total,last,int(t),pn+1,ps+float(amt)
        state["watermark"] = int(times[-1])
        result[HISTORY] = out
    return result
