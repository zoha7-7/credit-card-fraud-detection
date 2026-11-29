import numpy as np
import pandas as pd
from features import make_features,fit_maps,HISTORY
from data import TIME

def check():
    f=pd.DataFrame({TIME:pd.to_datetime(["2020-01-01","2020-01-01","2020-01-02","2020-01-03"]),
        "cc_num":["A","A","A","B"],"amt":[10,30,60,9],"merchant":["m"]*4,"category":["c"]*4,
        **{c:[0]*4 for c in ["city_pop","lat","long","merch_lat","merch_long"]}})
    maps=fit_maps(f)
    a=make_features(f,maps,{})
    state={}
    b=pd.concat([make_features(f.iloc[i:i+1],maps,state) for i in range(len(f))],ignore_index=True)
    pd.testing.assert_frame_equal(a,b)
    assert a.card_count.tolist()==[0,0,2,0] and a.card_mean_amount.iloc[2]==20
    assert a.seconds_since_card.iloc[2]==86400 and a.amount_over_prior_mean.iloc[2]==3
    assert "cc_num" not in a and "is_fraud" not in a
    assert np.isnan(make_features(f.assign(category="new"),maps,{})["category"].cat.codes.replace(-1,np.nan)).all()

if __name__=="__main__":
    check()
    print("History, timestamp ties, batch boundaries, cold starts and unseen categories passed.")
