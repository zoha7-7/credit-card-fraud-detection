"""Synthetic and saved-fixture integration checks. No raw dataset is opened."""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys
sys.dont_write_bytecode=True
import copy
import hashlib
import json
import threading
import unittest
import urllib.request
import urllib.error
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from service import SparkovService,InputError,COLUMNS,INPUTS,make_features,sha,REPO,HERE,strict_json
from server import make_server

def transaction(ident="t1",time="2021-01-01 12:00:00",amount=12.,category="gas_transport"):
    return dict(transaction_id=ident,trans_date_trans_time=time,cc_num="1234567890123456",
        merchant="fraud_Rippin, Kub and Mann",category=category,amt=amount,city_pop=10000,
        lat=35.99,long=-81.,merch_lat=36.,merch_long=-81.01)

def request(rows=None,rid="r1"):
    return dict(request_id=rid,transactions=rows if rows is not None else [transaction()])

class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service=SparkovService()
        cls.initial=copy.deepcopy(cls.service.state)

    def setUp(self):
        self.s=self.service
        self.s.state=copy.deepcopy(self.initial)
        self.s.transactions=set()
        self.s.requests={}

    def test_normal_legitimate(self):
        r=self.s.predict(request())
        self.assertEqual(r["results"][0]["classification"],"legitimate")
        self.assertLess(r["results"][0]["fraud_probability"],r["threshold"])
        self.assertIn("not a guarantee",r["notice"])

    def test_fraud_like_without_assuming_ground_truth(self):
        row=transaction(time="2021-01-01 02:00:00",amount=1500.,category="grocery_pos")
        answer=self.s.predict(request([row]))
        score=answer["results"][0]["fraud_probability"]
        self.assertGreater(score,.015951940789818764)
        self.assertEqual(answer["results"][0]["classification"],
                         "fraud" if score>=answer["threshold"] else "legitimate")
        self.assertTrue(0<=score<=1)
        # Large early-hour purchases are fraud-like synthetic inputs, not ground truth.

    def test_missing_fields(self):
        for field in INPUTS+["transaction_id"]:
            row=transaction();del row[field]
            with self.subTest(field=field),self.assertRaises(InputError):
                self.s.predict(request([row]))
        self.assertEqual(self.s.state,self.initial)

    def test_invalid_numeric_types_and_ranges(self):
        for col,value in [("amt","12"),("amt",True),("amt",float("nan")),("amt",float("inf")),
                          ("amt",-1),("amt",10**500),("city_pop",1.5),("city_pop",2**31),
                          ("lat",91),("long",-181)]:
            row=transaction();row[col]=value
            with self.subTest(col=col,value=str(value)),self.assertRaises(InputError):
                self.s.predict(request([row]))
        self.assertEqual(self.s.state,self.initial)

    def test_invalid_string_and_timestamp(self):
        for col,value in [("cc_num",1234),("cc_num","1.2"),("merchant",""),("category",None),
                          ("trans_date_trans_time","2021-02-30 12:00:00"),
                          ("trans_date_trans_time","2021-01-01T12:00:00Z"),
                          ("trans_date_trans_time","2021-01-01 12:00:00.5")]:
            row=transaction();row[col]=value
            with self.subTest(col=col,value=value),self.assertRaises(InputError):
                self.s.predict(request([row]))

    def test_labels_and_extra_features_rejected(self):
        for key in ["is_fraud","Class","amount","V1"]:
            row=transaction();row[key]=1
            with self.subTest(key=key),self.assertRaises(InputError):
                self.s.predict(request([row]))

    def test_empty_or_wrong_envelope(self):
        for payload in [None,[],{},request([]),dict(request(),extra=1),request(rid="")]:
            with self.subTest(payload=payload),self.assertRaises(InputError):
                self.s.predict(payload)

    def test_batch_size_limit(self):
        with self.assertRaises(InputError):
            self.s.predict(request([transaction(str(i)) for i in range(101)]))

    def test_exact_retry_has_no_history_update(self):
        first=self.s.predict(request())
        state=copy.deepcopy(self.s.state)
        second=self.s.predict(request())
        self.assertEqual(first,second)
        self.assertEqual(state,self.s.state)
        first["results"].clear()
        self.assertTrue(self.s.predict(request())["results"])

    def test_id_conflicts(self):
        self.s.predict(request())
        with self.assertRaises(InputError):
            self.s.predict(request([transaction(amount=20)]))
        with self.assertRaises(InputError):
            self.s.predict(request(rid="different-request"))
        with self.assertRaises(InputError):
            self.s.predict(request([transaction(),transaction()],rid="duplicate-batch"))

    def test_out_of_order_and_before_frozen_history(self):
        for rows in [[transaction(time="2019-01-01 00:00:00")],
                     [transaction("a"),transaction("b",time="2021-01-01 11:00:00")]]:
            with self.assertRaises(InputError):self.s.predict(request(rows))
        self.s.predict(request())
        with self.assertRaises(InputError):
            self.s.predict(request([transaction("later",time="2021-01-01 11:00:00")],"older"))

    def test_tie_group_across_requests_and_history(self):
        rows=[transaction("a",time="2021-01-01 00:00:00",amount=10),
              transaction("b",time="2021-01-01 00:00:00",amount=30),
              transaction("c",time="2021-01-02 00:00:00",amount=60)]
        whole=self.s.predict(request(rows))
        whole_state=copy.deepcopy(self.s.state)
        self.setUp()
        first=self.s.predict(request(rows[:1],"first"))
        rest=self.s.predict(request(rows[1:],"rest"))
        self.assertEqual(whole["results"],first["results"]+rest["results"])
        self.assertEqual(whole_state,self.s.state)
        seen=[]
        original=make_features
        def capture(*args,**kwargs):
            x=original(*args,**kwargs);seen.append(x);return x
        self.setUp()
        with patch("service.make_features",side_effect=capture):
            self.s.predict(request(rows))
        self.assertEqual(seen[0].card_count.tolist(),[0,0,2])
        self.assertEqual(seen[0].card_mean_amount.iloc[2],20)
        self.assertEqual(seen[0].seconds_since_card.iloc[2],86400)

    def test_unknown_category_safe(self):
        row=transaction();row["category"]="unseen-offline-category"
        result=self.s.predict(request([row]))
        self.assertEqual(result["unseen_categories"]["category"],1)

    def test_matrix_has_only_frozen_columns(self):
        original=make_features;seen=[]
        def capture(*args,**kwargs):
            x=original(*args,**kwargs);seen.append(x);return x
        with patch("service.make_features",side_effect=capture):
            self.s.predict(request())
        self.assertEqual(list(seen[0]),COLUMNS)
        self.assertNotIn("cc_num",seen[0]);self.assertNotIn("transaction_id",seen[0])

    def test_inference_failure_rolls_back_state(self):
        with patch.object(self.s.bundle["model"],"predict_proba",side_effect=RuntimeError("synthetic failure")):
            with self.assertRaises(RuntimeError):self.s.predict(request())
        self.assertEqual(self.s.state,self.initial)
        self.assertFalse(self.s.requests);self.assertFalse(self.s.transactions)
        self.assertTrue(self.s.predict(request())["results"])

    def test_model_load_once_and_ulb_isolation(self):
        with patch("service.joblib.load",wraps=joblib.load) as load:
            service=SparkovService()
            service.predict(request())
            service.predict(request([transaction("t2",time="2021-01-02 12:00:00")],"r2"))
        self.assertEqual(load.call_count,1)
        self.assertEqual(Path(load.call_args.args[0]),REPO/"sparkov/improvement_v2/artifacts/pipeline.joblib")
        self.assertFalse(any(n.startswith("external_evaluation") for n in sys.modules))

    def test_frozen_fixture_regression(self):
        b=joblib.load(REPO/"sparkov/improvement_v2/artifacts/pipeline.joblib")
        fixture=b["verification_fixture"]
        np.testing.assert_allclose(self.s.bundle["model"].predict_proba(fixture["features"])[:,1],
                                   fixture["probabilities"],rtol=1e-7)
        self.assertEqual(self.s.bundle["threshold"],.28203466534614563)

    def test_raw_input_regression_against_frozen_features(self):
        row=transaction()
        f=pd.DataFrame([{k:row[k] for k in INPUTS}])
        f["trans_date_trans_time"]=pd.to_datetime(f["trans_date_trans_time"])
        for col in ["amt","lat","long","merch_lat","merch_long"]:
            f[col]=f[col].astype("float32")
        f["city_pop"]=f.city_pop.astype("int32")
        x=make_features(f,self.s.bundle["maps"],copy.deepcopy(self.initial))
        expected=self.s.bundle["model"].predict_proba(x)[0,1]
        actual=self.s.predict(request())["results"][0]["fraud_probability"]
        self.assertEqual(float(expected),actual)

    def test_risk_and_classification_mapping_at_threshold(self):
        rows=[transaction("a"),transaction("b")]
        t=self.s.config["threshold"]
        with patch.object(self.s.bundle["model"],"predict_proba",return_value=np.array([[1-t,t],[1.,0.]])):
            result=self.s.predict(request(rows))["results"]
        self.assertEqual([r["classification"] for r in result],["fraud","legitimate"])
        self.assertEqual([r["risk_category"] for r in result],["elevated","below_alert_threshold"])

    def test_duplicate_and_nonfinite_json(self):
        for body in ['{"a":1,"a":2}','{"a":NaN}','{"a":Infinity}','bad-json']:
            with self.assertRaises(InputError):strict_json(body)

    def test_capacity_limit(self):
        self.s.transactions={str(i) for i in range(10000)}
        with self.assertRaises(InputError):self.s.predict(request())

class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=make_server(0)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.url="http://127.0.0.1:"+str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()

    def send(self,path,payload=None,content_type="application/json",origin=None):
        data=json.dumps(payload).encode() if payload is not None else None
        headers={"Content-Type":content_type}
        if origin:headers["Origin"]=origin
        req=urllib.request.Request(self.url+path,data=data,headers=headers)
        try:
            with urllib.request.urlopen(req,timeout=10) as response:
                return response.status,response.read()
        except urllib.error.HTTPError as error:
            return error.code,error.read()

    def test_frontend_served(self):
        status,body=self.send("/")
        self.assertEqual(status,200)
        self.assertIn(b"Sparkov prediction trial",body)
        self.assertIn(b"/api/sparkov/predict",body)

    def test_http_prediction_and_retry(self):
        status,body=self.send("/api/sparkov/predict",request(rid="http"))
        self.assertEqual(status,200)
        status2,body2=self.send("/api/sparkov/predict",request(rid="http"))
        self.assertEqual((status,body),(status2,body2))
        self.assertIn("fraud_probability",json.loads(body)["results"][0])

    def test_http_missing_fields(self):
        status,body=self.send("/api/sparkov/predict",{})
        self.assertEqual(status,400);self.assertIn("error",json.loads(body))

    def test_http_unsupported_type_and_origin(self):
        self.assertEqual(self.send("/api/sparkov/predict",{},content_type="text/plain")[0],415)
        self.assertEqual(self.send("/api/sparkov/predict",{},origin="https://unrelated.invalid")[0],403)

    def test_ulb_route_absent(self):
        self.assertEqual(self.send("/api/ulb/predict",request())[0],404)

    def test_status_uses_fixed_threshold(self):
        status,body=self.send("/api/status")
        self.assertEqual(status,200)
        self.assertEqual(json.loads(body)["threshold"],.28203466534614563)

if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    config=json.loads((HERE/"config.json").read_text())
    mismatches=[n for n,h in config["preservation_hashes"].items() if sha(REPO/n)!=h]
    if mismatches:raise RuntimeError("Preservation check failed: "+str(mismatches))
    summary=dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),successful=result.wasSuccessful(),preservation_hashes_verified=len(config["preservation_hashes"]),
        cases=[dict(test=str(t),details=details) for t,details in result.failures+result.errors],
        dataset_usage="No raw dataset opened; synthetic inputs and frozen feature fixture only.",
        frontend_checks="HTTP retrieval and source wiring checked; browser rendering was not automated.")
    path=HERE/"reports/test_results.json"
    attempt=1
    while path.exists():
        attempt+=1
        path=HERE/f"reports/test_results_attempt{attempt}.json"
    with open(path,"x") as f:json.dump(summary,f,indent=2);f.write("\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
