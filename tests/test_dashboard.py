"""Dashboard regression and smoke tests; artificial inputs only."""
import unittest
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from app.evidence import ROOT, load_reports, champion_row, type_diagnostics, per_100k, verified_path
from app.inference import read_csv_bytes, explain, artificial_grid, scenario_counts, MAX_ROWS
from src.prediction import FrozenFraudModel, FROZEN_THRESHOLD, EXPECTED_MODEL_SHA256

class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=load_reports()

    def test_original_model_digest(self):
        self.assertEqual(hashlib.sha256((ROOT/"models/xgboost_v1.json").read_bytes()).hexdigest(),EXPECTED_MODEL_SHA256)

    def test_evidence_counts(self):
        self.assertEqual(int(self.r["partition_distribution"].total.sum()),2770409)
        self.assertEqual(int(self.r["audit_integrity"].iloc[0].rows),6362620)
        for _,x in self.r["baseline_metrics"].iterrows():
            self.assertEqual(x.tp+x.fn,x.fraud)
            self.assertEqual(x.tp+x.fn+x.fp+x.tn,x.n)
            self.assertAlmostEqual((x.tp+x.fp)/x.n,x.alert_rate)

    def test_archived_operating_points(self):
        a,b=champion_row(self.r,"test"),champion_row(self.r,"stress_test")
        self.assertEqual((a.tp,a.fp,a.fn),(144,30,678))
        self.assertEqual((b.tp,b.fp,b.fn),(624,3,3000))
        self.assertAlmostEqual(per_100k(a),33.15075017861)
        self.assertAlmostEqual(a.threshold,FROZEN_THRESHOLD,places=15)
        self.assertGreater(b.alert_rate/a.alert_rate,12)

    def test_diagnostic_type_counts(self):
        q=type_diagnostics(self.r).set_index("type")
        self.assertEqual((q.loc["TRANSFER","fraud"],q.loc["TRANSFER","tp"]),(244,0))
        self.assertEqual((q.loc["CASH_OUT","fraud"],q.loc["CASH_OUT","tp"]),(244,81))

    def test_allowlist(self):
        with self.assertRaises(ValueError): verified_path("data/raw.csv")

class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model=FrozenFraudModel()

    def test_csv_valid(self):
        data=read_csv_bytes(b"type,amount\nCASH_OUT,1.20\nTRANSFER,0\n")
        self.assertEqual(list(data.columns),["type","amount"])
        self.assertEqual(len(data),2)
        self.assertEqual(len(self.model.predict(data)),2)

    def test_csv_rejects_invalid(self):
        invalid=[b"",b"type,amount,account\nCASH_OUT,1,x\n",b"amount,type\n1,CASH_OUT\n",
                 b"type,amount\nPAYMENT,1\n",b"type,amount\nTRANSFER,nan\n",b"type,amount\nTRANSFER,-1\n",
                 b"type,amount\nTRANSFER,100000001\n",b"type,amount\nTRANSFER,true\n",
                 b"type,amount\nTRANSFER,1,2\n",b"type,amount\n",b"x"*262145,
                 b"type,amount\n"+b"TRANSFER,1\n"*(MAX_ROWS+1)]
        for x in invalid:
            with self.assertRaises(ValueError):read_csv_bytes(x)

    def test_explanation_fixture(self):
        fixture=pd.read_csv(verified_path("tests/synthetic_inference_fixture.csv"),float_precision="round_trip")
        for t in fixture.itertuples():
            result=explain(self.model,t.type,t.amount)
            self.assertAlmostEqual(result["model_score"],t.model_score,places=7)
            self.assertEqual(result["alert"],bool(t.alert))
            self.assertAlmostEqual(result["base"]+result["type_shap"]+result["amount_shap"],result["margin"],places=4)

    def test_grid_frozen_decisions(self):
        g=artificial_grid(self.model)
        self.assertSetEqual(set(g.type),{"TRANSFER","CASH_OUT"})
        self.assertTrue(np.array_equal(g.alert,g.model_score>=FROZEN_THRESHOLD))
        self.assertEqual(scenario_counts(g.model_score,FROZEN_THRESHOLD),(int(g.alert.sum()),len(g)))
        self.assertEqual(scenario_counts(g.model_score,0),(len(g),len(g)))

class AppSmokeTests(unittest.TestCase):
    def test_entrypoint(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(ROOT/"app/streamlit_app.py"),default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(at.title[0].value,"Fraud intelligence overview")

    def test_all_pages(self):
        from streamlit.testing.v1 import AppTest
        for page in ("overview","assessment","evaluation","integrity"):
            with self.subTest(page=page):
                at=AppTest.from_string(f"from app.pages.{page} import render\nrender()",default_timeout=60).run()
                self.assertFalse(at.exception)
                self.assertFalse(at.error)
                self.assertTrue(len(at.title)>0)

    def test_interactive_assessment(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_string("from app.pages.assessment import render\nrender()",default_timeout=60).run()
        at.selectbox[0].set_value("TRANSFER")
        at.number_input[0].set_value(162756.90)
        button=next(b for b in at.button if b.label=="Assess transaction")
        button.click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertTrue(any("0/244" in w.value for w in at.warning))
        self.assertTrue(any(m.label=="Model score" for m in at.metric))
