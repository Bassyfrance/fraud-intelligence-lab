"""Artificial-data-only tests; no real data, no holdout access."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util
import numpy as np
import pandas as pd
from scipy.special import expit
from pipeline import stage3a_shap as s
from pipeline.stage2_development import make_model

class ShapTests(unittest.TestCase):
    def test_amount_bands(self):
        a=pd.Series([0,1,100,100.01,1000,10000,100000,1000000,1000000.01,9999999.99,10000000,10000000.01])
        self.assertEqual(list(s.amount_band(a)),[s.LABELS[i] for i in [0,1,1,2,2,3,4,5,6,6,7,8]])

    def test_diagnostic_denominators_and_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for n in ['02_validation','03_treeshap','04_diagnostics']:
                (root/n).mkdir()
            v=pd.DataFrame({'source_row_id':[2,1,3,4,5,6],
              'type':['TRANSFER','TRANSFER','CASH_OUT','CASH_OUT','TRANSFER','TRANSFER'],
              'amount':[50,50,10000000,10000000,150,200],
              'isFraud':[1,1,1,0,0,0],'score':[.5,.5,.999,.99,.1,.2],
              'outcome':['FN','FN','TP','FP','TN','TN'],
              'representative':[True]*6,'diagnostic':[True]*6,'exact10m':[False,False,True,True,False,False]})
            v.to_csv(root/'02_validation'/'validation_verified.csv',index=False)
            q=v.assign(shap_type=0.1,shap_amount=0.2,shap_cashout=0.1,shap_transfer=0.,base=0.,raw_margin=.3)
            q.to_csv(root/'03_treeshap'/'shap_values.csv',index=False)
            with patch.object(s,'RUN',root,create=True):
                s.diagnostics(root/'04_diagnostics')
            err=pd.read_csv(root/'04_diagnostics'/'amount_type_errors.csv')
            self.assertEqual(int(err.n.sum()),6)
            self.assertEqual(int(err.fraud.sum()),3)
            self.assertEqual(int(err.tp.sum()),1)
            self.assertEqual(int(err.fn.sum()),2)
            cases=pd.read_csv(root/'04_diagnostics'/'local_cases.csv')
            self.assertEqual(int(cases.loc[cases.outcome.eq('FN'),'source_row_id'].iloc[0]),1)

    @unittest.skipUnless(importlib.util.find_spec('xgboost'),'Native XGBoost required for this test')
    def test_native_treeshap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'02_validation').mkdir()
            (root/'03_treeshap').mkdir()
            X=pd.DataFrame({'type':['CASH_OUT','TRANSFER']*60,'amount':np.arange(120)*1000.})
            y=np.array([int(i%7==0 or i%11==0) for i in range(120)])
            model,_=make_model('B4_xgboost',y)
            model.fit(X,y)
            model_path=root/'artificial.joblib'
            import joblib
            joblib.dump(model,model_path)
            q=X.assign(score=model.predict_proba(X)[:,1].astype(float),representative=True,diagnostic=True,exact10m=False)
            q.to_csv(root/'02_validation'/'validation_verified.csv',index=False)
            with patch.object(s,'RUN',root,create=True),patch.object(s,'MODEL',model_path,create=True),patch.object(s,'PROTOCOL',{'method':'Native TreeSHAP artificial test'},create=True),patch.object(s,'get_model',return_value=model),patch.object(s,'verify_binding'):
                s.treeshap(root/'03_treeshap')
            v=pd.read_csv(root/'03_treeshap'/'shap_values.csv')
            np.testing.assert_allclose(v.base+v.shap_type+v.shap_amount,v.raw_margin,rtol=1e-5,atol=2e-4)
            np.testing.assert_allclose(expit(v.raw_margin),v.score,rtol=0,atol=2e-6)

if __name__=='__main__':
    unittest.main()
