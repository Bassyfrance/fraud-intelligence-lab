"""Artificial model/threshold tests; no PaySim records."""
import unittest
import importlib.util
import numpy as np
import pandas as pd
from pipeline import stage2_development as m

class DevelopmentTests(unittest.TestCase):
    def test_holdout_blocked(self):
        for name in ['test','stress_test','unknown']:
            with self.assertRaisesRegex(RuntimeError,'Development-only'):
                m.get_data(name)

    def test_threshold_tie_and_confusion(self):
        y=np.array([1,0,0,1])
        scores=np.array([0.1,0.2,0.3,0.4])
        self.assertEqual(m.threshold(y,scores),0.4)
        d=m.measures(y,scores,0.4)
        self.assertEqual((d['tn'],d['fp'],d['fn'],d['tp']),(2,0,1,1))

    def test_artificial_models(self):
        rng=np.random.default_rng(42)
        X=pd.DataFrame({'type':np.where(np.arange(240)%2,'TRANSFER','CASH_OUT'),
                        'amount':rng.uniform(0,100000,240)})
        y=(X.amount>80000).to_numpy(dtype=np.int8)
        names=list(m.MODELS)
        if importlib.util.find_spec('xgboost') is None:
            names.remove('B4_xgboost')
        for name in names:
            with self.subTest(model=name):
                model,params=m.make_model(name,y[:200])
                model.fit(X.iloc[:200],y[:200])
                scores=m.scores(model,X.iloc[200:])
                t=m.threshold(y[200:],scores)
                d=m.measures(y[200:],scores,t)
                self.assertEqual(d['n'],40)
                self.assertEqual(model.named_steps['preprocess'].feature_names_in_.tolist(),m.INPUTS)
                self.assertEqual(d['tp']+d['fn'],int(y[200:].sum()))
                with self.assertRaisesRegex(RuntimeError,'Predictor schema'):
                    m.scores(model,X.iloc[200:].assign(step=1))

    @unittest.skipUnless(importlib.util.find_spec('xgboost'),'XGBoost unavailable')
    def test_xgboost_weight(self):
        y=np.array([0,0,0,1],dtype=np.int8)
        _,params=m.make_model('B4_xgboost',y)
        self.assertEqual(params['scale_pos_weight'],3.0)

if __name__=='__main__':
    unittest.main()
