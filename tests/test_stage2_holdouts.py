"""Synthetic tests against explicit hourly resampling and authorisation guard."""
import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from pipeline import stage2_holdouts as h

class HoldoutTests(unittest.TestCase):
    def test_unauthorised_holdout_blocked(self):
        for part in ['test','stress_test']:
            with self.assertRaisesRegex(RuntimeError,'not authorised'):
                h.get_data(part,metadata=True)

    def test_hourly_bootstrap(self):
        # Both classes in every hour, tied scores, one unobserved hour.
        y=np.array([0,1,0,1,0,1])
        s=np.array([.3,.8,.8,.8,.2,.5])
        step=np.array([1,1,2,2,4,4])
        actual=h.hourly_bootstrap_ap(y,s,step,1,4)
        rng=np.random.default_rng(42)
        values=[]
        for _ in range(1000):
            count=rng.multinomial(4,np.full(4,.25))
            idx=np.repeat(np.arange(len(y)),count[step-1])
            if len(np.unique(y[idx]))==2:
                values.append(average_precision_score(y[idx],s[idx]))
        self.assertEqual(actual['valid_replications'],len(values))
        self.assertAlmostEqual(actual['ci_lower'],np.percentile(values,2.5),places=12)
        self.assertAlmostEqual(actual['ci_upper'],np.percentile(values,97.5),places=12)

    def test_bootstrap_alignment(self):
        with self.assertRaisesRegex(RuntimeError,'alignment'):
            h.hourly_bootstrap_ap([0,1],[.1,.9],[1,5],1,4)

if __name__=='__main__':
    unittest.main()
