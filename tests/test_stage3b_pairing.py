import unittest
import numpy as np
from pipeline.stage3b_pairing import synthetic_oracle, cents
class PairingTests(unittest.TestCase):
    def test_original_matching_oracle(self):
        synthetic_oracle()
    def test_integer_cent_contract(self):
        np.testing.assert_array_equal(cents([1.23, 10000000.0]), [123, 1000000000])
        with self.assertRaises(RuntimeError):
            cents([1.234])
if __name__=='__main__':
    unittest.main()
