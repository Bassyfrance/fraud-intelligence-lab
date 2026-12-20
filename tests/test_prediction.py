
"""Automated tests using artificial transactions only."""

import json
import shutil
import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction import (

    FrozenFraudModel,

    PROJECT_ROOT,

    FROZEN_THRESHOLD,

    EXPECTED_MODEL_SHA256,

    sha256_file,

    apply_threshold,

    preprocess

)


class PredictionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.model = FrozenFraudModel()

        cls.fixture = pd.read_csv(

            PROJECT_ROOT

            / "tests"

            / "synthetic_inference_fixture.csv",

            float_precision="round_trip"

        )

        cls.inputs = cls.fixture[

            ["type", "amount"]

        ].copy()

    def test_01_model_fingerprint(self):

        self.assertEqual(

            sha256_file(
                self.model.model_path
            ),

            EXPECTED_MODEL_SHA256
        )

    def test_02_preprocessing_order(self):

        inputs = pd.DataFrame({

            "type": ["CASH_OUT", "TRANSFER"],

            "amount": [100.0, 200.0]
        })

        expected = np.array([

            [1.0, 0.0, 100.0],

            [0.0, 1.0, 200.0]

        ])

        np.testing.assert_array_equal(

            preprocess(inputs),

            expected
        )

    def test_03_exact_regression_scores(self):

        actual = self.model.predict(

            self.inputs

        )["model_score"].to_numpy()

        expected = self.fixture[

            "model_score"

        ].to_numpy()

        np.testing.assert_array_equal(

            actual,

            expected
        )

    def test_04_exact_regression_alerts(self):

        actual = self.model.predict(

            self.inputs

        )["alert"].astype(int).to_numpy()

        expected = self.fixture[

            "alert"

        ].astype(int).to_numpy()

        np.testing.assert_array_equal(

            actual,

            expected
        )

    def test_05_single_vs_batch_prediction(self):

        batch = self.model.predict(
            self.inputs
        )

        for row, reference in zip(

            self.inputs.itertuples(index=False),

            batch.itertuples(index=False)

        ):

            single = self.model.predict_one(

                row.type,

                float(row.amount)

            )

            self.assertEqual(

                single["model_score"],

                float(reference.model_score)
            )

            self.assertEqual(

                single["alert"],

                bool(reference.alert)
            )

    def test_06_repeated_inference(self):

        first = self.model.predict(
            self.inputs
        )

        second = self.model.predict(
            self.inputs
        )

        pd.testing.assert_frame_equal(
            first,
            second,
            check_exact=True
        )

    def test_07_threshold_boundary(self):

        threshold = FROZEN_THRESHOLD

        scores = np.array([

            np.nextafter(threshold, -np.inf),

            threshold,

            np.nextafter(threshold, np.inf)

        ])

        np.testing.assert_array_equal(

            apply_threshold(scores),

            np.array([False, True, True])
        )

    def test_08_unsupported_type(self):

        with self.assertRaises(ValueError):

            self.model.predict_one(
                "PAYMENT",
                1000.0
            )

    def test_09_negative_amount(self):

        with self.assertRaises(ValueError):

            self.model.predict_one(
                "CASH_OUT",
                -1.0
            )

    def test_10_missing_amount(self):

        with self.assertRaises(ValueError):

            self.model.predict_one(
                "TRANSFER",
                np.nan
            )

    def test_11_infinite_amount(self):

        with self.assertRaises(ValueError):

            self.model.predict_one(
                "TRANSFER",
                np.inf
            )

    def test_12_non_numeric_amount(self):

        with self.assertRaises(ValueError):

            self.model.predict_one(
                "TRANSFER",
                "invalid"
            )

    def test_13_boolean_amount(self):

        with self.assertRaises(ValueError):

            self.model.predict_one(
                "CASH_OUT",
                True
            )

    def test_14_additional_feature(self):

        frame = pd.DataFrame({

            "type": ["CASH_OUT"],

            "amount": [100.0],

            "step": [1]
        })

        with self.assertRaises(ValueError):

            self.model.predict(frame)

    def test_15_empty_input(self):

        frame = pd.DataFrame(

            columns=["type", "amount"]

        )

        with self.assertRaises(ValueError):

            self.model.predict(frame)

    def test_16_modified_model_rejected(self):

        with tempfile.TemporaryDirectory() as directory:

            target = Path(directory)

            shutil.copyfile(

                self.model.model_directory

                / "model_metadata.json",

                target / "model_metadata.json"
            )

            content = self.model.model_path.read_bytes()

            # Modify only an isolated temporary copy.
            (target / "xgboost_v1.json").write_bytes(

                content + b" "

            )

            with self.assertRaises(RuntimeError):

                FrozenFraudModel(target)

    def test_17_modified_threshold_rejected(self):

        with tempfile.TemporaryDirectory() as directory:

            target = Path(directory)

            shutil.copyfile(

                self.model.model_path,

                target / "xgboost_v1.json"
            )

            metadata = dict(
                self.model.metadata
            )

            metadata["frozen_threshold"] = 0.5

            (target / "model_metadata.json").write_text(

                json.dumps(metadata),

                encoding="utf-8"
            )

            with self.assertRaises(RuntimeError):

                FrozenFraudModel(target)

    def test_18_original_model_unchanged(self):

        self.assertEqual(

            sha256_file(
                self.model.model_path
            ),

            EXPECTED_MODEL_SHA256
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
