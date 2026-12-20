"""Functional tests for native accounting, schema validation, and split isolation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from csv_workflow import (encode_target, fit_csv, fit_frame, load_bundle,
                          save_bundle, split_indices, validate_schema, write_predictions)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(814)
        x = rng.normal(size=160)
        mode = np.where(np.arange(160) % 2, "B", "A").astype(object)
        y = (x+.4*(mode == "B")+.1*rng.normal(size=160) > 0).astype(int).astype(str)
        x[::9] = np.nan
        mode[::13] = None
        self.frame = pd.DataFrame({"row": [f"r{i}" for i in range(160)],
            "temperature": x, "mode": mode, "label": y,
            "batch": np.repeat(np.arange(20), 8),
            "time": np.repeat(pd.date_range("2020-01-01", periods=80), 2)})
        self.schema = {"schema_version": 1, "name": "constructed_test_fixture", "row_id": "row",
            "target": {"name": "label", "labels": ["0", "1"]},
            "features": [{"name": "temperature", "type": "numeric", "unit": "degree C"},
                         {"name": "mode", "type": "categorical", "unit": "category"}],
            "split": {"strategy": "stratified", "test_fraction": .2, "seed": 42},
            "model": {"basis": "spline", "ridge": .01, "smooth": .01, "group": 0.},
            "explanation": {"class": "1", "reference": "0"}}

    def test_native_accounting_and_json_reload(self):
        model = fit_frame(self.frame.iloc[:120], self.schema)
        target = self.frame.iloc[120:]
        terms = model.components(target)
        np.testing.assert_allclose(model.scores(target), model.intercept_+terms.sum(1), atol=1e-12)
        np.testing.assert_allclose(terms[target.temperature.isna().to_numpy(), 0], 0., atol=0.)
        np.testing.assert_allclose(terms[target["mode"].isna().to_numpy(), 2], 0., atol=0.)
        state = model.map_.states_[0]
        self.assertAlmostEqual(state["location"], self.frame.temperature.iloc[:120].mean())
        self.assertAlmostEqual(state["missing_fraction"], self.frame.temperature.iloc[:120].isna().mean())
        before = json.dumps(model.map_.state(), sort_keys=True)
        extreme = target.copy(); extreme["temperature"] = 1e8
        model.predict_proba(extreme)
        self.assertEqual(before, json.dumps(model.map_.state(), sort_keys=True))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp)/"model.json"
            save_bundle(model, path)
            restored = load_bundle(path)
            np.testing.assert_array_equal(model.scores(target), restored.scores(target))
            np.testing.assert_array_equal(terms, restored.components(target))
            report = write_predictions(restored, target, Path(tmp)/"output")
            self.assertLess(report["audit"]["maximum_score_reconstruction_residual"], 1e-12)
            predictions = pd.read_csv(Path(tmp)/"output/predictions.csv")
            parts = pd.read_csv(Path(tmp)/"output/native_components.csv")
            summed = parts.groupby("row_id").contribution.sum()
            np.testing.assert_allclose(summed.loc[predictions.row_id], predictions.score_contrast, atol=1e-12)

    def test_group_and_time_isolation(self):
        y = encode_target(self.frame, self.schema)
        group = copy.deepcopy(self.schema)
        group["split"] = {"strategy": "group", "group_column": "batch", "test_fraction": .2, "seed": 3}
        train, test, excluded = split_indices(self.frame, group, y)
        self.assertFalse(set(self.frame.batch.iloc[train]).intersection(self.frame.batch.iloc[test]))
        self.assertEqual(len(excluded), 0)
        temporal = copy.deepcopy(self.schema)
        temporal["split"] = {"strategy": "time", "time_column": "time", "test_fraction": .2, "gap_rows": 3}
        train, test, excluded = split_indices(self.frame, temporal, y)
        self.assertLess(self.frame.time.iloc[train].max(), self.frame.time.iloc[test].min())
        self.assertEqual(len(excluded), 3)
        self.assertEqual(len(set(train)|set(test)|set(excluded)), len(self.frame))

    def test_rejects_leakage_and_unknown_categories(self):
        invalid = copy.deepcopy(self.schema)
        invalid["features"].append({"name": "label", "type": "numeric", "unit": "code"})
        with self.assertRaises(ValueError):
            validate_schema(invalid)
        invalid = copy.deepcopy(self.schema); invalid["model"]["smoth"] = .1
        with self.assertRaises(ValueError):
            validate_schema(invalid)
        model = fit_frame(self.frame, self.schema)
        unknown = self.frame.iloc[:1].copy(); unknown["mode"] = "C"
        with self.assertRaises(ValueError):
            model.predict_proba(unknown)

    def test_command_workflow_and_missing_state_report(self):
        frame = self.frame.copy()
        frame["temperature"] = frame.temperature.fillna(0.)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            tmp = Path(tmp)
            frame.to_csv(tmp/"input.csv", index=False)
            (tmp/"schema.json").write_text(json.dumps(self.schema))
            fitted = fit_csv(tmp/"input.csv", tmp/"schema.json", tmp/"fit")
            self.assertFalse(set(fitted["train_indices"]).intersection(fitted["test_indices"]))
            new = frame.iloc[:3].copy(); new.loc[new.index[0], "temperature"] = np.nan
            report = write_predictions(fitted["model"], new, tmp/"new")
            self.assertIn("temperature", report["audit"]["missing_states_not_observed_during_training"])


if __name__ == "__main__":
    unittest.main()
