"""Regression tests for section weighting and donor inference."""
import unittest

import numpy as np
import pandas as pd

from hith.statistics import donor_values, paired, inference
from hith.comparison import summarize, METRICS
from analysis.tables import aggregate


def fixture():
    return pd.DataFrame([
        dict(dataset="D", section=s, donor="a", verified=True, unit="u", protein=p,
             model="A", cells=2, support_hash="h", **dict.fromkeys(METRICS, v))
        for s, p, v in [("one", "x", 0.), ("one", "y", 0.), ("one", "z", 0.), ("two", "x", 1.)]
    ])


class TestStatistics(unittest.TestCase):
    def setUp(self):
        self.x = fixture()

    def test_single(self):
        self.assertEqual(summarize(self.x.iloc[:3], "donor").PCC.A, 0)

    def test_unbalanced(self):
        self.assertEqual(summarize(self.x, "task").PCC.A, .25)
        self.assertEqual(summarize(self.x, "section").PCC.A, .5)
        self.assertEqual(summarize(self.x, "donor").PCC.A, .5)
        self.assertEqual(aggregate(self.x, ["A"], "donor")[0].PCC.A, .5)

    def test_more_donors(self):
        x = pd.concat([self.x, self.x.iloc[-1:].assign(section="third", donor="b")])
        self.assertEqual(summarize(x, "donor").PCC.A, .75)

    def test_dataset(self):
        x = pd.concat([self.x, self.x.iloc[-1:].assign(dataset="E")], ignore_index=True)
        self.assertEqual(summarize(x, "donor").PCC.A, .75)
        self.assertEqual(summarize(x, "donor").sections_PCC.A, 3)

    def test_unknown(self):
        for name, flag in [(None, True), ("unknown", True), ("a", False)]:
            x = self.x.copy()
            x.loc[3, ["donor", "verified"]] = [name, flag]
            self.assertEqual(summarize(x, "donor").eligible_rows.A, 3)
        with self.assertRaises(ValueError):
            summarize(self.x.drop(columns="verified"), "donor")

    def test_conflict(self):
        self.x.loc[0, "donor"] = "b"
        with self.assertRaises(ValueError):
            summarize(self.x, "donor")

    def test_fold(self):
        with self.assertRaises(ValueError):
            summarize(pd.concat([self.x, self.x]), "donor")
        repeated = pd.concat([self.x, self.x.assign(unit="u2")], ignore_index=True)
        self.assertEqual(summarize(repeated, "donor").tasks_PCC.A, 2)
        self.assertEqual(summarize(repeated, "donor").sections_PCC.A, 2)

    def test_missing(self):
        self.x.loc[3, "PCC"] = np.nan
        self.x["MAE"] = np.nan
        s = summarize(self.x, "donor").loc["A"]
        self.assertEqual((s.sections_PCC, s.donors_PCC, s.donors_MAE, s.valid_PCC), (1, 1, 0, 3))
        self.assertEqual(s.PCC, 0)
        self.assertTrue(np.isnan(s.MAE))

    def test_pair(self):
        y = self.x.assign(model="B", PCC=0.)
        x = pd.concat([self.x, y])
        self.assertEqual(paired(x, "A", "B", "PCC").iloc[0], .5)
        y.loc[3, "support_hash"] = "other"
        self.assertEqual(paired(pd.concat([self.x, y]), "A", "B", "PCC").iloc[0], 0.)

    def test_empty_support(self):
        x = self.x.assign(cells=0)
        with self.assertRaises(ValueError):
            paired(pd.concat([x, x.assign(model="B")]), "A", "B", "MAE")

    def test_resample(self):
        self.assertEqual(donor_values(self.x, "PCC").iloc[0], .5)
        lo, hi, _, _ = inference([1., 1., 1.], "example")
        self.assertEqual((lo, hi), (1, 1))


if __name__ == "__main__":
    unittest.main()

