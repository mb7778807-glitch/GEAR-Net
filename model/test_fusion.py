"""Synthetic numerical checks. Run on a compute host."""
import unittest

import numpy as np
import pandas as pd

from model.fusion import build_history, calibrate, predict_components, select_history


class FrozenReadout(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"a":[1., 2., 3., 4., np.nan], "b":[3., 2., 1., np.nan, np.nan]})
        self.weather = {e: np.full((10, 2), v) for e, v in zip("abcd", [0., 1., 0., 1.])}
        self.x = np.array([0., 1., 3., 2.])
        self.zero = z = np.zeros(4)
        self.inputs = dict(g=self.x, h_original=z, h_old_raw=z, h_preserved=z,
                           e_weighted=z, history_available=np.ones(4, bool),
                           original_alpha=0., g_source_mean=1.5)

    def test_history_support(self):
        h, q, info = build_history(self.frame, self.weather, outer="c")
        np.testing.assert_equal(h["count"], [2, 2, 2, 1, 0])
        np.testing.assert_allclose(info["weights"], [1 / (1 + np.exp(-1)), 1 / (1 + np.exp(1))])
        self.assertEqual(h["old"][3], 0)
        self.assertGreater(h["preserved"][3], 0)
        self.assertEqual(h["preserved"][4], 0)
        np.testing.assert_allclose(q[3:], 0, atol=1e-14)
        self.assertLess(q[0], 0)

    def test_exclusions(self):
        for column in ("c", "d"):
            with self.assertRaises(ValueError):
                build_history(self.frame.assign(**{column: 500}), self.weather, outer="d", held="c")

    def test_no_history(self):
        d = dict(self.inputs, h_preserved=self.x + 3, history_available=np.zeros(4, bool))
        r = predict_components(**d, q_weighted=self.zero, parameters=dict(g=0., h=2., preserve=1))
        np.testing.assert_array_equal(r["prediction"], self.x)

    def test_order_and_eligibility(self):
        q = np.array([2., -4., 0., 2.])
        inner = [dict(held=e, inputs=self.inputs, contrast=q, observed=self.x + .25*q) for e in "abc"]
        target = dict(inputs=self.inputs, contrast=q)
        r = calibrate("d", inner, target)
        self.assertEqual(r["beta"], .25)
        self.assertTrue(r["fusion"]["fallback"])
        np.testing.assert_allclose(r["components"]["prediction"], self.x + .25*q)
        with self.assertRaises(ValueError):
            calibrate("d", inner, dict(target, observed=self.x))
        with self.assertRaises(ValueError):
            calibrate("a", inner, target)
        with self.assertRaises(ValueError):
            calibrate("d", [inner[0]]*3, target)
        cases = [dict(held=e, observed=self.x + .5*q, g=self.x, h_old_raw=q) for e in "abc"]
        self.assertEqual(select_history("d", cases)[0], .5)

    def test_centered_genetic_calibration(self):
        d = dict(self.inputs, h_preserved=self.x, history_available=np.array([1,1,1,0], bool))
        r = predict_components(**d, q_weighted=self.zero, parameters=dict(g=.5,h=.25,preserve=1))
        np.testing.assert_allclose(r["prediction"][:3], .75*self.x[:3]+.75)
        self.assertEqual(r["prediction"][-1], self.x[-1])


if __name__ == "__main__":
    unittest.main()
