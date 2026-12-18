"""Data-only checks. No neural model, prediction or genotype data required."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from .inputs import align_matrix, load_crop, load_views

ROOT = Path(__file__).resolve().parents[1] / "datasets"


class TestInputs(unittest.TestCase):
    def test_released_tables(self):
        paths = sorted(ROOT.glob("*/phenotypes.csv"))
        self.assertTrue(paths)
        for path in paths:
            crop = path.parent.name
            with self.subTest(crop=crop):
                data = load_crop(crop, root=ROOT)
                self.assertTrue(data.tasks and data.daily)
                self.assertEqual(len(data.ids), len(data.fit) + len(data.valid) + len(data.test))

    def test_matrix_alignment(self):
        data = load_crop("rice", fold=2, root=ROOT)
        ids = data.ids.astype(str)[::-1].copy()
        values = np.arange(len(ids) * 2, dtype=np.float32).reshape(-1, 2)
        with self.assertRaises(ValueError):
            align_matrix(values[:-1], ids[:-1], data)
        with self.assertRaises(ValueError):
            align_matrix(values, [ids[0]] * len(ids), data)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("position_thinned_40k", "variance_top80k"):
                view = root / directory
                view.mkdir()
                np.save(view / "samples.npy", ids)
                np.save(view / "final_model_input.npy", values)
                (view / "selected_snps.csv").write_text("snp\nx\ny\n")
            np.savez(root / "pc.npz", ids=ids, values=values)
            for matrix in load_views(data, root, pc_file=root / "pc.npz"):
                np.testing.assert_array_equal(matrix, values[::-1])


if __name__ == "__main__":
    unittest.main()
