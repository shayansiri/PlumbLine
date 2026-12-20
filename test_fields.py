import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from fields import Field, comparisons, interpolate, load


class FieldTests(unittest.TestCase):
    def test_seam(self):
        lat = np.repeat([-30, 30], 3)
        lon = np.tile([0, 120, 240], 2)
        y = np.array([0, 1, 3, 2, 3, 5])
        values = interpolate(lat, lon, y, np.zeros((1, 2)), np.array([[-180, 180]]))
        np.testing.assert_allclose(values, [[3, 3]])

    def test_signed_units(self):
        data = np.zeros((3, 10))
        data[:, 6] = 0.002
        data[:, 4] = 0.005
        data[:, 7] = 0.003
        _xi, dx, _eta, de = list(comparisons(data))
        np.testing.assert_allclose(dx[2][0].values, -3)
        np.testing.assert_allclose(de[2][0].values, 3)

    def test_statistics(self):
        np.testing.assert_allclose(
            Field("Xi", np.array([-2.0, 0, 2])).summary(), [-2, 2, 0, 2, np.sqrt(8 / 3)]
        )

    def test_duplicate_longitudes(self):
        data = load(None)
        data[1, 2] = data[0, 2] + 360
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.mat"
            savemat(path, {"Conventional_Jekeli_Proposed_xi_eta": data})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load(path)
