from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat

METHODS = ("Conventional", "Jekeli", "Proposed")


def sample():
    rings = []
    for latitude in range(-88, 89, 2):
        count = round(180 * np.cos(np.deg2rad(latitude)))
        rings.extend((latitude, j * 360 / count) for j in range(count))
    lat, lon = np.array(rings).T
    phi, lam = np.deg2rad([lat, lon])
    xyz = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
    rng = np.random.default_rng(42)

    def field():
        waves = rng.normal(size=(64, 3)) * np.geomspace(3, 30, 64)[:, None]
        return np.sin(waves @ xyz + rng.uniform(0, 2 * np.pi, (64, 1))).sum(axis=0) / 6

    height = 1800 * np.maximum(field(), 0) ** 1.4
    base = np.array([field(), field()]) * 5
    noise = np.array([field(), field()]) * (1 + height / 900)
    return np.column_stack(
        (
            np.arange(len(lat)),
            lat,
            lon,
            height,
            base.T,
            (base + noise / 1000).T,
            (base + noise / 1000 + base * 1e-6).T,
        )
    )


def load(path):
    data = loadmat(path)["Conventional_Jekeli_Proposed_xi_eta"] if path else sample()
    if (
        data.ndim != 2
        or data.shape[1] != 10
        or not np.isfinite(data).all()
        or not np.isrealobj(data)
    ):
        raise ValueError("Expected ten finite real columns")
    data = data.astype(float)
    data[:, 2] %= 360
    lat, counts = np.unique(data[:, 1], return_counts=True)
    if len(lat) < 2 or min(counts) < 3 or max(abs(lat)) > 90:
        raise ValueError("Expected latitude rings with at least three points each")
    if len(np.unique(data[:, 1:3], axis=0)) != len(data):
        raise ValueError("Duplicate coordinates")
    return data


@dataclass(frozen=True)
class Field:
    name: str
    values: np.ndarray

    def summary(self):
        y = self.values
        return y.min(), y.max(), y.mean(), y.std(ddof=1), np.sqrt(np.mean(y * y))


def comparisons(data):
    for offset, component in enumerate(("Xi", "Eta")):
        values = data[:, 4 + offset :: 2].T
        yield component, "arcsec", [Field(name, y) for name, y in zip(METHODS, values)]
        yield (
            component + " differences",
            "mas",
            [
                Field(
                    f"{METHODS[a]} minus {METHODS[b]}", (values[a] - values[b]) * 1000
                )
                for a, b in [(1, 0), (1, 2), (2, 0)]
            ],
        )


def interpolate(lat, lon, values, latitude, longitude):
    levels = np.unique(lat)
    rings = [np.flatnonzero(lat == level) for level in levels]
    result = np.full_like(latitude, np.nan, dtype=float)
    for row, line in enumerate(latitude):
        valid = np.isfinite(longitude[row]) & (line >= levels[0]) & (line <= levels[-1])
        if not valid.any():
            continue
        north = np.clip(np.searchsorted(levels, line[valid][0]), 1, len(levels) - 1)
        south = north - 1
        weight = (line[valid] - levels[south]) / (levels[north] - levels[south])

        def along(indices, targets=longitude[row, valid]):
            return np.interp(targets, lon[indices], values[indices], period=360)

        result[row, valid] = (1 - weight) * along(rings[south]) + weight * along(
            rings[north]
        )
    return result
