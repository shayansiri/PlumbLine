from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pyproj
import shapefile
from matplotlib import colors as mc
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
from PIL import Image

from fields import interpolate


def features(layer):
    path = Path(__file__).parent / f"ne_50m_{layer}.zip"
    with shapefile.Reader(str(path)) as reader:
        yield from reader.iterShapes()


P = pyproj.Proj("+proj=moll +R=1")
R = 2**0.5


def proj(x, y):
    u, v = P(x, y)
    return np.column_stack((u, v)) / R


lines = []
for layer, col, w in [
    ("coastline", "#192c37", 0.36),
    ("admin_0_boundary_lines_land", "#353541", 0.24),
    ("lakes", "#165683", 0.31),
]:
    parts = []
    for s in features(layer):
        q = proj(*np.asarray(s.points).T)
        for a, b in zip(s.parts, list(s.parts[1:]) + [len(q)]):
            for line in np.split(
                q[a:b], np.where(np.abs(np.diff(q[a:b, 0])) > 0.3)[0] + 1
            ):
                if len(line) > 1:
                    parts.append(line)
    lines.append((parts, col, w))
grids = [
    proj(np.full(301, l), np.linspace(-90, 90, 301)) for l in range(-120, 121, 60)
] + [proj([-180, 180], [l, l]) for l in range(-60, 61, 30)]


@lru_cache(maxsize=1)
def coordinates():
    u = np.linspace(-1.999, 1.999, 2000)
    v = np.linspace(-0.999, 0.999, 1000)
    return P(*np.meshgrid(u * R, v * R), inverse=True)


ink = "#172c3c"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 9,
    }
)


def save(f, path):
    buf = BytesIO()
    f.savefig(buf, dpi=300, facecolor="white")
    plt.close(f)
    im = Image.open(buf).convert("RGB").quantize(256, dither=Image.Dither.NONE)
    im.save(path, optimize=True, dpi=(300, 300))


def world(path, lat, lon, y, title, unit, ticks, points=False):
    longitude, latitude = coordinates()
    f = plt.figure(figsize=(8, 5.08))
    ax = f.add_axes([0.055, 0.165, 0.89, 0.701])
    ax.set(xlim=(-2, 2), ylim=(-1, 1))
    ax.axis("off")
    edge = Ellipse((0, 0), 4, 2, facecolor="#f6f7f8", edgecolor=ink, lw=0.6, zorder=0)
    ax.add_patch(edge)
    if unit == "m":
        colors = [
            "#184d88",
            "#378fc0",
            "#92cddd",
            "#d2ebe8",
            "#218554",
            "#8dc559",
            "#e0db72",
            "#efb65c",
            "#d88042",
            "#9b4e2f",
            "#745455",
            "#c0babe",
            "#ffffff",
        ]
    else:
        colors = [
            "#372865",
            "#304d99",
            "#207caf",
            "#47adbf",
            "#92d5d6",
            "#d3ede6",
            "#fff9ec",
            "#fbe3ad",
            "#f9b36b",
            "#ea7647",
            "#c63b36",
            "#912039",
            "#551633",
        ]
    cm = mc.LinearSegmentedColormap.from_list("geo", colors, N=(len(ticks) - 1) * 2)
    norm = mc.BoundaryNorm(
        np.interp(np.arange(2 * len(ticks) - 1) / 2, np.arange(len(ticks)), ticks),
        cm.N,
        clip=True,
    )

    if points:
        from matplotlib.collections import PolyCollection

        edge.set_facecolor("#d5e8f1")
        for layer, fill in [("land", "#fffdf6"), ("lakes", "#d5e8f1")]:
            shapes = []
            for shape in features(layer):
                q = proj(*np.asarray(shape.points).T)
                for a, b in zip(shape.parts, list(shape.parts[1:]) + [len(q)]):
                    shapes.append(q[a:b])
            ax.add_collection(
                PolyCollection(shapes, facecolor=fill, edgecolor="none", zorder=0.3)
            )
        art = ax.scatter(
            *proj((lon + 180) % 360 - 180, lat).T,
            c=y,
            s=4.8,
            cmap=cm,
            norm=norm,
            lw=0,
            zorder=1,
        )
        art.set_clip_path(edge)
    else:
        art = ax.imshow(
            interpolate(lat, lon, y, latitude, longitude),
            extent=(-2, 2, -1, 1),
            origin="lower",
            cmap=cm,
            norm=norm,
            interpolation="nearest",
        )
        art.set_clip_path(edge)
    ax.add_collection(
        LineCollection(
            grids, colors=ink, lw=0.28, alpha=0.42, linestyles="dashed", zorder=2
        )
    )
    for parts, c, w in lines:
        ax.add_collection(LineCollection(parts, colors=c, lw=w, zorder=3))
    ax.add_patch(Ellipse((0, 0), 4, 2, fill=False, edgecolor=ink, lw=0.62, zorder=4))
    for b in [-60, -30, 0, 30, 60]:
        a, r = proj([-180], [b])[0]
        ax.text(
            a - 0.045,
            r,
            str(abs(b)) + "°" + ("N" if b > 0 else "S" if b < 0 else ""),
            ha="right",
            va="center",
            fontsize=8,
        )
    for l in [-120, -60, 0, 60, 120]:
        a, r = proj([l], [0])[0]
        ax.text(
            a,
            r,
            str(abs(l)) + "°" + ("E" if l > 0 else "W" if l < 0 else ""),
            ha="center",
            va="center",
            fontsize=6.7,
            bbox={"facecolor": "white", "alpha": 0.8, "pad": 0.8, "edgecolor": "none"},
        )
    f.text(0.5, 0.943, title, ha="center", size=13, weight="semibold")
    f.text(
        0.5,
        0.897,
        "Mollweide projection   •   "
        + (
            f"{len(y)} sample points"
            if points
            else f"Interpolated from {len(y)} points"
        )
        + "   •   "
        + unit,
        ha="center",
        size=9,
        color="#435865",
    )
    cb = f.colorbar(
        art,
        cax=f.add_axes([0.112, 0.088, 0.776, 0.034]),
        orientation="horizontal",
        ticks=ticks,
        spacing="uniform",
    )
    cb.ax.set_xticklabels([f"{t:.2g}" for t in ticks])
    cb.ax.tick_params(length=2.3, labelsize=8)
    cb.outline.set_linewidth(0.45)
    save(f, path)


def scatter(path, h, y, title, unit):
    f, axes = plt.subplots(
        1,
        1 if unit == "arcsec" else 2,
        figsize=(7, 4) if unit == "arcsec" else (9, 4.4),
        squeeze=False,
    )
    f.subplots_adjust(
        left=0.118,
        bottom=0.18,
        right=0.97,
        top=0.81 if unit == "mas" else 0.85,
        wspace=0.31,
    )
    f.suptitle(title, y=0.966, fontsize=12, weight="semibold")
    for j, ax in enumerate(axes[0]):
        if unit == "mas":
            lim = max(np.quantile(abs(y), 0.95), 1e-12)
            mask = abs(y) <= lim if j else np.ones(len(y), bool)
            ax.set_title(
                f"Full range  ·  {len(h)} points"
                if not j
                else f"Near zero  ·  {mask.sum()} points",
                size=9,
                color="#435865",
            )
            if j:
                ax.set_ylim(-lim * 1.03, lim * 1.03)
        else:
            mask = np.ones(len(y), bool)
        ax.scatter(
            h[mask],
            y[mask],
            c=np.where(y[mask] >= 0, "#ba4228", "#145f99"),
            s=3.8,
            alpha=0.55,
            lw=0,
        )

        ax.axhline(0, color=ink, lw=0.5, zorder=0.8)
        ax.set_axisbelow(True)
        ax.grid(color="#d6dfe3", lw=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlabel="Ellipsoidal height  h  (m)")
        if not j:
            ax.set_ylabel(unit)
        ax.tick_params(labelsize=8)
        if j and lim < 0.001:
            ax.ticklabel_format(
                axis="y", style="sci", scilimits=(0, 0), useMathText=True
            )
    save(f, path)
