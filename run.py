from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from docx import Document
from docx.shared import Pt

import charts
from fields import comparisons, load


def add_table(doc, label, unit, fields):
    doc.add_heading(f"{label} in {unit}", level=2)
    table = doc.add_table(rows=1, cols=6)
    table.style = "Light Shading Accent 1"
    for column, width in zip(table.columns, [132, 65, 65, 65, 65, 65]):
        column.width = Pt(width)
    for cell, key in zip(
        table.rows[0].cells, ["Method", "Min", "Max", "Mean", "STD", "RMS"]
    ):
        cell.text = key
    for field in fields:
        cells = table.add_row().cells
        cells[0].text = field.name
        for cell, number in zip(cells[1:], field.summary()):
            cell.text = f"{number:.6g}"


def render(data, folder, demo):
    folder.mkdir(exist_ok=True, parents=True)
    doc = Document()
    doc.styles["Normal"].font.size = Pt(9)
    doc.add_heading("Vertical deflection", 0)
    doc.add_paragraph(
        f"{len(data)} points" + (" from a synthetic example" if demo else "")
    )
    lat, lon, h = data[:, 1:4].T
    limits = np.linspace(h.min(), max(h.max(), h.min() + 1), 9)
    for points, title in [(False, "Ellipsoidal height"), (True, "Height samples")]:
        charts.world(
            folder / (title.replace(" ", "") + ".png"),
            lat,
            lon,
            h,
            title,
            "m",
            limits,
            points,
        )
    for label, unit, fields in comparisons(data):
        add_table(doc, label, unit, fields)
        span = max(max(abs(f.values)) for f in fields) or 1
        for field in fields:
            scale = (max(abs(field.values)) or 1) if unit == "mas" else span
            ticks = scale * np.array([-1, -0.5, -0.2, -0.05, 0, 0.05, 0.2, 0.5, 1])
            title = label.split()[0] + "   " + field.name
            name = title.replace(" ", "")
            charts.world(
                folder / (name + ".png"), lat, lon, field.values, title, unit, ticks
            )
            charts.scatter(
                folder / (name + "ByHeight.png"), h, field.values, title, unit
            )
    doc.save(folder / "Tables.docx")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    render(load(args.file), args.out, args.file is None)
