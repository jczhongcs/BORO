"""Read the individual tabular blocks of the submitted Source Data workbook."""
from pathlib import Path
import os

import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/source/NC_Source_Data.xlsx"


def blocks(sheet, headings, source=SOURCE):
    """Read a block when its first header matches, stopping at a blank row."""
    book = load_workbook(source, data_only=True, read_only=True)
    try:
        rows = list(book[sheet].values)
    finally:
        book.close()
    frames = []
    for i, row in enumerate(rows):
        if not row or row[0] not in headings:
            continue
        width = max(j for j, cell in enumerate(row) if cell is not None) + 1
        header = row[:width]
        if None in header or len(header) != len(set(header)):
            raise ValueError(f"Invalid table header on {sheet} row {i + 1}")
        records = []
        for j in range(i + 1, len(rows)):
            if all(v is None for v in rows[j]):
                break
            records.append(rows[j][:width])
        frames.append(pd.DataFrame(records, columns=header))
    return frames


def save_figure(fig, stem):
    """Keep generated graphics separate from the input workbook."""
    output = Path(os.environ.get("BORO_FIGURE_OUTPUT", ROOT / "results/figures"))
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=300)
