"""Input readers shared by the 22-trait preprocessing scripts."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATASETS = Path(__file__).resolve().parents[1] / "datasets"


def samples(crop):
    table = pd.read_csv(DATASETS / crop / "samples.csv", dtype={"ID": str}, keep_default_na=False)
    table = table[["index0", "ID"]].sort_values("index0").reset_index(drop=True)
    if not np.array_equal(table.index0, np.arange(len(table))) or not table.ID.is_unique or table.ID.eq("").any():
        raise ValueError("Expected unique material IDs and contiguous indices")
    return table


def environment_order(crop):
    return pd.read_csv(DATASETS / crop / "weather.csv", usecols=["env"], dtype=str).env.unique().tolist()


def parquet_files(raw):
    files = sorted(raw.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet shards in {raw}")
    return files


def load_columns(raw, columns):
    return pd.concat([pd.read_parquet(path, columns=columns) for path in parquet_files(raw)], ignore_index=True)


def canonical_id(value: object) -> str:
    """Create IDs that survive the legacy model loader's underscore splitting."""
    text = str(value).strip().lower()
    return re.sub(r"[^a-z0-9.-]+", "", text)


def has_sequence(value: object) -> bool:
    return value is not None and not isinstance(value, float) and len(value) > 0


XLSX_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


RELS_NS = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


RID_KEY = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def col_index(cell_ref):
    letters = "".join(ch for ch in str(cell_ref) if ch.isalpha())
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def read_xlsx_first_sheet(path):
    with ZipFile(path) as zf:
        try:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in si.findall(".//a:t", XLSX_NS))
                for si in root.findall("a:si", XLSX_NS)
            ]
        except KeyError:
            shared = []

        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels.findall("rel:Relationship", RELS_NS)
        }
        sheet = wb.findall(".//a:sheet", XLSX_NS)[0]
        target = rid_to_target[sheet.attrib[RID_KEY]]
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        root = ET.fromstring(zf.read(target))

        rows = []
        for row in root.findall(".//a:sheetData/a:row", XLSX_NS):
            vals = {}
            max_col = -1
            for cell in row.findall("a:c", XLSX_NS):
                idx = col_index(cell.attrib.get("r", "A1"))
                max_col = max(max_col, idx)
                ctype = cell.attrib.get("t")
                node = cell.find("a:v", XLSX_NS)
                value = ""
                if ctype == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall(".//a:t", XLSX_NS))
                elif node is not None:
                    value = node.text or ""
                    if ctype == "s":
                        try:
                            value = shared[int(value)]
                        except Exception:
                            pass
                vals[idx] = value
            if max_col >= 0:
                rows.append([vals.get(i, "") for i in range(max_col + 1)])

    header = rows[0]
    data = []
    for row in rows[1:]:
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        data.append(row[: len(header)])
    return pd.DataFrame(data, columns=header)
