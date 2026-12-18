"""Load allele dosage blocks in sample order, with per-file verification."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import numpy as np

from .inputs import compute_pc_features


def check_digest(path, expected):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def load_matrix(study, view, root="datasets", *, verify_only=False):
    """Return materials by markers, or verify one block at a time without assembly."""
    if view not in {"position", "marker"}:
        raise ValueError("Expected position or marker")
    folder = Path(root) / study.crop
    directory = folder / "genotypes"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["crop"] != study.crop or manifest["orientation"] != "markers_by_material":
        raise ValueError("Invalid matrix metadata")
    sample_path = folder / "samples.csv"
    check_digest(sample_path, manifest["material_ids_sha256"])
    with sample_path.open(encoding="utf-8") as f:
        if [r["ID"].strip().lower() for r in csv.DictReader(f)] != list(study.ids):
            raise ValueError("Genotype row order differs from the study index")
    info = manifest["views"][view]
    n, m = info["materials"], info["markers"]
    if n != len(study.ids) or m < 1:
        raise ValueError("Invalid matrix dimensions")
    markers = directory / info["annotations"]
    check_digest(markers, info["annotations_sha256"])
    with gzip.open(markers, "rt", encoding="utf-8-sig", newline="") as f:
        if sum(1 for _ in csv.DictReader(f)) != m:
            raise ValueError("Annotation count differs from the number of markers")
    matrix = None if verify_only else np.empty((n, m), dtype=np.float32)
    cursor = 0
    for part in info["parts"]:
        a, b = part["start"], part["stop"]
        if cursor != a or not a < b <= m:
            raise ValueError("Noncontiguous marker blocks")
        path = directory / part["path"]
        check_digest(path, part["sha256"])
        with np.load(path, allow_pickle=False) as data:
            x = data["dosage"]
            if x.dtype != np.float32 or x.shape != (b-a, n) or not np.isfinite(x).all():
                raise ValueError(f"Invalid dosage block {path}")
            if matrix is not None:
                matrix[:, a:b] = x.T
        cursor = b
    if cursor != m:
        raise ValueError("Incomplete marker coverage")
    return matrix


def study_views(study, root="datasets"):
    """Assemble both marker views and rebuild the whole-cohort PC projection."""
    pos = load_matrix(study, "position", root)
    marker = load_matrix(study, "marker", root)
    pc, _ = compute_pc_features(marker)
    return pos, marker, pc


if __name__ == "__main__":
    from .inputs import load_crop
    for crop in ["apple", "faba", "rice", "wheat", "maize"]:
        study = load_crop(crop)
        for name in ("position", "marker"):
            load_matrix(study, name, verify_only=True)
            print(f"Verified {crop} {name}", flush=True)
