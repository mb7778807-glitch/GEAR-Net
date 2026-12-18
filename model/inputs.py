"""Load the aligned five-crop panel and marker views."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .protocols import check_split


@dataclass
class CropData:
    crop: str
    ids: np.ndarray
    frame: pd.DataFrame
    tasks: list
    envs: list
    daily: dict
    channels: list
    fit: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    fold: int

    @property
    def model_crop(self):
        return "rice_inia_tj" if self.crop == "rice" else self.crop


def clean_id(value, crop):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip().lower()
    if crop == "faba":
        text = re.sub(r"[^a-z0-9.-]+", "", text)
    elif crop == "maize":
        text = text.split(":")[0].split("_")[0].replace(".rlt.bin", "").strip()
    if not text:
        raise ValueError("Empty sample ID")
    return text


def _ids(values, crop):
    ids = pd.Index([clean_id(x, crop) for x in values])
    if not ids.is_unique:
        raise ValueError("Duplicate normalized material ID")
    return ids


def load_crop(crop, fold=1, root="datasets"):
    """Read one M1 fold and the complete task and weather inventories."""
    if crop not in {"apple", "faba", "maize", "rice", "wheat"} or fold not in range(1, 6):
        raise ValueError("Unknown crop or M1 fold")
    root = Path(root)
    processed = root / crop
    frame = pd.read_csv(processed / "phenotypes.csv", dtype={"ID": str},
                        keep_default_na=False, na_values=[""])
    if frame["ID"].isna().any():
        raise ValueError("Missing ID")
    frame = frame.sort_values("index0")
    if not np.array_equal(frame.pop("index0").to_numpy(), np.arange(len(frame))):
        raise ValueError("Phenotype row key must be contiguous and zero-based")
    frame.index = _ids(frame.pop("ID"), crop)
    frame.index.name = "ID"
    frame = frame.apply(pd.to_numeric, errors="raise")
    ids = frame.index.to_numpy()
    reference = pd.read_csv(processed / "samples.csv", dtype={"ID": str}, keep_default_na=False)
    if not np.array_equal(ids, _ids(reference.ID, crop).to_numpy()):
        raise ValueError("Sample order mismatch between genotypes and phenotypes")
    splits = pd.read_csv(root / "splits" / "m1.csv")
    subset = splits.loc[splits.crop == crop].sort_values("index0")
    if not np.array_equal(subset.index0.to_numpy(), np.arange(len(frame))):
        raise ValueError("M1 material indices do not match phenotype row keys")
    roles = subset[f"fold_{fold}"].to_numpy()
    if set(roles) != {"fit", "valid", "test"}:
        raise ValueError("Unrecognized or incomplete M1 fold")
    fit, valid, test = (np.flatnonzero(roles == role) for role in ("fit", "valid", "test"))
    check_split(fit, valid, len(ids), test)

    weather = pd.read_csv(processed / "weather.csv", dtype={"env": str})
    weather["date"] = pd.to_datetime(weather.date, errors="raise")
    if weather[["env", "date"]].isna().any().any() or weather.duplicated(["env", "date"]).any():
        raise ValueError("Missing or duplicate environment-day key")
    channels = [k for k in weather if k not in ("env", "date")]
    daily = {env: rows.sort_values("date")[channels].to_numpy(np.float32)
             for env, rows in weather.groupby("env", sort=False)}
    envs = list(daily)
    if len({len(a) for a in daily.values()}) != 1:
        raise ValueError("Grouped encoding requires equal daily sequence lengths")

    # Export order preserves trait order and the first occurrence of each environment.
    traits = []
    for col in frame:
        matches = [e for e in envs if col.endswith("_" + e)]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or missing environment for {col}")
        trait = col[:-(len(matches[0]) + 1)]
        if trait not in traits:
            traits.append(trait)
    tasks = []
    for env in envs:
        for trait in traits:
            col = f"{trait}_{env}"
            if col in frame and (crop != "rice" or np.isfinite(frame[col]).any()):
                tasks.append(dict(task_id=len(tasks), trait=trait, env=env, col=col))

    reference = pd.read_csv(root / "tasks.csv", dtype={"env": str})
    registered = reference[reference.crop == crop].sort_values("task_id")
    if [t["col"] for t in tasks] != registered["column"].tolist():
        raise ValueError("Crop-specific task order differs from the 22-trait manifest")
    for task, row in zip(tasks, registered.itertuples()):
        task["m2_target"] = bool(row.m2_target)
    # Check every M2 source comparison against the compact task numbering.
    m2 = root / "splits" / "m2.csv"
    if m2.is_file():
        cases = pd.read_csv(m2, dtype={"target": str})
        for case in cases[cases.crop == crop].itertuples():
            i = int(case.task_id)
            if not 0 <= i < len(tasks) or (tasks[i]["trait"], tasks[i]["env"]) != (case.trait, case.target):
                raise ValueError("Task order disagrees with M2 reference. Check export order.")
    return CropData(crop, ids, frame, tasks, envs, daily, channels, fit, valid, test, fold)


def align_matrix(matrix, labels, data, *, is_pc=False):
    """Reorder a matrix by sample ID. Never drop an indexed study material."""
    if matrix.ndim != 2 or matrix.shape[0] != len(labels) or matrix.shape[1] == 0:
        raise ValueError("Expected a nonempty matrix with one row per supplied ID")
    order = _ids(labels, data.crop).get_indexer(data.ids)
    if (order < 0).any():
        raise ValueError(f"{(order < 0).sum()} study materials are missing from the matrix")
    x = np.asarray(matrix[order], dtype=np.float32)
    if is_pc:
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite external PC projection")
        return x
    return np.nan_to_num(x, nan=0., posinf=0., neginf=0.)


def _load_view(path, data, trusted_sample_ids):
    x = np.load(path / "final_model_input.npy", mmap_mode="r", allow_pickle=False)
    try:
        labels = np.load(path / "samples.npy", allow_pickle=trusted_sample_ids)
    except ValueError as exc:
        raise ValueError("Use plain string sample arrays or opt in for trusted local object IDs") from exc
    if labels.ndim != 1:
        raise ValueError("Expected a one-dimensional sample array")
    if x.shape[1] != len(pd.read_csv(path / "selected_snps.csv", usecols=[0])):
        raise ValueError("SNP count and matrix width differ")
    return align_matrix(x, labels, data)


def compute_pc_features(marker, n_pcs=128, seed=20260612):
    """Apply the original unsupervised whole-cohort marker projection."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler(with_mean=True, with_std=True)
    x_std = scaler.fit_transform(marker).astype(np.float32)
    n_comp = int(min(n_pcs, x_std.shape[0] - 1, x_std.shape[1] - 1))
    if n_comp < 1:
        raise ValueError("Insufficient sample or marker count for SVD")
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    pc = svd.fit_transform(x_std).astype(np.float32)
    return pc, float(np.sum(svd.explained_variance_ratio_))


def load_views(data, matrix_root, *, pc_file=None, rebuild_pc=False, trusted_sample_ids=False):
    """Choose an ID-labelled numeric PC archive or explicitly recompute the SVD."""
    if (pc_file is None) == (not rebuild_pc):
        raise ValueError("Supply exactly one of pc_file or rebuild_pc=True")
    root = Path(matrix_root)
    position = _load_view(root / "position_thinned_40k", data, trusted_sample_ids)
    marker = _load_view(root / "variance_top80k", data, trusted_sample_ids)
    if rebuild_pc:
        pc, _ = compute_pc_features(marker)
    else:
        with np.load(pc_file, allow_pickle=False) as saved:
            pc = align_matrix(saved["values"], saved["ids"], data, is_pc=True)
    return position, marker, pc
