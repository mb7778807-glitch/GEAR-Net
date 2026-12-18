"""Position thinning, marker variance selection and dense or VCF quality filters."""

import math
import re
import gzip
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import canonical_id


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def _push_heap(heap: list, capacity: int, key: float, counter: int, record: dict) -> None:
    item = (float(key), int(counter), record)
    if len(heap) < capacity:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def _top_records(heap: list, size: int) -> list[dict]:
    return [x[2] for x in sorted(heap, key=lambda z: (z[0], z[1]), reverse=True)[:size]]


def write_snp_matrix(target: Path, records: list[dict], sample_ids: list[str], meta: dict) -> None:
    target.mkdir(parents=True, exist_ok=True)
    unique = {r["snp"]: r for r in records}
    rows = sorted(unique.values(), key=lambda r: (str(r["chrom"]), int(r["pos"])))
    if not rows:
        raise RuntimeError(f"No SNP records selected for {target}")
    x = np.vstack([r["dosage"] for r in rows]).T.astype(np.float32)
    info_cols = ["snp", "chrom", "pos", "id", "ref", "alt", "maf", "missing_rate", "variance", "position_valid"]
    info = pd.DataFrame([{k: r.get(k) for k in info_cols} for r in rows])
    np.save(target / "final_model_input.npy", x)
    np.save(target / "samples.npy", np.asarray(sample_ids, dtype=str))
    info.to_csv(target / "selected_snps.csv", index=False)
    out_meta = dict(meta)
    out_meta.update({
        "matrix_name": target.name,
        "num_samples": int(x.shape[0]),
        "num_snps": int(x.shape[1]),
        "matrix_path": str(target / "final_model_input.npy"),
        "samples_path": str(target / "samples.npy"),
        "selected_snps_path": str(target / "selected_snps.csv"),
    })
    save_json(out_meta, target / "matrix_meta.json")


def build_snp_views_from_dense(
    dosage: np.ndarray,
    sample_ids: list[str],
    marker_info: pd.DataFrame,
    out_dir: Path,
    *,
    source: str,
    min_maf: float = 0.01,
    max_missing: float = 0.20,
    position_min_bp: int = 25_000,
) -> dict:
    """Build the same position-thinned and variance-ranked views as maize."""
    x = np.asarray(dosage, dtype=np.float32)
    if x.shape[1] != len(marker_info):
        raise ValueError("Marker metadata and dosage columns differ")
    missing = np.mean(~np.isfinite(x), axis=0)
    means = np.nanmean(x, axis=0)
    maf = np.minimum(means / 2.0, 1.0 - means / 2.0)
    keep = np.isfinite(maf) & (maf >= min_maf) & (missing <= max_missing)
    x = x[:, keep]
    info = marker_info.loc[keep].reset_index(drop=True).copy()
    means = means[keep]
    x = np.where(np.isfinite(x), x, means[None, :]).astype(np.float32)
    var = np.var(x, axis=0)
    keep_var = var > 1e-8
    x, info, maf, missing, var = x[:, keep_var], info.loc[keep_var].reset_index(drop=True), maf[keep][keep_var], missing[keep][keep_var], var[keep_var]
    records = []
    for j, row in info.iterrows():
        records.append({
            "snp": str(row["snp"]), "chrom": str(row["chrom"]), "pos": int(row["pos"]),
            "id": str(row.get("id", row["snp"])), "ref": str(row.get("ref", "N")),
            "alt": str(row.get("alt", "N")), "maf": float(maf[j]),
            "missing_rate": float(missing[j]), "variance": float(var[j]),
            "position_valid": bool(row.get("position_valid", True)), "dosage": x[:, j],
        })
    variance_records = sorted(records, key=lambda r: r["variance"], reverse=True)[:80_000]
    position_records = []
    last: dict[str, int] = {}
    for r in sorted(records, key=lambda z: (str(z["chrom"]), int(z["pos"]))):
        if not r.get("position_valid", True):
            continue
        previous = last.get(r["chrom"])
        if previous is None or r["pos"] - previous >= position_min_bp:
            position_records.append(r)
            last[r["chrom"]] = r["pos"]
        if len(position_records) >= 40_000:
            break
    meta = {
        "source_genotype": source,
        "min_maf": min_maf,
        "max_missing": max_missing,
        "position_min_bp": position_min_bp,
        "accepted_variants": len(records),
        "preprocess_contract": "maize_stage3_v1_equivalent",
    }
    write_snp_matrix(out_dir / "position_thinned_40k", position_records, sample_ids, meta)
    write_snp_matrix(out_dir / "variance_top80k", variance_records, sample_ids, meta)
    return {"matched_samples": len(sample_ids), "accepted_variants": len(records), "position_variants": len(position_records), "variance_variants": len(variance_records)}


def build_snp_views_from_vcf(
    vcf_path: Path,
    phenotype_ids: set[str],
    out_dir: Path,
    *,
    min_maf: float = 0.01,
    max_missing: float = 0.20,
    position_min_bp: int = 25_000,
) -> dict:
    """Stream a VCF using the exact filters and two selected views used by maize."""
    max_markers = 80_000
    variance_heap: list = []
    position_records: list[dict] = []
    last_pos: dict[str, int] = {}
    selected_cols = None
    sample_ids: list[str] = []
    scanned = accepted = skipped_multi = skipped_filter = 0

    with gzip.open(vcf_path, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\n").split("\t")
                selected_cols, seen = [], set()
                for offset, raw_id in enumerate(header[9:]):
                    sid = canonical_id(raw_id)
                    if sid in phenotype_ids and sid not in seen:
                        selected_cols.append(9 + offset)
                        sample_ids.append(sid)
                        seen.add(sid)
                if not selected_cols:
                    raise RuntimeError("No VCF samples matched phenotype IDs")
                continue
            if selected_cols is None:
                continue
            scanned += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10 or "," in parts[4]:
                skipped_multi += 1
                continue
            try:
                pos = int(parts[1])
            except ValueError:
                continue
            fmt = parts[8].split(":")
            gt_index = fmt.index("GT") if "GT" in fmt else 0
            dosage = np.full(len(selected_cols), np.nan, dtype=np.float32)
            for j, col in enumerate(selected_cols):
                fields = parts[col].split(":")
                gt = fields[gt_index] if gt_index < len(fields) else "."
                if gt in {".", "./.", ".|."}:
                    continue
                alleles = re.split(r"[/|]", gt)
                if any(a == "." for a in alleles):
                    continue
                try:
                    dosage[j] = float(sum(int(a) > 0 for a in alleles))
                except ValueError:
                    continue
            valid = np.isfinite(dosage)
            if valid.sum() < max(10, math.ceil(len(dosage) * (1.0 - max_missing))):
                skipped_filter += 1
                continue
            missing_rate = float(1.0 - valid.mean())
            mean = float(np.nanmean(dosage))
            maf = float(min(mean / 2.0, 1.0 - mean / 2.0))
            if not np.isfinite(maf) or maf < min_maf:
                skipped_filter += 1
                continue
            dosage = np.nan_to_num(dosage, nan=mean)
            variance = float(np.var(dosage))
            if variance <= 1e-8:
                skipped_filter += 1
                continue
            chrom = str(parts[0])
            record = {
                "snp": f"{chrom}_{pos}", "chrom": chrom, "pos": pos, "id": parts[2],
                "ref": parts[3], "alt": parts[4], "maf": maf,
                "missing_rate": missing_rate, "variance": variance, "dosage": dosage,
            }
            accepted += 1
            _push_heap(variance_heap, max_markers, variance, accepted, record)
            previous = last_pos.get(chrom)
            if len(position_records) < 40_000 and (previous is None or pos - previous >= position_min_bp):
                position_records.append(record)
                last_pos[chrom] = pos

    meta = {
        "source_vcf": str(vcf_path), "min_maf": min_maf, "max_missing": max_missing,
        "position_min_bp": position_min_bp, "scanned_variants": scanned,
        "accepted_variants": accepted, "skipped_multi": skipped_multi,
        "skipped_filter": skipped_filter, "preprocess_contract": "maize_stage3_v1_equivalent",
    }
    variance_records = _top_records(variance_heap, 80_000)
    write_snp_matrix(out_dir / "position_thinned_40k", position_records, sample_ids, meta)
    write_snp_matrix(out_dir / "variance_top80k", variance_records, sample_ids, meta)
    return {"matched_samples": len(sample_ids), "accepted_variants": accepted, "position_variants": len(position_records), "variance_variants": len(variance_records)}
