"""Apple sample QC, neutral PLINK filtering and two marker selections."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from common import read_xlsx_first_sheet


sample_missing_threshold = 0.10


snp_missing_threshold = 0.05


maf_threshold = 0.05


def clean_id(s):
    return str(s).strip().lower()


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_phenotype_ids_only(pheno_path):
    phe = read_xlsx_first_sheet(pheno_path)
    if "Genotype" not in phe.columns:
        raise ValueError("Apple phenotype file must contain column 'Genotype'")
    return set(phe["Genotype"].map(clean_id).tolist())


def read_fam_bim(apple_dir):
    fam = pd.read_csv(apple_dir / "SNPs_final_2022.fam", sep=r"\s+", header=None, dtype=str)
    bim = pd.read_csv(apple_dir / "SNPs_final_2022.bim", sep=r"\s+", header=None, dtype=str)
    sample_ids = np.array([clean_id(x) for x in fam[1].to_numpy()], dtype=object)
    snp_names = bim[1].astype(str).to_numpy(dtype=object)
    return sample_ids, snp_names


def plink_bed_iter(bed_path, n_samples):
    bytes_per_snp = (n_samples + 3) // 4
    with open(bed_path, "rb") as fh:
        magic = fh.read(3)
        if magic != b"\x6c\x1b\x01":
            raise ValueError(f"Unsupported PLINK BED header: {magic!r}")
        while True:
            raw = fh.read(bytes_per_snp)
            if not raw:
                break
            vals = np.empty(n_samples, dtype=np.float32)
            pos = 0
            for byte in raw:
                for shift in (0, 2, 4, 6):
                    if pos >= n_samples:
                        break
                    code = (byte >> shift) & 0b11
                    if code == 0b00:
                        vals[pos] = 0.0
                    elif code == 0b10:
                        vals[pos] = 1.0
                    elif code == 0b11:
                        vals[pos] = 2.0
                    else:
                        vals[pos] = np.nan
                    pos += 1
            yield vals


def calculate_maf(x):
    valid = np.isfinite(x)
    n = int(valid.sum())
    if n == 0:
        return 0.0
    freq = float(np.nansum(x)) / (2.0 * n)
    return min(freq, 1.0 - freq)


def prepare_sample_mask(apple_dir, neutral_dir):
    sample_ids, _ = read_fam_bim(apple_dir)
    pheno_ids = load_phenotype_ids_only(apple_dir / "Pheno_raw.xlsx")
    id_keep_mask = np.array([sid in pheno_ids for sid in sample_ids], dtype=bool)

    bed_path = apple_dir / "SNPs_final_2022.bed"
    miss_count = np.zeros(len(sample_ids), dtype=np.int64)
    total_snp_count = 0
    for vals in plink_bed_iter(bed_path, len(sample_ids)):
        miss_count += ~np.isfinite(vals)
        total_snp_count += 1
    sample_missing_rate = miss_count / max(total_snp_count, 1)
    miss_keep_mask = sample_missing_rate <= sample_missing_threshold
    keep_mask = id_keep_mask & miss_keep_mask
    final_sample_ids = sample_ids[keep_mask]

    np.save(neutral_dir / "samples_cleaned_all.npy", sample_ids)
    np.save(neutral_dir / "sample_keep_mask.npy", keep_mask)
    np.save(neutral_dir / "samples_neutral.npy", final_sample_ids)
    pd.DataFrame({
        "sample_id": sample_ids,
        "keep": keep_mask,
        "in_phenotype": id_keep_mask,
        "missing_rate": sample_missing_rate,
    }).to_csv(neutral_dir / "sample_filter_stats.csv", index=False)

    print(f"原始样本数: {len(sample_ids)}")
    print(f"按 phenotype ID 对齐后保留样本数: {id_keep_mask.sum()}")
    print(f"样本缺失率过滤阈值: {sample_missing_threshold}")
    print(f"缺失率过滤后保留样本数: {miss_keep_mask.sum()}")
    print(f"最终保留样本数: {keep_mask.sum()}")
    return keep_mask, final_sample_ids


def neutral_filter_plink(apple_dir, neutral_dir, sample_keep_mask):
    sample_ids, snp_names = read_fam_bim(apple_dir)
    kept_rows = []
    kept_snps = []
    kept_maf = []
    kept_scores = []
    total_before = len(snp_names)
    total_after_missing = 0
    total_after_maf = 0

    for i, vals in enumerate(plink_bed_iter(apple_dir / "SNPs_final_2022.bed", len(sample_ids))):
        vals = vals[sample_keep_mask]
        missing_rate = float(np.mean(~np.isfinite(vals)))
        if missing_rate > snp_missing_threshold:
            continue
        total_after_missing += 1
        maf = calculate_maf(vals)
        if maf < maf_threshold:
            continue
        total_after_maf += 1
        mean = float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
        vals = np.nan_to_num(vals, nan=mean).astype(np.float32)
        score = float(np.var(vals))
        kept_rows.append(vals)
        kept_snps.append(snp_names[i])
        kept_maf.append(maf)
        kept_scores.append(score)
        if len(kept_rows) % 50000 == 0:
            print(f"  已保留中立 SNP: {len(kept_rows)} / scanned {i + 1}")

    neutral_matrix = np.stack(kept_rows, axis=0).astype(np.float32)
    kept_snps = np.array(kept_snps, dtype=object)
    kept_scores = np.array(kept_scores, dtype=np.float32)
    kept_maf = np.array(kept_maf, dtype=np.float32)

    np.save(neutral_dir / "neutral_all.npy", neutral_matrix)
    np.save(neutral_dir / "neutral_all_snps.npy", kept_snps)
    np.save(neutral_dir / "neutral_all_scores.npy", kept_scores)
    np.save(neutral_dir / "neutral_all_maf.npy", kept_maf)

    summary = {
        "total_snps_before": int(total_before),
        "total_snps_after_missing": int(total_after_missing),
        "total_snps_after_maf": int(total_after_maf),
        "total_snps_after_ld": int(neutral_matrix.shape[0]),
        "maf_threshold": maf_threshold,
        "snp_missing_threshold": snp_missing_threshold,
        "impute_strategy": "mean",
        "enable_ld_prune": False,
        "score_method": "variance",
    }
    save_json(summary, neutral_dir / "neutral_filter_summary.json")
    print("\n===== 中立过滤完成 =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def write_view(
    out_dir: Path,
    view_name: str,
    geno: np.memmap,
    row_indices: np.ndarray,
    samples: np.ndarray,
    snp_info: pd.DataFrame,
    meta_extra: dict,
) -> None:
    target = out_dir / view_name
    target.mkdir(parents=True, exist_ok=True)

    row_indices = np.asarray(row_indices, dtype=np.int64)
    selected_info = snp_info.iloc[row_indices].copy()
    selected_info = selected_info.sort_values(["chrom_sort", "pos", "snp"]).reset_index()
    ordered_indices = selected_info["index"].to_numpy(dtype=np.int64)

    X = np.asarray(geno[ordered_indices, :], dtype=np.float32).T
    samples_clean = np.array([clean_id(x) for x in samples], dtype=str)

    for name in ["final_model_input.npy", "samples.npy", "selected_snps.csv", "matrix_meta.json"]:
        path = target / name
        if path.exists() or path.is_symlink():
            path.unlink()

    np.save(target / "final_model_input.npy", X)
    np.save(target / "samples.npy", samples_clean)
    selected_info = selected_info.drop(columns=["index", "chrom_sort"])
    selected_info.to_csv(target / "selected_snps.csv", index=False)

    meta = {
        "matrix_name": view_name,
        "num_samples": int(X.shape[0]),
        "num_snps": int(X.shape[1]),
        "matrix_path": str(target / "final_model_input.npy"),
        "samples_path": str(target / "samples.npy"),
        "selected_snps_path": str(target / "selected_snps.csv"),
    }
    meta.update(meta_extra)
    with open(target / "matrix_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[WRITE] {view_name}: X={X.shape} -> {target}")


def chrom_sort_key(value) -> tuple[int, str]:
    text = str(value).strip()
    try:
        return (int(text), text)
    except ValueError:
        return (10**9, text)


def build_apple(raw, out_dir):
    neutral_dir = out_dir / "neutral_filtered"
    neutral_dir.mkdir(parents=True, exist_ok=True)
    mask, _ = prepare_sample_mask(raw, neutral_dir)
    neutral_filter_plink(raw, neutral_dir, mask)



    out_dir.mkdir(parents=True, exist_ok=True)

    geno = np.load(neutral_dir / "neutral_all.npy", mmap_mode="r")
    snps = np.load(neutral_dir / "neutral_all_snps.npy", allow_pickle=True)
    maf = np.load(neutral_dir / "neutral_all_maf.npy", mmap_mode="r")
    scores = np.load(neutral_dir / "neutral_all_scores.npy", mmap_mode="r")
    samples = np.load(neutral_dir / "samples_neutral.npy", allow_pickle=True)
    summary = json.load(open(neutral_dir / "neutral_filter_summary.json", "r", encoding="utf-8"))

    if geno.shape[0] != len(snps):
        raise RuntimeError(f"neutral_all rows {geno.shape[0]} != snp ids {len(snps)}")
    if geno.shape[1] != len(samples):
        raise RuntimeError(f"neutral_all columns {geno.shape[1]} != samples {len(samples)}")

    bim = pd.read_csv(
        raw / "SNPs_final_2022.bim",
        sep=r"\s+",
        header=None,
        names=["chrom", "snp", "cm", "pos", "allele1", "allele2"],
    )
    bim = bim.drop_duplicates("snp", keep="first")
    bim_map = bim.set_index("snp")

    snp_info = pd.DataFrame({"snp": snps.astype(str)})
    snp_info["row_index"] = np.arange(len(snp_info), dtype=np.int64)
    snp_info["maf"] = np.asarray(maf, dtype=np.float32)
    snp_info["variance"] = np.asarray(scores, dtype=np.float32)
    snp_info = snp_info.join(bim_map, on="snp")
    missing_pos = int(snp_info["pos"].isna().sum())
    if missing_pos:
        print(f"[WARN] missing BIM position for {missing_pos} filtered SNPs; dropping them")
        snp_info = snp_info.dropna(subset=["chrom", "pos"]).copy()
    snp_info["pos"] = snp_info["pos"].astype(int)
    snp_info["chrom_sort"] = snp_info["chrom"].map(chrom_sort_key).map(lambda x: x[0])
    snp_info = snp_info.sort_values("row_index").reset_index(drop=True)

    row_index = snp_info["row_index"].to_numpy(dtype=np.int64)
    score_values = snp_info["variance"].to_numpy(dtype=np.float32)
    n_var = min(int(80000), len(row_index))
    top_local = np.argpartition(-score_values, n_var - 1)[:n_var]
    variance_rows = row_index[top_local]

    position_rows = []
    last_pos_by_chrom: dict[str, int] = {}
    pos_sorted = snp_info.sort_values(["chrom_sort", "pos", "snp"])
    for _, item in pos_sorted.iterrows():
        chrom = str(item["chrom"])
        pos = int(item["pos"])
        last = last_pos_by_chrom.get(chrom)
        if last is None or pos - last >= int(25000):
            position_rows.append(int(item["row_index"]))
            last_pos_by_chrom[chrom] = pos
            if len(position_rows) >= int(40000):
                break
    position_rows = np.array(position_rows, dtype=np.int64)

    meta_extra = {
        "source": str(neutral_dir),
        "source_bim": str(raw / "SNPs_final_2022.bim"),
        "source_matrix_orientation": "variants_x_samples",
        "output_matrix_orientation": "samples_x_variants",
        "clean_id_note": "Apple IDs preserve underscores; no maize-style split on underscore.",
        "maf_threshold": summary.get("maf_threshold"),
        "snp_missing_threshold": summary.get("snp_missing_threshold"),
        "score_method": summary.get("score_method", "variance"),
        "position_min_bp": int(25000),
        "total_filtered_snps": int(geno.shape[0]),
        "total_samples": int(geno.shape[1]),
    }

    write_view(out_dir, "variance_top80k", geno, variance_rows, samples, snp_info, meta_extra)
    write_view(out_dir, "position_thinned_40k", geno, position_rows, samples, snp_info, meta_extra)
