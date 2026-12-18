"""Generate the two genotype views in the published material order."""

import argparse
import gzip
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd

from apple_plink import build_apple
from common import canonical_id, samples, has_sequence, load_columns
from snp_qc import build_snp_views_from_dense, build_snp_views_from_vcf

FABA_VCF = "ProFaba_chrAll_QUAL20_MQ20_2snp_miss20_het0.1_maf0.05_SNPnames.vcf.gz"
MAIZE_VCF = "ZeaGBSv27_publicSamples_imputedV5_AGPv4-181023.vcf.gz"


def build_wheat(raw_dir, output) -> tuple[set[str], dict]:
    cols = ["genotype_id", "marker_biallelic_codes", "marker_metadata_strings"]
    raw = load_columns(raw_dir, cols)
    raw = raw[raw["marker_biallelic_codes"].map(has_sequence)].copy()
    raw["ID"] = raw["genotype_id"].map(canonical_id)
    raw = raw.sort_values("ID").drop_duplicates("ID")
    metadata_signatures = raw["marker_metadata_strings"].map(lambda x: tuple(x)).nunique()
    if metadata_signatures != 1:
        raise RuntimeError(f"FIP1 marker metadata differ across rows: {metadata_signatures} signatures")
    marker_strings = list(raw.iloc[0]["marker_metadata_strings"])
    dosage = np.vstack(raw["marker_biallelic_codes"].map(lambda x: np.asarray(x, dtype=np.float32)))
    info_rows = []
    for i, text in enumerate(marker_strings):
        parts = str(text).split(":", 4)
        if len(parts) == 5:
            _, chrom, start, _end, marker_id = parts
            position_valid = chrom != "NA" and start.isdigit()
        else:
            marker_id = str(text)
            chrom, start, position_valid = "unplaced", str(i + 1), False
        info_rows.append({
            "snp": marker_id, "chrom": chrom if position_valid else "unplaced",
            "pos": int(start) if position_valid else i + 1, "id": marker_id,
            "ref": "N", "alt": "N", "position_valid": position_valid,
        })
    info = pd.DataFrame(info_rows)
    snp = build_snp_views_from_dense(
        dosage, raw["ID"].tolist(), info, output, source=str(raw_dir),
    )
    return set(raw["ID"]), snp


def prepare_genotype(data, selected, matrix_out, out, prefix):
    g = pd.read_csv(data / 'GenomicInformation.txt', sep=r'\s+', dtype=str, keep_default_na=False)
    assert g.LINE_ID.is_unique
    g['source_genotype_row_0based'] = np.arange(len(g))
    g = selected[['LINE_ID', 'ID']].merge(g, on='LINE_ID', how='left', validate='one_to_one')
    assert len(g) == 449 and g.GENOMIC_INFORMATION.notna().all()
    info = pd.read_csv(data / 'SNPs.txt', sep=r'\s+')
    assert len(info) == 61260 and info.SNP_ID.is_unique
    assert info.CHROMOSOME.between(1, 12).all() and info.POSITION.gt(0).all()
    assert g.GENOMIC_INFORMATION.str.len().eq(len(info)).all()
    assert set(''.join(g.GENOMIC_INFORMATION)) <= set('012')
    dosage = np.vstack([np.frombuffer(v.encode('ascii'), dtype=np.uint8) - ord('0')
                        for v in g.GENOMIC_INFORMATION])
    metadata = pd.DataFrame(dict(snp=info.SNP_ID, id=info.SNP_ID,
        chrom=info.CHROMOSOME.astype(str), pos=info.POSITION, ref='N', alt='N',
        position_valid=True, source_marker_row_0based=np.arange(len(info)),
        allele_coding='published_0_1_2; nucleotide alleles not provided',
        reference_assembly='Nipponbare_reference_genome_7.0_as_reported_by_source_README'))
    metadata.to_csv(out / f'{prefix}_all_marker_metadata.csv', index=False)
    np.save(out / f'{prefix}_source_dosage_uint8.npy', dosage)
    np.save(out / f'{prefix}_raw_sample_order.npy', g.ID.to_numpy(dtype=str))
    g[['LINE_ID', 'ID', 'source_genotype_row_0based']].to_csv(out / f'{prefix}_sample_mapping.csv', index=False)
    result = build_snp_views_from_dense(dosage, g.ID.tolist(), metadata, matrix_out,
                                       source=str(data / 'GenomicInformation.txt'))
    for name in ['position_thinned_40k', 'variance_top80k']:
        path = matrix_out / name / 'selected_snps.csv'
        snps = pd.read_csv(path)
        snps = snps.merge(metadata[['snp', 'source_marker_row_0based', 'allele_coding', 'reference_assembly']],
                          on='snp', how='left', validate='one_to_one', sort=False)
        snps.to_csv(path, index=False)
    result.update(raw_snps=61260, raw_missing_calls=0, publisher_imputed=True,
        imputation='Publisher BEAGLE across original batches; no new imputation required for this complete matrix.',
        nucleotide_alleles_available=False,
        selection='Frozen cohort; unsupervised MAF>=0.01 and variance>1e-8 as existing crop helper; no phenotype-based SNP selection.',
        strict_inductive_unsupervised_preprocessing_certified=False)
    return result


def clean_id(value):
    text = str(value).strip()
    text = text.split(":")[0]
    text = text.split("_")[0]
    text = text.replace(".rlt.bin", "")
    return text.strip().lower()


def parse_gt_to_dosage(sample_field, gt_pos):
    if sample_field in (".", "./.", ".|."):
        return np.nan
    parts = sample_field.split(":")
    if gt_pos >= len(parts):
        return np.nan
    gt = parts[gt_pos]
    if gt in (".", "./.", ".|."):
        return np.nan
    sep = "/" if "/" in gt else "|"
    alleles = gt.split(sep)
    dosage = 0
    for a in alleles:
        if a == ".":
            return np.nan
        try:
            ai = int(a)
        except ValueError:
            return np.nan
        if ai > 0:
            dosage += 1
    return float(dosage)


def push_heap(heap, capacity, key, counter, record):
    item = (float(key), int(counter), record)
    if len(heap) < capacity:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def top_heap_records(heap, size):
    items = sorted(heap, key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in items[:size]]


def write_matrix(out_dir, name, records, sample_ids, meta_extra):
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)
    if not records:
        raise RuntimeError(f"No records selected for {name}")
    records = list(records)
    records.sort(key=lambda r: (str(r["chrom"]), int(r["pos"])))
    X = np.vstack([r["dosage"] for r in records]).T.astype(np.float32)
    info_rows = []
    for r in records:
        info_rows.append({
            "snp": r["snp"],
            "chrom": r["chrom"],
            "pos": r["pos"],
            "id": r["id"],
            "ref": r["ref"],
            "alt": r["alt"],
            "maf": r["maf"],
            "missing_rate": r["missing_rate"],
            "variance": r["variance"],
        })
    np.save(target / "final_model_input.npy", X)
    np.save(target / "samples.npy", np.array(sample_ids, dtype=str))
    pd.DataFrame(info_rows).to_csv(target / "selected_snps.csv", index=False)
    meta = {
        "matrix_name": name,
        "num_samples": int(X.shape[0]),
        "num_snps": int(X.shape[1]),
        "matrix_path": str(target / "final_model_input.npy"),
        "samples_path": str(target / "samples.npy"),
        "selected_snps_path": str(target / "selected_snps.csv"),
    }
    meta.update(meta_extra)
    with open(target / "matrix_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[WRITE] {name}: X={X.shape} -> {target}")


def build_maize(path, target_ids, out_dir):
    heaps = {"variance": []}
    position_records = []
    max_marker_size = 80_000
    last_pos_by_chrom = {}
    selected_sample_cols = None
    selected_sample_ids = None
    selected_vcf_samples = None
    accepted = 0
    scanned = 0
    skipped_multi = 0
    skipped_filter = 0

    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\n").split("\t")
                vcf_samples = header[9:]
                seen = set()
                selected_sample_cols = []
                selected_sample_ids = []
                selected_vcf_samples = []
                for offset, sample in enumerate(vcf_samples):
                    sid = clean_id(sample)
                    if sid in target_ids and sid not in seen:
                        selected_sample_cols.append(9 + offset)
                        selected_sample_ids.append(sid)
                        selected_vcf_samples.append(sample)
                        seen.add(sid)
                if not selected_sample_cols:
                    raise RuntimeError("No VCF samples matched phenotype IDs")
                continue

            if selected_sample_cols is None:
                continue
            scanned += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            chrom, pos_text, var_id, ref, alt = parts[0], parts[1], parts[2], parts[3], parts[4]
            if "," in alt:
                skipped_multi += 1
                continue
            try:
                pos = int(pos_text)
            except ValueError:
                continue
            fmt = parts[8].split(":")
            gt_pos = fmt.index("GT") if "GT" in fmt else 0

            dosage = np.empty(len(selected_sample_cols), dtype=np.float32)
            for j, col in enumerate(selected_sample_cols):
                dosage[j] = parse_gt_to_dosage(parts[col], gt_pos)
            nonmissing = np.isfinite(dosage)
            n_nonmissing = int(nonmissing.sum())
            if n_nonmissing < max(10, int(len(dosage) * (1.0 - 0.20))):
                skipped_filter += 1
                continue
            missing_rate = 1.0 - n_nonmissing / len(dosage)
            mean_dosage = float(np.nanmean(dosage))
            p_alt = mean_dosage / 2.0
            maf = min(p_alt, 1.0 - p_alt)
            if not np.isfinite(maf) or maf < 0.01:
                skipped_filter += 1
                continue
            dosage = np.nan_to_num(dosage, nan=mean_dosage, posinf=mean_dosage, neginf=mean_dosage)
            variance = float(np.var(dosage))
            if variance <= 1e-8:
                skipped_filter += 1
                continue

            record = {
                "snp": f"{chrom}_{pos}",
                "chrom": chrom,
                "pos": pos,
                "id": var_id,
                "ref": ref,
                "alt": alt,
                "maf": float(maf),
                "missing_rate": float(missing_rate),
                "variance": variance,
                "dosage": dosage,
            }
            accepted += 1
            push_heap(heaps["variance"], max_marker_size, variance, accepted, record)

            last_pos = last_pos_by_chrom.get(chrom)
            if len(position_records) < max_marker_size and (last_pos is None or pos - last_pos >= 25_000):
                position_records.append(record)
                last_pos_by_chrom[chrom] = pos

    write_matrix(out_dir, "position_thinned_40k", position_records[:40000], selected_sample_ids, {})
    write_matrix(out_dir, "variance_top80k", top_heap_records(heaps["variance"], 80000),
                 selected_sample_ids, {})


def align_output(folder, expected):
    """Restore the frozen sample axis after QC, using bounded row blocks."""
    matrix_file = folder / "final_model_input.npy"
    matrix = np.load(matrix_file, mmap_mode="r", allow_pickle=False)
    ids = pd.Index(np.load(folder / "samples.npy", allow_pickle=False))
    if not ids.is_unique or len(ids) != len(matrix):
        raise ValueError("Duplicate or inconsistent matrix IDs")
    order = ids.get_indexer(expected)
    if (order < 0).any():
        raise ValueError(f"Missing {(order < 0).sum()} published materials")
    if not np.array_equal(order, np.arange(len(matrix))):
        path = folder / "aligned.npy"
        aligned = np.lib.format.open_memmap(path, mode="w+", dtype=matrix.dtype,
                                             shape=(len(expected), matrix.shape[1]))
        for i in range(0, len(order), 128):
            aligned[i:i + 128] = matrix[order[i:i + 128]]
        del aligned, matrix
        path.replace(matrix_file)
    np.save(folder / "samples.npy", np.asarray(expected, dtype=str), allow_pickle=False)
    meta = folder / "matrix_meta.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        info.update(num_samples=len(expected), sample_order="samples.csv / index0")
        meta.write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", choices=["maize", "faba", "apple", "rice", "wheat"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable genotype checks with -O")
    crop, raw, out = args.crop, args.raw, args.output
    out.mkdir(exist_ok=True, parents=True)
    study = samples(crop)
    if crop == "maize":
        build_maize(raw / MAIZE_VCF, set(study.ID), out)
    elif crop == "faba":
        build_snp_views_from_vcf(raw / FABA_VCF, set(study.ID), out)
    elif crop == "apple":
        build_apple(raw, out)
    elif crop == "wheat":
        build_wheat(raw, out)
    else:
        index = pd.read_csv(raw / "GenomicInformation.txt", sep=r"\s+", usecols=["LINE_ID"],
                            dtype=str, keep_default_na=False)
        index["ID"] = index.LINE_ID.map(canonical_id)
        selected = study.merge(index[index.ID.isin(study.ID)], on="ID", how="left", validate="one_to_one")
        if len(selected) != 449 or selected.LINE_ID.isna().any():
            raise ValueError("Missing rice materials")
        prepare_genotype(raw, selected, out, out, "rice")
    for view in ("position_thinned_40k", "variance_top80k"):
        align_output(out / view, study.ID.to_numpy())
        print(f"{view}  {len(study)} aligned materials")


if __name__ == "__main__":
    main()
