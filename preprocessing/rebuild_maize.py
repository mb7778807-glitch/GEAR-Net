#!/usr/bin/env python3
"""Rebuild the eight study traits and 150-day weather windows for maize NAM.

Get the three tab-delimited source files from this pinned data directory
https://github.com/LTibbs/MaizeNAMplasticity/tree/953649cb5f389685e0ecb84a0d5b5f87b52f26ea/data

The study sample list already identifies the VCF-matched materials. The
arithmetic replicate mean and environmental columns follow the original
maize_preprocess_benchmark_v1.py P0_simple_mean workflow.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


SAMPLES = Path(__file__).resolve().parents[1] / "datasets/maize/samples.csv"
ORDER_DIGEST = "d13ac354e453f4812ae487579c241b1eaaf7ccf35b6debe6da4f808f7a8cf289"
TRAITS = ["ASI", "DTA", "DTS", "EH", "ERN", "KN", "TKW", "PH"]
WEATHER = [
    "TMAX", "TMIN", "DL", "GDD", "PTT", "PTR", "PTD1", "PTD2",
    "PTS", "PRECIP", "DTR", "PET", "H20.balance",
]


def clean_id(value):
    """Apply the same maize ID normalization used for the study cohort."""
    text = str(value).strip().split(":")[0].split("_")[0]
    return text.replace(".rlt.bin", "").strip().lower()


def read_samples(path):
    table = pd.read_csv(path, usecols=["index0", "ID"], dtype={"ID": str}, keep_default_na=False)
    table = table.sort_values("index0").reset_index(drop=True)[["index0", "ID"]]
    digest = hashlib.sha256("\n".join(table.ID).encode("utf-8")).hexdigest()
    if not np.array_equal(table.index0, np.arange(5036)) or digest != ORDER_DIGEST:
        raise ValueError("The maize material index differs from the 5,036-row reference")
    return table


def phenotypes(raw, samples):
    columns = ["ril_code", "env_code", *TRAITS]
    rows = pd.read_csv(raw / "traits_ori_full", sep="\t", usecols=columns)
    rows = rows.loc[rows.ril_code.notna() & rows.ril_code.astype(str).str.strip().ne("")].copy()
    rows["sample_id"] = rows.ril_code.map(clean_id)
    for trait in TRAITS:
        rows[trait] = pd.to_numeric(rows[trait], errors="coerce")
    long = rows.melt(id_vars=["sample_id", "env_code"], value_vars=TRAITS,
                     var_name="trait", value_name="value")
    long = long.dropna(subset=["sample_id", "env_code", "trait", "value"]).copy()
    long["env_code"] = long.env_code.astype(str)
    means = long.groupby(["sample_id", "env_code", "trait"], as_index=False)["value"].mean()
    means = means.loc[np.isfinite(means.value)]
    # Pivot independently in original P0 trait order. This preserves only
    # observed trait-environment columns, including gaps in the trial design.
    parts = []
    for trait in TRAITS:
        subset = means.loc[means.trait.eq(trait)]
        pivot = subset.pivot(index="sample_id", columns="env_code", values="value")
        pivot.columns = [f"{trait}_{env}" for env in pivot.columns]
        parts.append(pivot)
    wide = pd.concat(parts, axis=1)
    if wide.shape[1] != 72 or not samples.ID.isin(wide.index).all():
        raise ValueError("Expected 72 maize trait-environment columns and the full study cohort")
    aligned = wide.loc[samples.ID].reset_index(drop=True)
    return pd.concat([samples, aligned], axis=1)


def weather(raw):
    meta = pd.read_csv(raw / "11Env_meta_table", sep="\t")
    order = meta.env_code.astype(str).tolist()
    daily = pd.read_csv(raw / "11Envs_envParas_DAP150", sep="\t")
    daily = daily.rename(columns={"env_code": "env"})[["env", "date", *WEATHER]].copy()
    daily["date"] = pd.to_datetime(daily.date, errors="raise")
    for channel in WEATHER:
        daily[channel] = pd.to_numeric(daily[channel], errors="coerce")
    if (len(order) != 11 or len(set(order)) != 11 or set(daily.env) != set(order)
            or daily[["env", "date"]].isna().any().any()
            or daily.duplicated(["env", "date"]).any()
            or not daily.groupby("env").size().eq(150).all()):
        raise ValueError("Expected 11 environments and 150 distinct daily records per environment")
    return pd.concat([daily.loc[daily.env.eq(env)].sort_values("date") for env in order],
                     ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Folder with the three unmodified NAM tables")
    parser.add_argument("--output", required=True, type=Path, help="Destination for the two derived CSVs")
    args = parser.parse_args()
    samples = read_samples(SAMPLES)
    labels = phenotypes(args.raw, samples)
    days = weather(args.raw)
    args.output.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.output / "phenotypes.csv", index=False)
    days.to_csv(args.output / "weather.csv", index=False, date_format="%Y-%m-%d")
    count = int(labels.iloc[:, 2:].notna().sum().sum())
    print(f"Wrote {len(labels):,} materials, {count:,} observed trait values and {len(days):,} weather rows")


if __name__ == "__main__":
    main()
