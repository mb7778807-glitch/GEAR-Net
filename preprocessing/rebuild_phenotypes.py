"""Rebuild the selected crop phenotypes using arithmetic plot means."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import canonical_id, environment_order, load_columns, read_xlsx_first_sheet, samples

TRAITS = {
    "faba": ["flowering_time", "plant_height_at_maturity", "pod_length", "seed_yield"],
    "apple": ["Fruit_number", "Color_over", "Sugar"],
    "rice": ["GY", "PH", "DTF", "PHR"],
    "wheat": ["heading", "height_final", "yield"],
}


def read_long(crop, raw):
    traits = TRAITS[crop]
    if crop == "faba":
        source = pd.read_csv(raw / "final_profaba_db.txt", sep="\t",
                             usecols=["GPID", "TRID", "Trait", "Score"])
        source["trait"] = source.Trait.map(
            lambda text: "_".join("".join(ch if ch.isalnum() else " "
                                             for ch in str(text).lower()).split()))
        source = source[source.trait.isin(traits)].copy()
        source["ID"] = source.GPID.map(canonical_id)
        source["env"] = source.TRID.astype(str).str.strip()
        return source.rename(columns={"Score": "value"})[["ID", "env", "trait", "value"]]
    if crop == "apple":
        source = read_xlsx_first_sheet(raw / "Pheno_raw.xlsx")
        source["ID"] = source.Genotype.astype(str).str.strip().str.lower()
        source["env"] = source.Envir.astype(str).str.strip()
    elif crop == "wheat":
        values = {name + "_value": name for name in traits}
        source = load_columns(raw, ["yearsite_uid", "genotype_id", *values]).rename(columns=values)
        source["ID"] = source.genotype_id.map(canonical_id)
        source["env"] = source.yearsite_uid.astype(str).str.strip()
    else:
        keys = ["YEAR", "TRIAL", "LOCATION"]
        plots = pd.read_csv(raw / "Phenotypes.txt", sep=r"\s+", usecols=[*keys, "LINE_ID", *traits])
        trials = pd.read_csv(raw / "Trials.txt", sep=r"\s+", usecols=[*keys, "SOWING_DATE"])
        source = plots.merge(trials, on=keys, validate="many_to_one")
        source["ID"] = source.LINE_ID.map(canonical_id)
        sowing = pd.to_datetime(source.SOWING_DATE, errors="coerce").dt.strftime("%Y%m%d")
        source["env"] = source.YEAR.astype(str) + "_" + source.LOCATION + "_" + sowing
    return source.melt(id_vars=["ID", "env"], value_vars=traits, var_name="trait", value_name="value")


def aggregate(crop, rows, study, envs):
    keep = rows.ID.isin(study.ID) & rows.env.isin(envs) & rows.trait.isin(TRAITS[crop])
    rows = rows.loc[keep].copy()
    rows["value"] = pd.to_numeric(rows.value, errors="coerce")
    rows = rows.dropna(subset=["value"])
    if not np.isfinite(rows.value).all():
        raise ValueError("Nonfinite observation")
    means = rows.groupby(["ID", "env", "trait"]).value.mean().unstack(["trait", "env"])
    if set(means.columns.get_level_values("trait")) != set(TRAITS[crop]):
        raise ValueError("Missing selected traits in source data")
    means = means.reindex(index=study.ID, columns=pd.MultiIndex.from_product([TRAITS[crop], envs]))
    means = means.dropna(axis=1, how="all")
    means.columns = [f"{trait}_{env}" for trait, env in means.columns]
    return pd.concat([study, means.reset_index(drop=True)], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", choices=TRAITS)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    crop = args.crop
    wide = aggregate(crop, read_long(crop, args.raw), samples(crop), environment_order(crop))
    args.output.mkdir(parents=True, exist_ok=True)
    wide.to_csv(args.output / "phenotypes.csv", index=False)
    print(f"{crop}  {len(wide)} materials, {wide.shape[1] - 2} trait-environment columns")


if __name__ == "__main__":
    main()
