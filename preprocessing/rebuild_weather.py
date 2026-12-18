"""Reconstruct the study's crop-specific daily weather inputs."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from common import canonical_id, environment_order, load_columns, samples
from weather_features import (
    ENV_COLS, PARAMETERS, POWER_COLS, add_canonical_environment,
    apple_weather, canonicalize, wheat_weather,
)


def workbook_days(raw):
    """Use the original ProFaba daily observations when the workbook is available."""
    path = raw / "ProFaba_environment_data_NASA_POWER.xlsx"
    if not path.is_file():
        return None
    table = pd.read_excel(path, sheet_name="Daily_Environment").rename(columns={
        "Environment_ID": "env", "Date": "date", "Latitude": "latitude", "Longitude": "longitude"
    })
    table["date"] = pd.to_datetime(table["date"])
    return table


def power_series(crop, raw, fetch):
    config = json.loads(Path(__file__).with_name("weather_windows.json").read_text())
    fields = POWER_COLS if crop == "faba" else PARAMETERS
    workbook = workbook_days(raw) if crop == "faba" else None
    parts = []
    for site in config[crop]["environments"]:
        env = site["id"]
        dates = pd.date_range(site["start"], periods=150)
        path = raw / f"{env}.json"
        observed = None
        if workbook is not None:
            observed = workbook.loc[workbook.env.astype(str).eq(env)].copy()
            observed = observed[observed.date.isin(dates)].sort_values("date").drop_duplicates("date")
            if observed.empty:
                raise ValueError(f"No daily workbook data for {env}")
            dates = dates[dates > observed.date.max()]
            if not len(dates):
                if len(observed) != 150:
                    raise ValueError(f"Interior weather gap for {env}")
                parts.append(canonicalize(observed))
                continue
            cache = raw / "nasa_power_extension_cache" / f"{env}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}.json"
            if cache.exists():
                path = cache
        if crop == "rice":
            location = env.split("_")[1]
            historic = raw / "raw_json" / f"{location}_19961029_20200515.json"
            if historic.is_file():
                path = historic
        if path.is_file():
            payload = json.loads(path.read_text())
        elif fetch:
            query = urlencode(dict(parameters=",".join(fields), community="AG", format="JSON",
                                   latitude=site["latitude"], longitude=site["longitude"],
                                   start=dates[0].strftime("%Y%m%d"), end=dates[-1].strftime("%Y%m%d")))
            with urlopen(config["endpoint"] + "?" + query, timeout=120) as response:
                payload = json.load(response)
            raw.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))
        else:
            raise FileNotFoundError(f"Provide {path} or explicitly use --fetch-power")
        parameters = payload["properties"]["parameter"]
        if crop == "rice":
            expected = {"T2M": "C", "T2M_MAX": "C", "T2M_MIN": "C", "RH2M": "%",
                        "PRECTOTCORR": "mm/day", "ALLSKY_SFC_SW_DWN": "MJ/m^2/day"}
            for field, unit in expected.items():
                if payload["parameters"][field]["units"] != unit:
                    raise ValueError(f"Unexpected POWER units for {field}, expected {unit}")
        frame = pd.DataFrame({key: [parameters[key][d.strftime("%Y%m%d")] for d in dates]
                              for key in fields})
        if frame.le(-900).any().any() or not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Incomplete daily data for {env}")
        frame = frame.assign(env=env, date=dates, latitude=site["latitude"], longitude=site["longitude"])
        if crop == "faba":
            if observed is not None:
                frame = pd.concat([observed, frame], ignore_index=True, sort=False)
            parts.append(canonicalize(frame))
        else:
            daily = add_canonical_environment(frame, tmean_c="T2M", tmax_c="T2M_MAX", tmin_c="T2M_MIN",
                                               precip="PRECTOTCORR", radiation="ALLSKY_SFC_SW_DWN")
            daily["HUMIDITY"] = daily.RH2M
            daily["RAD_SUM"] = daily.ALLSKY_SFC_SW_DWN
            parts.append(daily[["env", "date", *ENV_COLS]])
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", choices=["apple", "faba", "wheat", "rice"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch-power", action="store_true", help="Fetch missing NASA POWER JSON files")
    args = parser.parse_args()
    crop, raw = args.crop, args.raw
    if crop == "apple":
        result = apple_weather(raw, environment_order(crop))[0]
    elif crop == "wheat":
        table = load_columns(raw, ["genotype_id", "yearsite_uid", "sowing_date", "harvest_date"])
        table = table[table.genotype_id.map(canonical_id).isin(samples(crop).ID)].copy()
        table["env"] = table.yearsite_uid.astype(str).str.strip()
        meta = table.groupby("env", as_index=False).agg(sowing_date=("sowing_date", "min"),
                                                         harvest_date=("harvest_date", "max"))
        result = wheat_weather(raw, meta.sort_values("sowing_date"))[0]
    else:
        result = power_series(crop, raw, args.fetch_power)
        if not np.isfinite(result.drop(columns=["env", "date"]).to_numpy(float)).all():
            raise ValueError("Missing values in the derived POWER channels")
    result["date"] = pd.to_datetime(result.date).dt.strftime("%Y-%m-%d")
    if (set(result.env) != set(environment_order(crop)) or result.duplicated(["env", "date"]).any()
            or not result.groupby("env").size().eq(365 if crop == "apple" else 150).all()):
        raise ValueError("Environment coverage differs from the study inventory")
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "weather.csv", index=False)


if __name__ == "__main__":
    main()
