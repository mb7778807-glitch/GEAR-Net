"""Archived crop-specific daily aggregation and weather feature formulas."""

import pandas as pd
import numpy as np

from common import has_sequence, parquet_files, read_xlsx_first_sheet


CANONICAL_ENV_COLS = [
    "TMAX", "TMIN", "DL", "GDD", "PTT", "PTR", "PTD1", "PTD2",
    "PTS", "PRECIP", "DTR", "PET", "H20.balance",
]


def astronomical_daylength_hours(latitude_deg: pd.Series, dates: pd.Series) -> np.ndarray:
    lat = np.deg2rad(pd.to_numeric(latitude_deg, errors="coerce").to_numpy(dtype=float))
    doy = pd.to_datetime(dates).dt.dayofyear.to_numpy(dtype=float)
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    cos_omega = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
    return 24.0 * np.arccos(cos_omega) / np.pi


def add_canonical_environment(
    daily: pd.DataFrame,
    *,
    tmean_c: str,
    tmax_c: str,
    tmin_c: str,
    precip: str,
    radiation: str,
    pet: str | None = None,
    daylength: str | None = None,
) -> pd.DataFrame:
    """Map daily weather to the exact maize stage3 environmental contract.

    Temperatures are converted to Fahrenheit because the maize source table and
    its base-50 GDD are in Fahrenheit. Sequence models standardize channels
    within each training split, but preserving units keeps derived variables
    equivalent across crops.
    """
    out = daily.copy()
    mean_c = pd.to_numeric(out[tmean_c], errors="coerce")
    max_c = pd.to_numeric(out[tmax_c], errors="coerce")
    min_c = pd.to_numeric(out[tmin_c], errors="coerce")
    out["TMAX"] = max_c * 9.0 / 5.0 + 32.0
    out["TMIN"] = min_c * 9.0 / 5.0 + 32.0
    if daylength is None:
        out["DL"] = astronomical_daylength_hours(out["latitude"], out["date"])
    else:
        out["DL"] = pd.to_numeric(out[daylength], errors="coerce")
    mean_f = mean_c * 9.0 / 5.0 + 32.0
    out["GDD"] = (mean_f - 50.0).clip(lower=0.0)
    out["DTR"] = (out["TMAX"] - out["TMIN"]).clip(lower=0.0)
    safe_dl = out["DL"].replace(0.0, np.nan)
    out["PTT"] = out["GDD"] * out["DL"]
    out["PTR"] = (out["GDD"] / safe_dl).fillna(0.0)
    out["PTD1"] = out["DL"] * out["DTR"]
    out["PTD2"] = (out["DTR"] / safe_dl).fillna(0.0)
    rad = pd.to_numeric(out[radiation], errors="coerce").clip(lower=0.0)
    out["PTS"] = rad * (out["GDD"] + 1.0)
    out["PRECIP"] = pd.to_numeric(out[precip], errors="coerce").clip(lower=0.0)
    if pet is None:
        # Hargreaves-style proxy; radiation can be in a source-specific daily
        # scale because model-side channel standardization removes scale.
        out["PET"] = (
            0.0023
            * (mean_c + 17.8).clip(lower=0.0)
            * np.sqrt((max_c - min_c).clip(lower=0.0))
            * (rad + 1.0)
        )
    else:
        out["PET"] = pd.to_numeric(out[pet], errors="coerce").clip(lower=0.0)
    out["H20.balance"] = out["PRECIP"] - out["PET"]
    return out


def to_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace('', np.nan), errors='coerce')


def excel_serial_to_datetime(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors='coerce')
    return pd.to_datetime(vals, unit='D', origin='1899-12-30', errors='coerce')


def apple_weather(raw, env_order: list[str]) -> tuple[pd.DataFrame, dict[str, str], list[str], list[str]]:
    w = read_xlsx_first_sheet(raw / 'Weather_raw.xlsx')
    w['datetime'] = excel_serial_to_datetime(w['Date'])
    w['date'] = w['datetime'].dt.floor('D')
    w['Location'] = w['Location'].astype(str).str.strip()
    for c in ['Temperature', 'Humidity', 'Radiation']:
        w[c] = to_numeric_series(w[c])
    w = w.dropna(subset=['date', 'Location']).copy()

    daily = w.groupby(['Location', 'date'], as_index=False).agg(
        TMAX=('Temperature', 'max'),
        TMIN=('Temperature', 'min'),
        TAVG=('Temperature', 'mean'),
        HUMIDITY=('Humidity', 'mean'),
        RAD_MEAN=('Radiation', 'mean'),
        RAD_SUM=('Radiation', 'sum'),
        DL=('Radiation', lambda x: float(np.sum(pd.to_numeric(x, errors='coerce').fillna(0).to_numpy() > 0))),
    )
    daily['year'] = daily['date'].dt.year.astype(int)
    daily['doy'] = daily['date'].dt.dayofyear.astype(int)
    daily = daily[daily['doy'].between(1, 365)].copy()

    env_meta = pd.DataFrame({'Envir': env_order})
    env_meta['Country'] = env_meta['Envir'].str.split('.').str[0]
    env_meta['Year'] = pd.to_numeric(env_meta['Envir'].str.split('.').str[-1], errors='coerce').astype('Int64')

    rows = []
    sowing = {}
    missing_envs = []
    numeric_cols = [
        'TMAX', 'TMIN', 'DL', 'GDD', 'PTT', 'PTR', 'PTD1', 'PTD2', 'PTS',
        'PRECIP', 'DTR', 'PET', 'H20.balance', 'HUMIDITY', 'RAD_SUM', 'RAD_MEAN'
    ]
    for _, er in env_meta.iterrows():
        env = str(er['Envir'])
        loc = str(er['Country'])
        year = int(er['Year']) if pd.notna(er['Year']) else None
        sub = daily[(daily['Location'].eq(loc)) & (daily['year'].eq(year))].copy()
        if sub.empty:
            missing_envs.append(env)
            continue
        base_dates = pd.DataFrame({'doy': np.arange(1, 366, dtype=int)})
        sub = base_dates.merge(sub, on='doy', how='left')
        sub['env'] = env
        sub['date'] = pd.Timestamp(year=year, month=1, day=1) + pd.to_timedelta(sub['doy'] - 1, unit='D')
        for c in ['TMAX', 'TMIN', 'TAVG', 'HUMIDITY', 'RAD_MEAN', 'RAD_SUM', 'DL']:
            sub[c] = pd.to_numeric(sub[c], errors='coerce')
            sub[c] = sub[c].interpolate(limit_direction='both').ffill().bfill()
            if sub[c].isna().any():
                sub[c] = sub[c].fillna(float(sub[c].median(skipna=True)) if sub[c].notna().any() else 0.0)
        sub['DTR'] = (sub['TMAX'] - sub['TMIN']).clip(lower=0)
        sub['GDD'] = (((sub['TMAX'] + sub['TMIN']) / 2.0) - 10.0).clip(lower=0)
        sub['PTT'] = sub['GDD'] * sub['DL']
        sub['PTR'] = sub['GDD'] / (sub['DL'].replace(0, np.nan)).fillna(1.0)
        sub['PTD1'] = sub['DL'] * sub['DTR']
        sub['PTD2'] = sub['GDD'] * sub['DTR']
        sub['PTS'] = sub['RAD_SUM'].clip(lower=0) * (sub['GDD'] + 1.0)
        # No precipitation exists in the raw apple weather file. Keep a neutral
        # zero column so water-response channels remain schema-compatible; PET
        # and H20.balance are explicit proxy variables and are documented below.
        sub['PRECIP'] = 0.0
        sub['PET'] = (0.0023 * (sub['TAVG'] + 17.8).clip(lower=0) * np.sqrt(sub['DTR'].clip(lower=0)) * (sub['RAD_SUM'].clip(lower=0) + 1.0)).astype(float)
        sub['H20.balance'] = sub['PRECIP'] - sub['PET']
        rows.append(sub[['env', 'date'] + numeric_cols])
        sowing[env] = str(pd.Timestamp(year=year, month=1, day=1).date())

    if not rows:
        raise RuntimeError('No apple environment sequences could be constructed')
    out = pd.concat(rows, ignore_index=True)
    out['date'] = pd.to_datetime(out['date']).dt.strftime('%Y-%m-%d')
    return out, sowing, numeric_cols, missing_envs


WEATHER_COLUMNS = {
    "temperature_air_200cm": ("temperature_air_200cm_values", "temperature_air_200cm_dates", "temperature_air_200cm_times"),
    "humidity_air_200cm": ("humidity_air_200cm_values", "humidity_air_200cm_dates", "humidity_air_200cm_times"),
    "precipitation_200cm": ("precipitation_200cm_values", "precipitation_200cm_dates", "precipitation_200cm_times"),
    "irradiance_solar_200cm": ("irradiance_solar_200cm_values", "irradiance_solar_200cm_dates", "irradiance_solar_200cm_times"),
}


def load_weather_rows(raw, env_order: list[str]) -> dict[str, pd.Series]:
    columns = ["yearsite_uid", "latitude", "longitude"] + [c for triplet in WEATHER_COLUMNS.values() for c in triplet]
    wanted = set(env_order)
    found: dict[str, pd.Series] = {}
    for path in parquet_files(raw):
        data = pd.read_parquet(path, columns=columns)
        data["yearsite_uid"] = data["yearsite_uid"].astype(str)
        for _, row in data[data["yearsite_uid"].isin(wanted - set(found))].iterrows():
            env = str(row["yearsite_uid"])
            if all(has_sequence(row[triplet[0]]) and has_sequence(row[triplet[1]]) for triplet in WEATHER_COLUMNS.values()):
                found[env] = row
        if wanted == set(found):
            break
    missing = sorted(wanted - set(found))
    if missing:
        raise RuntimeError(f"No complete weather row for environments: {missing}")
    return found


def hourly_channel(row: pd.Series, prefix: str) -> pd.DataFrame:
    values_col, dates_col, _ = WEATHER_COLUMNS[prefix]
    values = np.asarray(row[values_col], dtype=np.float64)
    dates = pd.to_datetime(np.asarray(row[dates_col]))
    n = min(len(values), len(dates))
    return pd.DataFrame({"date": dates[:n], prefix: values[:n]}).dropna(subset=["date"])


def wheat_weather(raw, env_meta: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    all_env = []
    weather_rows = load_weather_rows(raw, env_meta["env"].astype(str).tolist())
    for _, meta in env_meta.iterrows():
        env = str(meta["env"])
        row = weather_rows[env]
        temp = hourly_channel(row, "temperature_air_200cm")
        temp["date"] = temp["date"].dt.floor("D")
        temp = temp.groupby("date", as_index=False).agg(
            tmean_c=("temperature_air_200cm", "mean"),
            tmax_c=("temperature_air_200cm", "max"),
            tmin_c=("temperature_air_200cm", "min"),
        )
        humidity = hourly_channel(row, "humidity_air_200cm")
        humidity["date"] = humidity["date"].dt.floor("D")
        humidity = humidity.groupby("date", as_index=False)["humidity_air_200cm"].mean().rename(columns={"humidity_air_200cm": "humidity"})
        precip = hourly_channel(row, "precipitation_200cm")
        precip["date"] = precip["date"].dt.floor("D")
        precip = precip.groupby("date", as_index=False)["precipitation_200cm"].sum(min_count=1).rename(columns={"precipitation_200cm": "precip"})
        radiation = hourly_channel(row, "irradiance_solar_200cm")
        radiation["date"] = radiation["date"].dt.floor("D")
        radiation["positive"] = (pd.to_numeric(radiation["irradiance_solar_200cm"], errors="coerce") > 0).astype(float)
        radiation = radiation.groupby("date", as_index=False).agg(
            radiation=("irradiance_solar_200cm", "sum"), dl=("positive", "sum"),
        )
        daily = temp.merge(humidity, on="date", how="outer").merge(precip, on="date", how="outer").merge(radiation, on="date", how="outer")
        start = pd.to_datetime(meta["sowing_date"])
        end = pd.to_datetime(meta["harvest_date"])
        daily = daily[daily["date"].between(start, end)].sort_values("date").head(150).copy()
        if len(daily) != 150:
            raise RuntimeError(f"{env}: expected 150 daily rows from sowing, got {len(daily)}")
        daily["env"] = env
        daily["latitude"] = float(row["latitude"])
        daily["longitude"] = float(row["longitude"])
        daily = add_canonical_environment(
            daily,
            tmean_c="tmean_c", tmax_c="tmax_c", tmin_c="tmin_c",
            precip="precip", radiation="radiation", daylength="dl",
        )
        all_env.append(daily[["env", "date"] + CANONICAL_ENV_COLS + ["tmean_c", "humidity", "radiation"]])
    out = pd.concat(all_env, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    sowing = dict(zip(env_meta["env"].astype(str), pd.to_datetime(env_meta["sowing_date"]).dt.strftime("%Y-%m-%d")))
    return out, sowing


POWER_COLS = [
    'T2M', 'T2M_MAX', 'GWETROOT', 'PRECTOTCORR', 'EVPTRNS', 'WS2M',
    'RH2M', 'ALLSKY_SFC_PAR_TOT', 'CLRSKY_DAYS',
]


EXTRA_COLS = ['T2M', 'GWETROOT', 'WS2M', 'RH2M', 'ALLSKY_SFC_PAR_TOT', 'CLRSKY_DAYS']


def canonicalize(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    for col in POWER_COLS:
        raw[col] = pd.to_numeric(raw[col], errors='coerce')
    raw['T2M_MIN_EST'] = 2.0 * raw['T2M'] - raw['T2M_MAX']
    out = add_canonical_environment(
        raw, tmean_c='T2M', tmax_c='T2M_MAX', tmin_c='T2M_MIN_EST',
        precip='PRECTOTCORR', radiation='ALLSKY_SFC_PAR_TOT', pet='EVPTRNS',
    )
    return out[['env', 'date'] + CANONICAL_ENV_COLS + EXTRA_COLS]


ENV_COLS = CANONICAL_ENV_COLS + ['HUMIDITY', 'RAD_SUM']


PARAMETERS = ['T2M', 'T2M_MAX', 'T2M_MIN', 'T2M_RANGE', 'T2MDEW', 'RH2M',
              'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN', 'WS2M', 'PS', 'GWETTOP', 'GWETROOT']
