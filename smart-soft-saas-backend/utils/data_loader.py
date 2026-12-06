"""Strict CSV parsing without imputation, filtering, or feature engineering.

Source frames are cached by resolved paths, modification times, and file sizes.
Public functions return independent copies so callers cannot corrupt the cache.
"""

from functools import lru_cache
from pathlib import Path
import warnings

import pandas as pd

from .config import DATASETS_DIR, get_dataset_config

PRSA_STATIONS = frozenset({
    "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
    "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
})
FileSignature = tuple[Path, int, int]


def _signature(path: Path) -> FileSignature:
    path = path.resolve(strict=True)
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


def _read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            return pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="error", index_col=False, **kwargs)
    except (pd.errors.ParserError, pd.errors.ParserWarning, UnicodeError, ValueError) as exc:
        raise ValueError(f"CSV parsing failed for {path}: {exc}") from exc


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing required columns: {missing}")


def _numeric(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    for column in columns:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}: invalid numeric value in column {column!r}: {exc}") from exc


def _validate_timestamps(timestamps: pd.Series, frame: pd.DataFrame, path: Path) -> None:
    bad = timestamps.isna()
    if bad.any():
        # Index + 2 accounts for the header and zero-based row index.
        rows = (frame.index[bad][:5] + 2).tolist()
        raise ValueError(f"{path}: {int(bad.sum())} malformed timestamps; CSV rows {rows}.")


@lru_cache(maxsize=2)
def _air_quality_cached(signature: FileSignature) -> pd.DataFrame:
    path = signature[0]
    frame = _read_csv(path, sep=";", decimal=",").dropna(how="all").dropna(axis=1, how="all")
    config = get_dataset_config("co")
    _require_columns(frame, ("Date", "Time", *config.feature_columns, "CO(GT)", "NOx(GT)"), path)
    date = frame["Date"].astype("string")
    time = frame["Time"].astype("string")
    valid_format = (
        date.str.fullmatch(r"\d{2}/\d{2}/\d{4}")
        & time.str.fullmatch(r"\d{2}\.\d{2}\.\d{2}")
    ).fillna(False)
    timestamps = pd.to_datetime(
        (date + " " + time).where(valid_format),
        format="%d/%m/%Y %H.%M.%S", exact=True, errors="coerce",
    )
    _validate_timestamps(timestamps, frame, path)
    numeric_columns = [column for column in frame if column not in ("Date", "Time")]
    _numeric(frame, numeric_columns, path)
    frame["timestamp"] = timestamps
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def load_air_quality(source_path: Path | str | None = None) -> pd.DataFrame:
    """Read AirQuality using explicit day/month/year dates; retain -200 markers."""
    path = Path(source_path) if source_path is not None else get_dataset_config("co").source_path
    return _air_quality_cached(_signature(path)).copy(deep=True)


@lru_cache(maxsize=2)
def _prsa_cached(signatures: tuple[FileSignature, ...], require_all: bool = True) -> pd.DataFrame:
    frames = []
    config = get_dataset_config("so2")
    measurements = tuple(dict.fromkeys((*config.feature_columns, "SO2")))
    required = ("year", "month", "day", "hour", "station", *measurements)
    for signature in signatures:
        path = signature[0]
        frame = _read_csv(path, na_values=["NA", ""])
        _require_columns(frame, required, path)
        stations = set(frame["station"].dropna().unique())
        expected_station = path.stem.removeprefix("PRSA_Data_").split("_")[0]
        if frame.empty or frame["station"].isna().any() or stations != {expected_station}:
            raise ValueError(f"{path}: station identifiers must equal {expected_station!r}; found {stations}.")
        numeric_columns = [*dict.fromkeys(("year", "month", "day", "hour", *measurements))]
        numeric_columns.remove("wd")
        _numeric(frame, numeric_columns, path)
        components = frame[["year", "month", "day", "hour"]]
        valid = (
            components.notna().all(axis=1)
            & components.mod(1).eq(0).all(axis=1)
            & frame["hour"].between(0, 23)
            & frame["month"].between(1, 12)
            & frame["day"].between(1, 31)
        )
        timestamps = pd.to_datetime(components.where(valid), errors="coerce")
        _validate_timestamps(timestamps, frame, path)
        frame["timestamp"] = timestamps
        frames.append(frame.drop(columns=["No"], errors="ignore"))
    combined = pd.concat(frames, ignore_index=True)
    stations = set(combined["station"].unique())
    if require_all and stations != PRSA_STATIONS:
        raise ValueError(f"Expected 12 PRSA stations; missing {sorted(PRSA_STATIONS - stations)}, unexpected {sorted(stations - PRSA_STATIONS)}.")
    return combined.sort_values(["station", "timestamp"], kind="stable").reset_index(drop=True)


def load_prsa(source_path: Path | str | None = None) -> pd.DataFrame:
    """Read exactly 12 station files recursively, retaining station boundaries."""
    root = Path(source_path) if source_path is not None else DATASETS_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"PRSA source directory not found: {root}")
    files = sorted(root.rglob("PRSA_Data_*.csv"))
    if not files:
        raise FileNotFoundError(f"No PRSA_Data_*.csv files found under {root}")
    if len(files) != 12:
        raise ValueError(f"Expected 12 PRSA station files under {root}; found {len(files)}.")
    return _prsa_cached(tuple(_signature(path) for path in files)).copy(deep=True)


def load_dataset(dataset_id: str, *, station: str | None = None) -> pd.DataFrame:
    """Return timestamp, optional station, configured predictors, and response."""
    config = get_dataset_config(dataset_id)
    if config.dataset_id == 'thermal':
        # Preserve acquisition flags/timing for thermal supervision and audit.
        frame=_read_csv(config.source_path,parse_dates=['timestamp','mqtt_received_at','hardware_started_at','hardware_sampled_at'])
        _require_columns(frame,('timestamp',*config.feature_columns,config.target_column,'sensor_status'),config.source_path)
        _numeric(frame,[*config.feature_columns,config.target_column],config.source_path)
        if frame.timestamp.isna().any() or frame.timestamp.duplicated().any() or not frame.timestamp.is_monotonic_increasing:
            raise ValueError('Thermal acquisition timestamps must be valid, unique and chronological.')
        return frame.copy()
    if config.source_name == 'Bolzano HomeCoach':
        frame = _read_csv(config.source_path,parse_dates=['timestamp'])
        if frame.timestamp.isna().any() or frame.timestamp.duplicated().any() or not frame.timestamp.is_monotonic_increasing:
            raise ValueError('Processed Bolzano data must have valid, unique chronological hourly timestamps.')
        if not frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            raise ValueError('Processed Bolzano grid must retain missing hourly slots explicitly.')
    elif station is not None and config.station_column:
        # A station is an independent source file. Parse it with the identical
        # strict checks, without materializing/caching the twelve-station archive.
        if station not in PRSA_STATIONS:raise ValueError('Unknown station.')
        files=list(config.source_path.rglob(f'PRSA_Data_{station}_*.csv'))
        if len(files)!=1:raise ValueError(f'Expected one source file for {station}; found {len(files)}.')
        frame=_prsa_cached.__wrapped__((_signature(files[0]),),require_all=False)
    else:
        frame = load_air_quality(config.source_path) if config.source_name == "AirQualityUCI" else load_prsa(config.source_path)
    columns = [config.timestamp_column]
    if config.station_column:
        columns.append(config.station_column)
    columns.extend((*config.feature_columns, config.target_column))
    _require_columns(frame, tuple(columns), config.source_path)
    return frame.loc[:, columns].copy()
