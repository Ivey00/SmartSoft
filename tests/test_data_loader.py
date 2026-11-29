"""Synthetic unit fixtures plus explicitly marked real-data smoke checks."""

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from utils import data_loader
from utils import config as config_module
from utils.config import DATASETS_DIR, PROJECT_ROOT, get_dataset_config
from utils.data_inspection import generate_reports, inspect_dataset
from utils.data_loader import PRSA_STATIONS, load_air_quality, load_dataset, load_prsa


@pytest.fixture
def air_path(tmp_path: Path) -> Path:
    path = tmp_path / "AirQualityUCI.csv"
    path.write_text(
        "Date;Time;CO(GT);PT08.S1(CO);PT08.S2(NMHC);NOx(GT);PT08.S3(NOx);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;\n"
        "03/04/2004;01.00.00;2,6;1360;1046;166;1056;1692;1268;13,6;48,9;0,7578;;\n"
        "04/03/2004;23.00.00;-200;1292;955;103;1174;1559;972;13,3;48,0;0,7255;;\n"
        ";;;;;;;;;;;;;\n", encoding="utf-8",
    )
    return path


@pytest.fixture
def prsa_root(tmp_path: Path) -> Path:
    root = tmp_path / "nested" / "stations"
    root.mkdir(parents=True)
    for station in sorted(PRSA_STATIONS):
        (root / f"PRSA_Data_{station}_test.csv").write_text(
            "No,year,month,day,hour,PM2.5,PM10,SO2,NO2,CO,O3,TEMP,PRES,DEWP,RAIN,wd,WSPM,station\n"
            f"2,2013,3,1,1,NA,8,NA,7,300,77,-1.1,1023.2,-18.2,0,NA,4.7,{station}\n"
            f"1,2013,3,1,0,4,4,4,7,300,77,-0.7,1023,-18.8,0,NNW,4.4,{station}\n",
            encoding="utf-8",
        )
    return tmp_path


@pytest.mark.parametrize("dataset_id,target,count", [("co", "CO(GT)", 8), ("nox", "NOx(GT)", 8), ("so2", "SO2", 11), ("o3", "O3", 11)])
def test_configuration(dataset_id: str, target: str, count: int) -> None:
    config = get_dataset_config(dataset_id)
    assert config.target_column == target
    assert len(config.feature_columns) == len(set(config.feature_columns)) == count
    assert target not in config.feature_columns
    assert config.source_path.is_relative_to(PROJECT_ROOT)
    assert config.sampling_frequency == "1h"
    assert config.timestamp_column == "timestamp"
    assert config.target_unit
    assert config.dataset_id == get_dataset_config(dataset_id.upper()).dataset_id
    assert config.station_column == ("station" if dataset_id in {"so2", "o3"} else None)
    assert config.categorical_columns == (("wd",) if dataset_id in {"so2", "o3"} else ())
    with pytest.raises(FrozenInstanceError):
        config.target_column = "changed"


@pytest.mark.parametrize("dataset_id", ["", "bad", "D1", None, 1])
def test_invalid_id(dataset_id: str) -> None:
    with pytest.raises(ValueError, match="Unknown dataset ID"):
        load_dataset(dataset_id)


def test_air_csv_parsing_and_sentinel(air_path: Path) -> None:
    data = load_air_quality(air_path)
    assert len(data) == 2
    assert not any(str(col).startswith("Unnamed") for col in data)
    assert data.timestamp.tolist() == [pd.Timestamp("2004-03-04 23:00"), pd.Timestamp("2004-04-03 01:00")]
    assert data.timestamp.is_monotonic_increasing
    assert data["CO(GT)"].tolist() == [-200, 2.6]
    assert data["CO(GT)"].isna().sum() == 0
    assert data["AH"].iloc[1] == pytest.approx(0.7578)
    for col in get_dataset_config("co").feature_columns:
        assert pd.api.types.is_numeric_dtype(data[col])


@pytest.mark.parametrize("bad_date,bad_time", [("2004-04-03", "01.00.00"), ("31/02/2004", "01.00.00"), ("03/04/2004", "25.00.00"), ("03/04/2004", "01:00:00")])
def test_air_invalid_timestamp(air_path: Path, bad_date: str, bad_time: str) -> None:
    content = air_path.read_text().replace("03/04/2004;01.00.00", f"{bad_date};{bad_time}")
    air_path.write_text(content)
    with pytest.raises(ValueError, match=r"malformed timestamps; CSV rows \[2\]"):
        load_air_quality(air_path)


def test_air_missing_column(air_path: Path) -> None:
    air_path.write_text(air_path.read_text().replace("CO(GT)", "wrong", 1))
    with pytest.raises(ValueError, match="missing required columns.*CO"):
        load_air_quality(air_path)


def test_air_malformed_numeric(air_path: Path) -> None:
    air_path.write_text(air_path.read_text().replace("2,6", "broken"))
    with pytest.raises(ValueError, match="invalid numeric value.*CO"):
        load_air_quality(air_path)


def test_air_malformed_csv(air_path: Path) -> None:
    with air_path.open("a") as stream:
        stream.write(";".join(["bad"] * 30) + "\n")
    with pytest.raises(ValueError, match="CSV parsing failed"):
        load_air_quality(air_path)


def test_air_first_row_extra_fields_not_silently_used_as_index(air_path: Path) -> None:
    air_path.write_text(air_path.read_text().replace("03/04/2004;", "extra;03/04/2004;"))
    with pytest.raises(ValueError, match="CSV parsing failed|malformed timestamps"):
        load_air_quality(air_path)


def test_prsa_parsing_and_station_boundaries(prsa_root: Path) -> None:
    data = load_prsa(prsa_root)
    assert len(data) == 24
    assert set(data.station) == PRSA_STATIONS
    assert "No" not in data
    assert data.SO2.isna().sum() == 12
    assert data.wd.isna().sum() == 12
    assert data.equals(data.sort_values(["station", "timestamp"]).reset_index(drop=True))
    for _, station in data.groupby("station"):
        assert station.timestamp.tolist() == [pd.Timestamp("2013-03-01 00:00"), pd.Timestamp("2013-03-01 01:00")]


def test_prsa_missing_files(tmp_path: Path, prsa_root: Path) -> None:
    empty = tmp_path / "nested" / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No PRSA"):
        load_prsa(empty)


def test_prsa_wrong_file_count(prsa_root: Path) -> None:
    next(prsa_root.rglob("PRSA_Data_*.csv")).unlink()
    with pytest.raises(ValueError, match="Expected 12.*found 11"):
        load_prsa(prsa_root)


@pytest.mark.parametrize("old,new,match", [
    ("SO2,NO2", "wrong,NO2", "missing required columns"),
    ("2013,3,1,1", "2013,2,30,1", "malformed timestamps"),
    ("2013,3,1,1", "2013,3,1,24", "malformed timestamps"),
    ("2013,3,1,1", "2013,3,1,0.5", "malformed timestamps"),
    (",300,77,", ",broken,77,", "invalid numeric value"),
    ("Aotizhongxin", "Unknown", "station identifiers"),
])
def test_prsa_bad_values(prsa_root: Path, old: str, new: str, match: str) -> None:
    path = next(prsa_root.rglob("PRSA_Data_Aotizhongxin_*.csv"))
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=match):
        load_prsa(prsa_root)


def test_prsa_unexpected_station_set(prsa_root: Path) -> None:
    path = next(prsa_root.rglob("PRSA_Data_Aotizhongxin_*.csv"))
    path.write_text(path.read_text().replace("Aotizhongxin", "Unexpected"))
    path.rename(path.with_name("PRSA_Data_Unexpected_test.csv"))
    with pytest.raises(ValueError, match="Expected 12 PRSA stations"):
        load_prsa(prsa_root)


def test_cache_reuses_source_and_returns_independent_frames(air_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = data_loader._read_csv
    calls = []

    def tracked(path: Path, **kwargs: object) -> pd.DataFrame:
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(data_loader, "_read_csv", tracked)
    first = load_air_quality(air_path)
    first.loc[0, "CO(GT)"] = 99
    assert load_air_quality(air_path)["CO(GT)"].iloc[0] == -200
    assert len(calls) == 1
    air_path.write_text(air_path.read_text().replace("2,6", "12,6"))
    assert load_air_quality(air_path)["CO(GT)"].iloc[1] == 12.6
    assert len(calls) == 2


def test_inspection_gaps_duplicates_and_missingness() -> None:
    config = get_dataset_config("co")
    data = pd.DataFrame({column: [1.0] * 4 for column in (*config.feature_columns, config.target_column)})
    data["CO(GT)"] = [-200, float("nan"), 2, 2]
    data["timestamp"] = pd.to_datetime(["2004-03-10 00:00", "2004-03-10 01:00", "2004-03-10 03:00", "2004-03-10 03:00"])
    report = inspect_dataset("co", data)
    assert report["missing_target_percentage"] == 50
    assert report["missing_values"]["CO(GT)"]["count"] == 1
    assert report["invalid_minus_200_counts"]["CO(GT)"] == 1
    assert report["duplicate_rows"] == report["duplicate_timestamps_within_station"] == 1
    assert report["temporal_gap_count"] == report["missing_hourly_observations"] == 1
    assert report["target_descriptive_statistics"]["min"] == -200
    json.dumps(report, allow_nan=False)
    assert data["CO(GT)"].iloc[0] == -200


def test_inspection_does_not_join_stations(prsa_root: Path) -> None:
    report = inspect_dataset("so2", load_prsa(prsa_root))
    assert report["number_of_stations"] == 12
    assert report["missing_target_percentage"] == 50
    assert report["duplicate_timestamps_within_station"] == 0
    assert report["temporal_gap_count"] == 0
    assert report["unique_categorical_values"]["wd"] == ["NNW"]
    assert set(report["observations_per_station"].values()) == {2}


def test_unified_loading_reports_and_shared_source_cache(
    air_path: Path, prsa_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for dataset_id in ("co", "nox", "so2", "o3"):
        original_config = get_dataset_config(dataset_id)
        path = air_path if dataset_id in {"co", "nox"} else prsa_root
        monkeypatch.setitem(config_module._CONFIGS, dataset_id, replace(original_config, source_path=path))
    original_read = data_loader._read_csv
    calls = []

    def tracked(path: Path, **kwargs: object) -> pd.DataFrame:
        calls.append(path)
        return original_read(path, **kwargs)

    monkeypatch.setattr(data_loader, "_read_csv", tracked)
    reports = generate_reports(tmp_path / "reports")
    assert len(calls) == 13  # One AirQuality read, twelve PRSA reads for all tasks.
    assert len(reports) == 4
    for dataset_id, expected_rows in (("co", 2), ("nox", 2), ("so2", 24), ("o3", 24)):
        report_path = tmp_path / "reports" / f"{dataset_id}_inspection.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["number_of_observations"] == expected_rows
        assert report["target"] not in report["feature_columns"]
    markdown = (tmp_path / "reports" / "dataset_inspection.md").read_text(encoding="utf-8")
    assert "Reproduce from the SmartSoft root" in markdown
    assert len(calls) == 13


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@pytest.mark.smoke
def test_real_sources_load_without_modification() -> None:
    paths = [DATASETS_DIR / "AirQualityUCI.csv", *sorted(DATASETS_DIR.rglob("PRSA_Data_*.csv"))]
    before = {path: _hash(path) for path in paths}
    for dataset_id in ("co", "nox", "so2", "o3"):
        config = get_dataset_config(dataset_id)
        data = load_dataset(dataset_id)
        assert not data.empty
        assert data.timestamp.notna().all()
        expected = ["timestamp"] + (["station"] if config.station_column else []) + [*config.feature_columns, config.target_column]
        assert list(data.columns) == expected
        if config.station_column:
            assert set(data.station) == PRSA_STATIONS
            assert all(group.timestamp.is_monotonic_increasing for _, group in data.groupby("station"))
        else:
            assert data.timestamp.is_monotonic_increasing
            assert data.eq(-200).any().any()
        assert inspect_dataset(dataset_id, data)["loading_status"] == "success"
    assert {path: _hash(path) for path in paths} == before
