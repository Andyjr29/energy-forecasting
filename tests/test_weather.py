# Tests du client Open-Meteo (sans accès réseau).

import polars as pl

from src.weather import parse_hourly


def test_parse_hourly_utc_et_types():
    payload = {
        "hourly": {
            "time": ["2020-01-01T00:00", "2020-01-01T01:00"],
            "temperature_2m": [3.5, None],
        }
    }
    df = parse_hourly(payload, ["temperature_2m"])
    assert df.columns == ["ts_utc", "temperature_2m"]
    assert df.schema["ts_utc"] == pl.Datetime("us", "UTC")
    assert df.schema["temperature_2m"] == pl.Float64
    assert df["temperature_2m"].null_count() == 1


def test_parse_hourly_reponse_invalide():
    import pytest

    with pytest.raises(ValueError):
        parse_hourly({"error": True}, ["temperature_2m"])
