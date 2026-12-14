# Tests du feature engineering : calendrier, structure et absence de fuite temporelle.
from datetime import datetime

import polars as pl
import pytest

from src.features import construire_features, jours_feries_france


def jeu_synthetique(n_jours: int = 400) -> pl.DataFrame:
    n = n_jours * 24
    return (
        pl.DataFrame(
            {
                "ts_utc": pl.datetime_range(
                    datetime(2022, 1, 1),
                    datetime(2022, 1, 1) + pl.duration(hours=n - 1),
                    interval="1h",
                    time_zone="UTC",
                    eager=True,
                )
            }
        )
        .with_row_index("i")
        .with_columns(
            (50000 + 8000 * (pl.col("i") * 2 * 3.14159 / 24).sin() + pl.col("i") % 97 * 10).alias(
                "conso_mw"
            ),
            (10 + 8 * (pl.col("i") * 2 * 3.14159 / 8760).sin()).alias("temp_moyenne"),
        )
        .drop("i")
    )


def test_jours_feries_connus():
    feries = jours_feries_france(2020, 2020)
    assert datetime(2020, 5, 1).date() in feries
    assert datetime(2020, 7, 14).date() in feries


def test_lags_selon_horizon():
    df = jeu_synthetique()
    f1 = construire_features(df, 1)
    f24 = construire_features(df, 24)
    assert "conso_lag_1h" in f1.columns
    assert "conso_lag_1h" not in f24.columns
    assert {"conso_lag_24h", "conso_lag_168h"} <= set(f24.columns)


def test_grille_non_continue_refusee():
    df = jeu_synthetique().filter(
        pl.col("ts_utc") != datetime(2022, 3, 1, 12, tzinfo=__import__("zoneinfo").ZoneInfo("UTC"))
    )
    with pytest.raises(ValueError):
        construire_features(df, 1)


@pytest.mark.parametrize("horizon", [1, 24])
def test_absence_de_fuite_temporelle(horizon):
    df = jeu_synthetique()
    coupure = df["ts_utc"][5000]
    perturbe = df.with_columns(
        pl.when(pl.col("ts_utc") > coupure)
        .then(1e9)
        .otherwise(pl.col("conso_mw"))
        .alias("conso_mw")
    )
    a = construire_features(df, horizon)
    b = construire_features(perturbe, horizon)
    cols = [c for c in a.columns if c.startswith("conso_") and c != "conso_interpolee"]
    j = a.join(b, on="ts_utc", suffix="_b")
    # Heures cibles dont l'origine est antérieure ou égale à la coupure : features inchangées
    sures = j.filter(pl.col("origine_utc") <= coupure)
    for c in cols:
        assert sures[c].to_list() == sures[f"{c}_b"].to_list(), c
    # Le test est discriminant : au-delà de la coupure, les features changent bien
    apres = j.filter(pl.col("origine_utc") > coupure)
    assert any(apres[c].to_list() != apres[f"{c}_b"].to_list() for c in cols)
