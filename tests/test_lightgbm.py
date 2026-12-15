# Tests de la régression par quantiles LightGBM : colonnes, ordre des quantiles, absence de fuite.
from datetime import datetime

import polars as pl
import pytest

pytest.importorskip("lightgbm")

from src.backtest import Pli, decouper  # noqa: E402
from src.features import construire_features  # noqa: E402
from src.forecasting import (  # noqa: E402
    colonnes_features,
    entrainer_lightgbm_quantiles,
    predire_quantiles,
)

PARAMS_RAPIDES = {"n_estimators": 30, "num_leaves": 15, "min_child_samples": 20}


def jeu_features(horizon: int = 1) -> pl.DataFrame:
    n = 300 * 24
    df = (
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
            pl.lit(False).alias("conso_interpolee"),
        )
        .drop("i")
    )
    return construire_features(df, horizon)


def test_colonnes_features():
    jeu = jeu_features()
    colonnes = colonnes_features(jeu)
    assert not {"y", "ts_utc", "origine_utc", "conso_interpolee"} & set(colonnes)
    assert "temp_cible" in colonnes
    assert not [c for c in colonnes_features(jeu, sans_temperature=True) if c.startswith("temp_")]


def test_quantiles_ordonnes_et_forme():
    jeu = jeu_features()
    colonnes = colonnes_features(jeu)
    train, test = jeu[:5000], jeu[5000:6000]
    modeles = entrainer_lightgbm_quantiles(train, colonnes, params=PARAMS_RAPIDES)
    prev = predire_quantiles(modeles, test, colonnes)
    assert prev.height == test.height
    assert (
        prev.filter((pl.col("p10") > pl.col("p50")) | (pl.col("p50") > pl.col("p90"))).height == 0
    )
    assert {"croisement", "p10", "p50", "p90"} <= set(prev.columns)


def test_cibles_du_test_sans_influence_sur_les_predictions():
    jeu = jeu_features(24)
    colonnes = colonnes_features(jeu)
    debut = jeu["ts_utc"][6000]
    pli = Pli("test", debut, jeu["ts_utc"][7000])
    perturbe = jeu.with_columns(
        pl.when(pl.col("ts_utc") >= debut).then(1e9).otherwise(pl.col("y")).alias("y")
    )
    resultats = []
    for donnees in (jeu, perturbe):
        train, test = decouper(donnees, pli, 24)
        modeles = entrainer_lightgbm_quantiles(
            train, colonnes, quantiles=(0.5,), params=PARAMS_RAPIDES
        )
        resultats.append(predire_quantiles(modeles, test, colonnes)["p50"].to_list())
    assert resultats[0] == pytest.approx(resultats[1])
