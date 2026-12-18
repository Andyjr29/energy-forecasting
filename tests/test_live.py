# Tests des données temps réel : agrégation, parité hors ligne / en ligne, moyenne météo.
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.features import construire_features
from src.live import (
    agreger_horaire,
    construire_features_live,
    derniere_origine_complete,
    parser_conso,
)
from src.weather import poids_egaux, temperature_moyenne


def serie_horaire(n_heures: int = 24 * 40) -> pl.DataFrame:
    debut = datetime(2026, 3, 1, tzinfo=UTC)
    return (
        pl.DataFrame({"ts_utc": [debut + timedelta(hours=i) for i in range(n_heures)]})
        .with_row_index("i")
        .with_columns(
            (50000 + 8000 * (pl.col("i") * 2 * 3.14159 / 24).sin() + pl.col("i") % 89 * 12).alias(
                "conso_mw"
            ),
            (8 + 6 * (pl.col("i") * 2 * 3.14159 / 240).sin()).alias("temp_moyenne"),
        )
        .drop("i")
    )


def test_agregation_horaire_et_origine():
    debut = datetime(2026, 5, 1, tzinfo=UTC)
    quart = pl.DataFrame(
        {
            "ts_utc": [debut + timedelta(minutes=15 * i) for i in range(10)],
            "consommation": [100.0, 102.0, 98.0, 100.0, 200.0, 200.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    horaire = agreger_horaire(quart)
    assert horaire["conso_mw"].to_list() == [100.0, 200.0, 300.0]
    assert horaire["n_obs"].to_list() == [4, 4, 2]
    assert derniere_origine_complete(horaire, 4) == debut + timedelta(hours=1)


def test_parser_conso_filtre_nulls_et_doublons():
    brut = pl.DataFrame(
        {
            "date_heure": [
                datetime(2026, 5, 1, 1),
                datetime(2026, 5, 1, 0),
                datetime(2026, 5, 1, 0),
                datetime(2026, 5, 1, 2),
            ],
            "consommation": [10, 20, 20, None],
        }
    )
    out = parser_conso(brut)
    assert out.height == 2
    assert out["ts_utc"].is_sorted()
    assert out.schema["ts_utc"] == pl.Datetime("us", "UTC")


@pytest.mark.parametrize("horizon", [1, 24])
def test_parite_features_en_ligne_et_hors_ligne(horizon):
    complet = serie_horaire()
    hors_ligne = construire_features(complet, horizon)
    origine = complet["ts_utc"][600]
    cible = origine + timedelta(hours=horizon)
    attendu = hors_ligne.filter(pl.col("ts_utc") == cible)
    en_ligne = construire_features_live(
        complet.filter(pl.col("ts_utc") <= origine).select("ts_utc", "conso_mw"),
        complet.select("ts_utc", "temp_moyenne"),
        origine,
        horizon,
    )
    colonnes = [c for c in attendu.columns if c != "y"]
    for c in colonnes:
        assert (
            en_ligne[c].to_list() == pytest.approx(attendu[c].to_list())
            if attendu[c].dtype.is_float()
            else en_ligne[c].to_list() == attendu[c].to_list()
        ), c
    assert en_ligne["y"][0] is None  # la consommation cible est inconnue à l'origine


def test_features_live_refuse_historique_incomplet():
    complet = serie_horaire()
    origine = complet["ts_utc"][600]
    trou = complet.filter(
        (pl.col("ts_utc") <= origine) & (pl.col("ts_utc") != origine - timedelta(hours=10))
    )
    with pytest.raises(ValueError):
        construire_features_live(
            trou.select("ts_utc", "conso_mw"), complet.select("ts_utc", "temp_moyenne"), origine, 1
        )


def test_temperature_moyenne_ponderee():
    ts = [datetime(2026, 1, 1, h, tzinfo=UTC) for h in range(3)]
    a = pl.DataFrame({"ts_utc": ts, "temperature_2m": [10.0, 12.0, None]})
    b = pl.DataFrame({"ts_utc": ts, "temperature_2m": [20.0, 22.0, 24.0]})
    res = temperature_moyenne({"a": a, "b": b}, poids_egaux(["a", "b"]))
    assert res["temp_moyenne"].to_list() == pytest.approx(
        [15.0, 17.0]
    )  # l'heure à valeur manquante est écartée


def test_meteo_ancienne_non_requise():
    complet = serie_horaire()
    origine = complet["ts_utc"][600]
    meteo = complet.select("ts_utc", "temp_moyenne").filter(
        pl.col("ts_utc") >= origine - timedelta(hours=40)
    )
    ligne = construire_features_live(
        complet.filter(pl.col("ts_utc") <= origine).select("ts_utc", "conso_mw"), meteo, origine, 24
    )
    assert ligne.height == 1


def test_parser_conso_unite_milliseconde_et_entiers():
    brut = pl.DataFrame(
        {
            "date_heure": [
                datetime(2026, 5, 1, 0, 15, tzinfo=UTC),
                datetime(2026, 5, 1, 0, 0, tzinfo=UTC),
            ],
            "consommation": [51000, 50000],
        },
        schema={"date_heure": pl.Datetime("ms", "UTC"), "consommation": pl.Int64},
    )
    out = parser_conso(brut)
    assert out.schema["ts_utc"] == pl.Datetime("us", "UTC")
    assert out.schema["consommation"] == pl.Float64
    assert out["consommation"].to_list() == [50000.0, 51000.0]


def test_heures_completes_depuis_export_brut():
    from src.live import heures_completes

    debut = datetime(2026, 5, 1, tzinfo=UTC)
    brut = pl.DataFrame(
        {
            "date_heure": [debut + timedelta(minutes=15 * i) for i in range(10)],
            "consommation": [100, 100, 100, 100, 200, 200, 200, 200, 300, 300],
        },
        schema={"date_heure": pl.Datetime("ms", "UTC"), "consommation": pl.Int64},
    )
    out = heures_completes(brut)
    assert out["conso_mw"].to_list() == [
        100.0,
        200.0,
    ]  # la dernière heure (2 quarts d'heure) est incomplète
