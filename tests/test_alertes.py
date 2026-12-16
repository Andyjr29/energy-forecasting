# Tests des références et des alertes sur prévisions anormales.
import polars as pl

from src.alertes import construire_references, evaluer_alertes


def jeu():
    n = 1000
    return pl.DataFrame(
        {
            "y": [50000.0 + (i % 100) * 20 for i in range(n)],
            "conso_lag_1h": [50000.0 + ((i - 1) % 100) * 20 for i in range(n)],
            "temp_cible": [5.0 + (i % 30) * 0.5 for i in range(n)],
            "ferie": [i % 50 == 0 for i in range(n)],
        }
    )


def test_references_et_alertes():
    donnees = jeu()
    refs = construire_references({1: donnees}, {1: ["conso_lag_1h", "temp_cible", "ferie"]})["1"]
    assert refs["plages"]["ferie"] == [0.0, 1.0]
    assert refs["y_plage"] == [50000.0, 51980.0]

    ligne = pl.DataFrame({"conso_lag_1h": [50500.0], "temp_cible": [10.0], "ferie": [False]})
    normal = {"p50": 50510.0, "croisement_quantiles": False}
    assert evaluer_alertes(ligne, normal, refs) == []

    anormal = {"p50": 70000.0, "croisement_quantiles": True}
    ligne_froide = ligne.with_columns(pl.lit(-30.0).alias("temp_cible"))
    alertes = evaluer_alertes(ligne_froide, anormal, refs)
    assert set(alertes) == {
        "variable_hors_plage:temp_cible",
        "croisement_quantiles",
        "prevision_hors_plage_historique",
        "variation_inhabituelle",
    }
