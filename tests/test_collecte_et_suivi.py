# Tests de l'archive temps réel et de la mise à jour du suivi.
from datetime import UTC, datetime, timedelta

import polars as pl

from src.collecte import mettre_a_jour_stock
from src.monitoring import Journal, actualiser


def heures(debut: datetime, n: int, valeur: float = 50000.0) -> pl.DataFrame:
    return pl.DataFrame(
        {"ts_utc": [debut + timedelta(hours=i) for i in range(n)], "conso_mw": [valeur] * n}
    )


def test_stock_ajout_sans_modifier_l_existant(tmp_path):
    chemin = tmp_path / "stock.parquet"
    debut = datetime(2026, 11, 1, tzinfo=UTC)
    r1 = mettre_a_jour_stock(chemin, heures(debut, 10))
    assert r1["ajoutees"] == 10 and r1["total"] == 10 and r1["heures_manquantes"] == 0

    # chevauchement de 5 heures avec des valeurs différentes : l'existant est conservé
    r2 = mettre_a_jour_stock(chemin, heures(debut + timedelta(hours=5), 10, valeur=1.0))
    assert r2["ajoutees"] == 5 and r2["total"] == 15
    stock = pl.read_parquet(chemin)
    assert stock.filter(pl.col("ts_utc") == debut + timedelta(hours=7))["conso_mw"][0] == 50000.0
    assert stock.filter(pl.col("ts_utc") == debut + timedelta(hours=12))["conso_mw"][0] == 1.0

    # un trou de 3 heures est signalé
    r3 = mettre_a_jour_stock(chemin, heures(debut + timedelta(hours=18), 2))
    assert r3["heures_manquantes"] == 3


def test_actualiser_ecrit_les_fichiers_et_declenche_une_alerte(tmp_path):
    journal = Journal(tmp_path / "j.jsonl")
    debut = datetime(2026, 12, 1, tzinfo=UTC)
    obs = []
    for i in range(20 * 24):
        origine = debut + timedelta(hours=i)
        journal.ajouter(
            {
                "horizon_heures": 1,
                "origine_utc": origine,
                "cible_utc": origine + timedelta(hours=1),
                "p10_mw": 49500.0,
                "p50_mw": 50000.0,
                "p90_mw": 50500.0,
                "p10_brut_mw": 49600.0,
                "p90_brut_mw": 50400.0,
                "alertes": [],
                "modele_entraine_le": "2026-12-15T00:00:00+00:00",
            }
        )
        obs.append(
            {"ts_utc": origine + timedelta(hours=1), "conso_mw": 50000.0 / 1.03}
        )  # erreur de 3 %
    reference = {"H+1": {"mape_jour_pct": {"p90": 1.0, "p95": 1.2, "p99": 1.9}}}
    seuils = {
        "couverture_min_7j": {"1": 0.7},
        "n_min_jour": 12,
        "n_min_fenetre": 84,
        "fenetre_jours": 7,
    }

    resultat = actualiser(
        tmp_path / "j.jsonl", pl.DataFrame(obs), reference, seuils, tmp_path / "sortie"
    )
    assert (
        resultat["ecrit"] and resultat["n_rapproches"] == 20 * 24 - 0 and resultat["n_alertes"] > 0
    )
    for nom in ("rapproche", "quotidiennes", "alertes"):
        assert (tmp_path / "sortie" / f"{nom}.parquet").exists()

    vide = actualiser(
        tmp_path / "absent.jsonl", pl.DataFrame(obs), reference, seuils, tmp_path / "autre"
    )
    assert vide["ecrit"] is False
