# Tests du suivi : journal, rapprochement, métriques glissantes, alertes de dérive et tableau de bord.
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from src.monitoring import (
    Journal,
    alertes_derive,
    lire_journal,
    metriques_glissantes,
    metriques_quotidiennes,
    rapprocher,
)

REFERENCE = {
    "H+1": {"mape_jour_pct": {"p90": 1.0, "p95": 1.2, "p99": 1.9}},
    "H+24": {"mape_jour_pct": {"p90": 3.0, "p95": 3.9, "p99": 6.2}},
}


def enregistrement(origine: datetime, horizon: int = 1, p50: float = 50000.0) -> dict:
    cible = origine + timedelta(hours=horizon)
    return {
        "horizon_heures": horizon,
        "origine_utc": origine,
        "cible_utc": cible,
        "p10_mw": p50 - 500,
        "p50_mw": p50,
        "p90_mw": p50 + 500,
        "p10_brut_mw": p50 - 400,
        "p90_brut_mw": p50 + 400,
        "alertes": [],
        "modele_entraine_le": "2026-12-15T21:41:36+00:00",
    }


def test_journal_sans_doublon_et_relecture(tmp_path):
    chemin = tmp_path / "j.jsonl"
    journal = Journal(chemin)
    origine = datetime(2026, 12, 1, 10, tzinfo=UTC)
    assert journal.ajouter(enregistrement(origine)) is True
    assert journal.ajouter(enregistrement(origine)) is False  # même prévision
    assert (
        journal.ajouter({**enregistrement(origine, 24), "alertes": ["croisement_quantiles"]})
        is True
    )
    assert (
        Journal(chemin).ajouter(enregistrement(origine)) is False
    )  # doublon repéré après redémarrage
    assert len(chemin.read_text(encoding="utf-8").splitlines()) == 2
    df = lire_journal(chemin)
    assert df.schema["cible_utc"] == pl.Datetime("us", "UTC")
    assert sorted(df["n_alertes"].to_list()) == [0, 1]
    json.loads(chemin.read_text(encoding="utf-8").splitlines()[0])


def donnees(n_jours: int = 20, erreur_pct: float = 0.5):
    debut = datetime(2026, 12, 1, tzinfo=UTC)
    prevs, obs = [], []
    for i in range(n_jours * 24):
        origine = debut + timedelta(hours=i)
        prevs.append(enregistrement(origine))
        obs.append(
            {"ts_utc": origine + timedelta(hours=1), "conso_mw": 50000.0 / (1 + erreur_pct / 100)}
        )
    journal = pl.DataFrame(prevs).with_columns(
        pl.col("origine_utc").dt.cast_time_unit("us"),
        pl.col("cible_utc").dt.cast_time_unit("us"),
        pl.col("alertes").list.len().alias("n_alertes"),
    )
    return journal, pl.DataFrame(obs)


def test_rapprochement_et_metriques():
    prev, obs = donnees(erreur_pct=0.5)
    rapproche = rapprocher(prev, obs)
    assert rapproche.height == prev.height
    assert rapproche["ape_pct"].mean() == pytest.approx(0.5, abs=1e-6)
    assert rapproche["dans_intervalle"].all()
    quot = metriques_quotidiennes(rapproche)
    assert quot["n"].max() == 24
    glis = metriques_glissantes(quot, 7)
    dernier = glis.filter(pl.col("jour") == date(2026, 12, 20))  # dernier jour complet
    assert dernier["n_fen"][0] == 7 * 24
    assert dernier["mape_7j_pct"][0] == pytest.approx(0.5, abs=1e-6)
    assert dernier["couverture_7j"][0] == pytest.approx(1.0)


def test_alertes_derive_declenchees_et_silencieuses():
    prev, obs = donnees(erreur_pct=0.5)
    glis = metriques_glissantes(metriques_quotidiennes(rapprocher(prev, obs)))
    assert alertes_derive(glis, REFERENCE, couverture_min={1: 0.7}).is_empty()

    prev, obs = donnees(erreur_pct=2.5)  # au-dessus du p99 de référence (1,9 %)
    glis = metriques_glissantes(metriques_quotidiennes(rapprocher(prev, obs)))
    alertes = alertes_derive(glis, REFERENCE, couverture_min={1: 0.7})
    assert {"mape_jour_au_dessus_p99", "mape_7j_au_dessus_p90"} <= set(alertes["regle"].to_list())
    assert "critique" in alertes["niveau"].to_list()
    assert alertes.schema["jour"] == pl.Date and isinstance(alertes["jour"][0], date)


def test_couverture_et_jours_incomplets():
    prev, obs = donnees(erreur_pct=0.5)
    obs = obs.with_columns(pl.col("conso_mw") * 1.1)  # observations hors de l'intervalle
    glis = metriques_glissantes(metriques_quotidiennes(rapprocher(prev, obs)))
    alertes = alertes_derive(glis, REFERENCE, couverture_min={1: 0.7})
    assert "couverture_7j_sous_minimum" in alertes["regle"].to_list()
    partielle = metriques_glissantes(metriques_quotidiennes(rapprocher(prev.head(5), obs)))
    assert alertes_derive(
        partielle, REFERENCE, couverture_min={1: 0.7}
    ).is_empty()  # trop peu de prévisions


class ServiceFictif:
    horizons = [1, 24]

    def prevoir(self, horizon):
        cible = datetime(2026, 12, 18, 12, tzinfo=UTC) + timedelta(hours=horizon)
        return {
            "horizon_heures": horizon,
            "origine_utc": datetime(2026, 12, 18, 11, tzinfo=UTC),
            "cible_utc": cible,
            "cible_paris": cible,
            "p10_mw": 58000.0,
            "p50_mw": 60000.0,
            "p90_mw": 62000.0,
            "niveau_intervalle": 0.8,
            "p10_brut_mw": 58500.0,
            "p90_brut_mw": 61500.0,
            "methode_calibration": "cqr_abs",
            "retard_donnees_minutes": 30.0,
            "alertes": ["croisement_quantiles"],
            "modele_entraine_le": "2026-12-15T00:00:00+00:00",
        }


class ServiceEnPanne(ServiceFictif):
    def prevoir(self, horizon):
        raise RuntimeError("source indisponible")


def test_tableau_de_bord_sans_et_avec_donnees(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    chemin = str(Path(__file__).resolve().parents[1] / "monitoring" / "dashboard.py")
    monkeypatch.setenv("DONNEES_MONITORING", str(tmp_path))
    sans = AppTest.from_file(chemin)
    sans.session_state["service_injecte"] = ServiceFictif()
    sans.run(timeout=30)
    assert not sans.exception and any("absentes" in w.value for w in sans.warning)

    prev, obs = donnees()
    rapproche = rapprocher(prev, obs)
    glis = metriques_glissantes(metriques_quotidiennes(rapproche))
    glis.write_parquet(tmp_path / "quotidiennes.parquet")
    alertes_derive(glis, REFERENCE).write_parquet(tmp_path / "alertes.parquet")
    rapproche.write_parquet(tmp_path / "rapproche.parquet")
    (tmp_path / "reference.json").write_text(json.dumps(REFERENCE), encoding="utf-8")
    monkeypatch.setenv("REFERENCE_MONITORING", str(tmp_path / "reference.json"))
    avec = AppTest.from_file(chemin)
    avec.session_state["service_injecte"] = ServiceFictif()
    avec.run(timeout=30)
    assert not avec.exception


def test_onglet_prevision_en_direct(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    chemin = str(Path(__file__).resolve().parents[1] / "monitoring" / "dashboard.py")
    monkeypatch.setenv("DONNEES_MONITORING", str(tmp_path))
    app = AppTest.from_file(chemin)
    app.session_state["service_injecte"] = ServiceFictif()
    app.run(timeout=30)
    app.button[0].click().run(timeout=30)
    assert not app.exception
    valeurs = {m.label: m.value for m in app.metric}
    assert valeurs["P50 (MW)"] == "60 000" and valeurs["P10 (MW)"] == "58 000"
    assert any("croisement_quantiles" in w.value for w in app.warning)

    panne = AppTest.from_file(chemin)
    panne.session_state["service_injecte"] = ServiceEnPanne()
    panne.run(timeout=30)
    panne.button[0].click().run(timeout=30)
    assert not panne.exception and any("source indisponible" in e.value for e in panne.error)
