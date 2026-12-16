# Tests de contrat de l'API et du service de prévision (sources fictives, sans réseau).
import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("lightgbm")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import creer_app  # noqa: E402
from api.service import DonneesObsoletes, ServicePrevision  # noqa: E402
from src.alertes import construire_references  # noqa: E402
from src.features import construire_features  # noqa: E402
from src.forecasting import colonnes_features, entrainer_lightgbm_quantiles  # noqa: E402
from src.inference import charger_modeles  # noqa: E402

DEBUT = datetime(2026, 1, 1, tzinfo=UTC)
N = 60 * 24


def serie() -> pl.DataFrame:
    return (
        pl.DataFrame({"ts_utc": [DEBUT + timedelta(hours=i) for i in range(N + 48)]})
        .with_row_index("i")
        .with_columns(
            (50000 + 8000 * (pl.col("i") * 2 * 3.14159 / 24).sin() + pl.col("i") % 97 * 10).alias(
                "conso_mw"
            ),
            (8 + 6 * (pl.col("i") * 2 * 3.14159 / 240).sin()).alias("temp_moyenne"),
        )
        .drop("i")
    )


class SourcesFictives:
    def __init__(self, origine: datetime):
        s = serie()
        self.origine = origine
        self._conso = s.filter(pl.col("ts_utc") <= origine).select("ts_utc", "conso_mw")
        self._meteo = s.select("ts_utc", "temp_moyenne")

    def conso_horaire(self):
        return self._conso, self.origine

    def meteo(self):
        return self._meteo


@pytest.fixture(scope="module")
def modeles_et_references(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("models")
    complet = serie().filter(pl.col("ts_utc") < DEBUT + timedelta(hours=N))
    jeux, cols, meta = {}, {}, {}
    for h in (1, 24):
        jeux[h] = construire_features(complet, h)
        cols[h] = colonnes_features(jeux[h])
        ms = entrainer_lightgbm_quantiles(
            jeux[h], cols[h], params={"n_estimators": 20, "num_leaves": 15, "min_child_samples": 20}
        )
        fichiers = {}
        for q, m in ms.items():
            nom = f"m{h}_q{round(q * 100)}.txt"
            m.booster_.save_model(str(dossier / nom))
            fichiers[str(q)] = nom
        meta[f"H+{h}"] = {
            "horizon_heures": h,
            "variables": cols[h],
            "fichiers": fichiers,
            "calibration": {"methode": "cqr_abs", "niveau": 0.8, "decalage": 100.0},
            "periode_cibles_entrainement": ["2026-01-01", "2026-03-01"],
            "date_entrainement_utc": "2026-03-02T00:00:00+00:00",
        }
    (dossier / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return charger_modeles(dossier), construire_references(jeux, cols)


def service(modeles_et_references, retard_h: float = 0.5, maintenant_decalage: float = 0.5):
    modeles, refs = modeles_et_references
    origine = DEBUT + timedelta(hours=N - 30)
    maintenant = origine + timedelta(hours=1 + maintenant_decalage)
    return ServicePrevision(
        modeles,
        refs,
        SourcesFictives(origine),
        retard_max_heures=retard_h + 2,
        maintenant=lambda: maintenant,
    )


def test_contrat_forecast_et_health(modeles_et_references):
    app = creer_app(service(modeles_et_references))
    with TestClient(app) as client:
        sante = client.get("/health").json()
        assert sante["statut"] == "ok" and sante["horizons_disponibles"] == [1, 24]
        for horizon in (1, 24):
            r = client.get("/forecast", params={"horizon": horizon})
            assert r.status_code == 200, r.text
            corps = r.json()
            assert corps["horizon_heures"] == horizon
            assert corps["p10_mw"] <= corps["p50_mw"] <= corps["p90_mw"]
            assert corps["retard_donnees_minutes"] == pytest.approx(30.0)
            assert isinstance(corps["alertes"], list)
            attendu = datetime.fromisoformat(corps["origine_utc"]) + timedelta(hours=horizon)
            assert datetime.fromisoformat(corps["cible_utc"]) == attendu


@pytest.mark.parametrize("valeur", ["2", "0", "abc", ""])
def test_horizon_invalide_rejete(modeles_et_references, valeur):
    with TestClient(creer_app(service(modeles_et_references))) as client:
        assert client.get("/forecast", params={"horizon": valeur}).status_code == 422
        assert client.get("/forecast").status_code == 422


def test_donnees_obsoletes_donnent_503(modeles_et_references):
    modeles, refs = modeles_et_references
    origine = DEBUT + timedelta(hours=N - 30)
    obsolete = ServicePrevision(
        modeles,
        refs,
        SourcesFictives(origine),
        retard_max_heures=3.0,
        maintenant=lambda: origine + timedelta(hours=10),
    )
    with pytest.raises(DonneesObsoletes):
        obsolete.prevoir(1)
    with TestClient(creer_app(obsolete)) as client:
        r = client.get("/forecast", params={"horizon": 1})
        assert r.status_code == 503 and "obsolètes" in r.json()["detail"]


def test_journalisation_sans_doublon(modeles_et_references, tmp_path):
    from src.monitoring import Journal, lire_journal

    modeles, refs = modeles_et_references
    origine = DEBUT + timedelta(hours=N - 30)
    journal = Journal(tmp_path / "previsions.jsonl")
    svc = ServicePrevision(
        modeles,
        refs,
        SourcesFictives(origine),
        retard_max_heures=3.0,
        maintenant=lambda: origine + timedelta(hours=1.5),
        journal=journal,
    )
    for _ in range(3):
        svc.prevoir(1)
    svc.prevoir(24)
    df = lire_journal(tmp_path / "previsions.jsonl")
    assert df.height == 2 and sorted(df["horizon_heures"].to_list()) == [1, 24]
