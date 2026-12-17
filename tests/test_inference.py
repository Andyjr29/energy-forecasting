# Tests du moteur d'inférence : rechargement des modèles, calibration, ordre des quantiles.
import json
from datetime import datetime

import polars as pl
import pytest

pytest.importorskip("lightgbm")

from src.features import construire_features  # noqa: E402
from src.forecasting import colonnes_features, entrainer_lightgbm_quantiles  # noqa: E402
from src.inference import charger_modeles, predire, predire_lot  # noqa: E402


def jeu(horizon: int) -> pl.DataFrame:
    n = 200 * 24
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
        )
        .drop("i")
    )
    return construire_features(df, horizon)


@pytest.mark.parametrize("methode", ["cqr_abs", "cqr_rel"])
def test_chargement_prediction_et_calibration(tmp_path, methode):
    horizon = 24
    donnees = jeu(horizon)
    colonnes = colonnes_features(donnees)
    modeles = entrainer_lightgbm_quantiles(
        donnees, colonnes, params={"n_estimators": 20, "num_leaves": 15, "min_child_samples": 20}
    )
    fichiers = {}
    for q, m in modeles.items():
        nom = f"m_q{round(q * 100)}.txt"
        m.booster_.save_model(str(tmp_path / nom))
        fichiers[str(q)] = nom
    decalage = 0.01 if methode == "cqr_rel" else 150.0
    meta = {
        "H+24": {
            "horizon_heures": horizon,
            "variables": colonnes,
            "fichiers": fichiers,
            "calibration": {"methode": methode, "decalage": decalage},
        }
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    charges = charger_modeles(tmp_path)
    assert set(charges) == {24}
    res = predire(charges[24], donnees.tail(1))
    assert res["p10"] <= res["p50"] <= res["p90"]
    attendu = decalage * (res["p50"] if methode == "cqr_rel" else 1.0)
    assert res["p90"] - res["p90_brut"] == pytest.approx(attendu) or res["p90"] == res["p50"]
    assert res["p10_brut"] - res["p10"] == pytest.approx(attendu) or res["p10"] == res["p50"]


def test_predire_lot_identique_a_predire(tmp_path):
    donnees = jeu(24)
    colonnes = colonnes_features(donnees)
    modeles = entrainer_lightgbm_quantiles(
        donnees, colonnes, params={"n_estimators": 20, "num_leaves": 15, "min_child_samples": 20}
    )
    fichiers = {}
    for q, m in modeles.items():
        nom = f"m_q{round(q * 100)}.txt"
        m.booster_.save_model(str(tmp_path / nom))
        fichiers[str(q)] = nom
    meta = {
        "H+24": {
            "horizon_heures": 24,
            "variables": colonnes,
            "fichiers": fichiers,
            "calibration": {"methode": "cqr_abs", "decalage": 120.0},
        }
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    charges = charger_modeles(tmp_path)[24]

    lot = predire_lot(charges, donnees.tail(6))
    for i in range(6):
        unitaire = predire(charges, donnees.tail(6).slice(i, 1))
        for cle in ("p10", "p50", "p90", "p10_brut", "p90_brut"):
            assert lot[cle][i] == pytest.approx(unitaire[cle])
        assert lot["croisement"][i] == unitaire["croisement_quantiles"]
