# Moteur d'inférence : chargement des modèles finaux, calibration et prévision d'un horizon.
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


def charger_modeles(dossier: Path) -> dict[int, dict]:
    "Charge les boosters LightGBM et leurs métadonnées, indexés par horizon (heures)."
    import lightgbm as lgb

    dossier = Path(dossier)
    meta = json.loads((dossier / "metadata.json").read_text(encoding="utf-8"))
    modeles = {}
    for m in meta.values():
        boosters = {
            float(q): lgb.Booster(model_file=str(dossier / f)) for q, f in m["fichiers"].items()
        }
        modeles[m["horizon_heures"]] = {
            "boosters": boosters,
            "variables": m["variables"],
            "calibration": m["calibration"],
            "meta": m,
        }
    return modeles


def predire(modele_h: dict, ligne: pl.DataFrame) -> dict:
    "Prévision P10 / P50 / P90 (MW) pour une ligne de variables, avec calibration conforme."
    x = ligne.select([pl.col(c).cast(pl.Float64) for c in modele_h["variables"]]).to_pandas()
    quantiles = sorted(modele_h["boosters"])
    brut = [float(modele_h["boosters"][q].predict(x)[0]) for q in quantiles]
    croisement = any(a > b for a, b in zip(brut, brut[1:], strict=False))
    p10, p50, p90 = sorted(brut)

    cal = modele_h["calibration"]
    decalage = cal["decalage"] * (p50 if cal["methode"] == "cqr_rel" else 1.0)
    return {
        "ts_cible": ligne["ts_utc"][0],
        "p10": min(p10 - decalage, p50),
        "p50": p50,
        "p90": max(p90 + decalage, p50),
        "p10_brut": p10,
        "p90_brut": p90,
        "croisement_quantiles": croisement,
        "methode_calibration": cal["methode"],
    }


def predire_lot(modele_h: dict, jeu: pl.DataFrame) -> pl.DataFrame:
    """Prévisions P10 / P50 / P90 (brutes et calibrées) pour toutes les lignes d'un jeu de variables.

    Même logique que `predire` : quantiles triés, croisements signalés, décalage de calibration
    de `metadata.json` appliqué aux bornes (elles restent de part et d'autre de p50).
    """
    x = jeu.select([pl.col(c).cast(pl.Float64) for c in modele_h["variables"]]).to_pandas()
    quantiles = sorted(modele_h["boosters"])
    brut = np.column_stack([modele_h["boosters"][q].predict(x) for q in quantiles])
    croisement = (brut[:, 0] > brut[:, 1]) | (brut[:, 1] > brut[:, 2])
    brut = np.sort(brut, axis=1)

    cal = modele_h["calibration"]
    decalage = (
        cal["decalage"] * pl.col("p50") if cal["methode"] == "cqr_rel" else pl.lit(cal["decalage"])
    )
    return (
        jeu.select("ts_utc")
        .with_columns(
            pl.Series("p10_brut", brut[:, 0]),
            pl.Series("p50", brut[:, 1]),
            pl.Series("p90_brut", brut[:, 2]),
            pl.Series("croisement", croisement),
        )
        .with_columns(
            pl.min_horizontal(pl.col("p10_brut") - decalage, pl.col("p50")).alias("p10"),
            pl.max_horizontal(pl.col("p90_brut") + decalage, pl.col("p50")).alias("p90"),
        )
    )
