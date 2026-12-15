# Calibration conforme des intervalles de prévision (CQR) par décalage des bornes.
from __future__ import annotations

import math

import numpy as np
import polars as pl


def scores_cqr(jeu: pl.DataFrame, relatif: bool = False) -> np.ndarray:
    """Scores de non-conformité d'un intervalle [p10, p90] : dépassement de la cible hors des bornes.

    Un score négatif signifie que la cible est à l'intérieur de l'intervalle. En mode relatif,
    les scores sont divisés par la prévision centrale p50.
    """
    y = jeu["y"].to_numpy()
    score = np.maximum(jeu["p10"].to_numpy() - y, y - jeu["p90"].to_numpy())
    if relatif:
        score = score / jeu["p50"].to_numpy()
    return score


def decalage_conforme(scores: np.ndarray, niveau: float = 0.8) -> float:
    "Quantile conforme (avec correction d'échantillon fini) des scores de calibration."
    n = len(scores)
    if n == 0:
        raise ValueError("Aucun score de calibration")
    rang = min(math.ceil((n + 1) * niveau), n)
    return float(np.sort(scores)[rang - 1])


def appliquer_decalage(jeu: pl.DataFrame, decalage: float, relatif: bool = False) -> pl.DataFrame:
    "Élargit (ou resserre) l'intervalle ; les bornes restent de part et d'autre de p50."
    d = decalage * pl.col("p50") if relatif else pl.lit(decalage)
    return jeu.with_columns(
        pl.min_horizontal(pl.col("p10") - d, pl.col("p50")).alias("p10_cal"),
        pl.max_horizontal(pl.col("p90") + d, pl.col("p50")).alias("p90_cal"),
    )
