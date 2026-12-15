# Validation à origine glissante (rolling origin) et métriques d'erreur.
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import polars as pl


@dataclass(frozen=True)
class Pli:
    nom: str
    debut_test: datetime  # inclus (UTC)
    fin_test: datetime  # exclue (UTC)


def generer_plis(annee_debut: int, annee_fin: int, fin_donnees: datetime) -> list[Pli]:
    "Plis annuels (année civile UTC) ; le dernier est tronqué à la fin des données."
    plis = []
    for annee in range(annee_debut, annee_fin + 1):
        debut = datetime(annee, 1, 1, tzinfo=UTC)
        fin = min(datetime(annee + 1, 1, 1, tzinfo=UTC), fin_donnees + timedelta(hours=1))
        if debut < fin:
            plis.append(Pli(nom=str(annee), debut_test=debut, fin_test=fin))
    return plis


def decouper(jeu: pl.DataFrame, pli: Pli, horizon: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Sépare entraînement et test pour un pli (fenêtre d'entraînement extensible).

    L'entraînement ne contient que des cibles observées au plus tard à la première origine
    de prévision du test (début du test moins l'horizon) : aucun recouvrement temporel.
    """
    limite_train = pli.debut_test - timedelta(hours=horizon)
    train = jeu.filter(pl.col("ts_utc") <= limite_train)
    test = jeu.filter((pl.col("ts_utc") >= pli.debut_test) & (pl.col("ts_utc") < pli.fin_test))
    return train, test


def metriques(jeu: pl.DataFrame, colonne_pred: str, colonne_cible: str = "y") -> dict:
    "MAPE (%), MAE et RMSE (MW) d'une prévision."
    erreur = pl.col(colonne_cible) - pl.col(colonne_pred)
    res = jeu.select(
        (erreur.abs() / pl.col(colonne_cible).abs()).mean().mul(100).alias("mape_pct"),
        erreur.abs().mean().alias("mae_mw"),
        erreur.pow(2).mean().sqrt().alias("rmse_mw"),
        pl.len().alias("n"),
    )
    return res.row(0, named=True)


def evaluer_par_pli(
    jeu: pl.DataFrame, plis: list[Pli], horizon: int, colonne_pred: str
) -> pl.DataFrame:
    "Métriques de la prévision `colonne_pred` sur le test de chaque pli."
    lignes = []
    for pli in plis:
        _, test = decouper(jeu, pli, horizon)
        if "conso_interpolee" in test.columns:
            test = test.filter(~pl.col("conso_interpolee"))  # pas d'évaluation sur valeurs comblées
        lignes.append({"pli": pli.nom, **metriques(test, colonne_pred)})
    return pl.DataFrame(lignes)


def perte_pinball(
    jeu: pl.DataFrame, colonne_pred: str, tau: float, colonne_cible: str = "y"
) -> float:
    "Perte pinball moyenne (MW) du quantile de niveau tau."
    e = pl.col(colonne_cible) - pl.col(colonne_pred)
    return jeu.select(pl.when(e >= 0).then(tau * e).otherwise((tau - 1) * e).mean()).item()


def qualite_intervalle(
    jeu: pl.DataFrame, col_basse: str, col_haute: str, colonne_cible: str = "y"
) -> dict:
    "Couverture empirique (part des cibles dans l'intervalle) et largeur relative moyenne (%)."
    y = pl.col(colonne_cible)
    res = jeu.select(
        ((y >= pl.col(col_basse)) & (y <= pl.col(col_haute))).mean().alias("couverture"),
        ((pl.col(col_haute) - pl.col(col_basse)) / y).mean().mul(100).alias("largeur_rel_pct"),
    )
    return res.row(0, named=True)
