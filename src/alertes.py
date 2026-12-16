# Alertes sur prévisions anormales : plages d'entraînement, quantiles, variation inhabituelle.
from __future__ import annotations

import polars as pl


def construire_references(jeux: dict[int, pl.DataFrame], colonnes_h: dict[int, list[str]]) -> dict:
    """Références calculées sur les données d'entraînement, par horizon (clé = horizon en heures).

    Plage de chaque variable, plage de la consommation, et distribution de la variation relative
    entre la consommation à l'origine et la cible (seuil p99 et maximum).
    """
    refs = {}
    for h, jeu in jeux.items():
        lag = "conso_lag_1h" if h == 1 else "conso_lag_24h"
        variation = (pl.col("y") - pl.col(lag)).abs() / pl.col(lag)
        refs[str(h)] = {
            "plages": {
                c: [float(jeu[c].cast(pl.Float64).min()), float(jeu[c].cast(pl.Float64).max())]
                for c in colonnes_h[h]
            },
            "y_plage": [float(jeu["y"].min()), float(jeu["y"].max())],
            "colonne_conso_origine": lag,
            "variation_relative_p99": float(jeu.select(variation.quantile(0.99)).item()),
            "variation_relative_max": float(jeu.select(variation.max()).item()),
        }
    return refs


def evaluer_alertes(ligne: pl.DataFrame, resultat: dict, refs_h: dict) -> list[str]:
    "Liste de codes d'alerte (vide si la prévision ne présente aucune anomalie détectée)."
    alertes = []
    for colonne, (mini, maxi) in refs_h["plages"].items():
        valeur = float(ligne[colonne].cast(pl.Float64)[0])
        if not mini <= valeur <= maxi:
            alertes.append(f"variable_hors_plage:{colonne}")
    if resultat["croisement_quantiles"]:
        alertes.append("croisement_quantiles")
    y_min, y_max = refs_h["y_plage"]
    if not y_min <= resultat["p50"] <= y_max:
        alertes.append("prevision_hors_plage_historique")
    conso_origine = float(ligne[refs_h["colonne_conso_origine"]][0])
    if abs(resultat["p50"] - conso_origine) / conso_origine > refs_h["variation_relative_p99"]:
        alertes.append("variation_inhabituelle")
    return alertes
