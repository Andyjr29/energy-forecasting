# Prévisions de référence (baselines) du projet.
# Les modèles StatsForecast et LightGBM seront ajoutés aux étapes suivantes.
import polars as pl

# Nom de la baseline -> colonne du jeu de features contenant la prévision naïve
BASELINES = {
    "persistance": "conso_lag_1h",  # dernière valeur observée (H+1 uniquement)
    "naive_j1": "conso_lag_24h",  # même heure la veille
    "naive_j7": "conso_lag_168h",  # même heure la semaine précédente
}


def baselines_disponibles(jeu: pl.DataFrame) -> dict[str, str]:
    "Baselines utilisables pour un jeu donné (la persistance n'existe qu'à H+1)."
    return {nom: col for nom, col in BASELINES.items() if col in jeu.columns}
