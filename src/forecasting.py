# Prévisions de référence (baselines) du projet.
# Les modèles StatsForecast et LightGBM seront ajoutés aux étapes suivantes.
from datetime import datetime, timedelta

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


def modeles_statistiques(season_length: int = 24) -> list:
    "Modèles StatsForecast évalués : AutoETS saisonnier et MSTL (saisonnalités 24 h et 168 h)."
    from statsforecast.models import MSTL, AutoETS

    return [
        AutoETS(season_length=season_length, alias="autoets"),
        MSTL(
            season_length=[season_length, 7 * season_length],
            trend_forecaster=AutoETS(model="ZZN"),
            alias="mstl",
        ),
    ]


def previsions_statsforecast(
    serie: pl.DataFrame,
    modeles: list,
    debut_test: datetime,
    fin_test: datetime,
    input_size: int | None = None,
    h: int = 24,
    pas: int = 25,
    niveau: int = 80,
) -> pl.DataFrame:
    """Prévisions StatsForecast sur un pli, à origines espacées de `pas` heures.

    Un pas de 25 h fait tourner l'heure d'origine d'un jour à l'autre. Les modèles sont ajustés
    une seule fois (refit=False) sur les données précédant la première origine, puis mis à jour
    à chaque origine avec les seules observations disponibles à cette date.
    Retourne les horizons 1 et h : colonnes modele, cutoff, pas_horizon, ts_utc (cible), y, p10, p50, p90
    (les quantiles 10 % et 90 % sont les bornes de l'intervalle central de niveau 80 %).
    """
    from statsforecast import StatsForecast

    fin_serie = fin_test - timedelta(hours=1)
    df = (
        serie.filter(pl.col("ts_utc") <= fin_serie)
        .select(
            pl.lit("fr").alias("unique_id"),
            pl.col("ts_utc").dt.replace_time_zone(None).alias("ds"),
            pl.col("conso_mw").alias("y"),
        )
        .to_pandas()
    )
    dernier_cutoff = fin_serie - timedelta(hours=h)
    premier_cutoff_min = debut_test - timedelta(hours=1)
    n_windows = int((dernier_cutoff - premier_cutoff_min) / timedelta(hours=pas)) + 1

    sf = StatsForecast(models=modeles, freq="h", n_jobs=1)
    cv = sf.cross_validation(
        df=df,
        h=h,
        step_size=pas,
        n_windows=n_windows,
        refit=False,
        level=[niveau],
        input_size=input_size,
    )
    cv = pl.from_pandas(cv).with_columns(
        pl.col("ds").dt.replace_time_zone("UTC").alias("ts_utc"),
        pl.col("cutoff").dt.replace_time_zone("UTC"),
        (pl.col("ds") - pl.col("cutoff")).dt.total_hours().alias("pas_horizon"),
    )
    cv = cv.filter(pl.col("pas_horizon").is_in([1, h]))
    morceaux = []
    for modele in modeles:
        nom = modele.alias
        morceaux.append(
            cv.select(
                pl.lit(nom).alias("modele"),
                "cutoff",
                "pas_horizon",
                "ts_utc",
                "y",
                pl.col(f"{nom}-lo-{niveau}").alias("p10"),
                pl.col(nom).alias("p50"),
                pl.col(f"{nom}-hi-{niveau}").alias("p90"),
            )
        )
    return pl.concat(morceaux)


# --- LightGBM : régression par quantiles -----------------------------------------------------

QUANTILES = (0.1, 0.5, 0.9)
COLONNES_EXCLUES = {"ts_utc", "origine_utc", "y", "conso_interpolee"}
# Valeurs initiales usuelles, sans optimisation des hyperparamètres
PARAMS_LGBM = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}


def colonnes_features(jeu: pl.DataFrame, sans_temperature: bool = False) -> list[str]:
    "Colonnes explicatives d'un jeu de features (cible, dates et indicateurs exclus)."
    colonnes = [c for c in jeu.columns if c not in COLONNES_EXCLUES]
    if sans_temperature:
        colonnes = [c for c in colonnes if not c.startswith("temp_")]
    return colonnes


def _matrice(jeu: pl.DataFrame, colonnes: list[str]):
    return jeu.select([pl.col(c).cast(pl.Float64) for c in colonnes]).to_pandas()


def entrainer_lightgbm_quantiles(
    train: pl.DataFrame,
    colonnes: list[str],
    quantiles: tuple[float, ...] = QUANTILES,
    params: dict | None = None,
) -> dict:
    "Entraîne un modèle LightGBM par quantile (objectif quantile)."
    from lightgbm import LGBMRegressor

    params = {**PARAMS_LGBM, **(params or {})}
    x = _matrice(train, colonnes)
    return {
        q: LGBMRegressor(objective="quantile", alpha=q, **params).fit(x, train["y"].to_numpy())
        for q in quantiles
    }


def predire_quantiles(modeles: dict, test: pl.DataFrame, colonnes: list[str]) -> pl.DataFrame:
    """Prévisions par quantile, colonnes p10, p50, p90 (selon les quantiles entraînés).

    Avec trois quantiles, une colonne `croisement` signale les lignes où les quantiles bruts
    n'étaient pas ordonnés ; les valeurs retournées sont alors triées (p10 <= p50 <= p90).
    """
    import numpy as np

    quantiles = sorted(modeles)
    x = _matrice(test, colonnes)
    brut = np.column_stack([modeles[q].predict(x) for q in quantiles])
    sortie = test.select("ts_utc", "y")
    if len(quantiles) == 3:
        croisement = (brut[:, 0] > brut[:, 1]) | (brut[:, 1] > brut[:, 2])
        brut = np.sort(brut, axis=1)
        sortie = sortie.with_columns(pl.Series("croisement", croisement))
    noms = [f"p{round(q * 100)}" for q in quantiles]
    return sortie.with_columns([pl.Series(nom, brut[:, i]) for i, nom in enumerate(noms)])
