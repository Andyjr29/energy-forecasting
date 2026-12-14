# Feature engineering temporel (Polars) pour la prévision de la demande électrique.
from __future__ import annotations

import math
from datetime import date

import holidays
import polars as pl

HORIZONS = (1, 24)
LAGS_CIBLE = (1, 24, 168)  # décalages exprimés par rapport à l'heure cible
FENETRES = (
    24,
    168,
)  # fenêtres glissantes (heures) se terminant à l'origine de prévision


def jours_feries_france(annee_debut: int, annee_fin: int) -> list[date]:
    "Jours fériés nationaux français (sans spécificités locales) sur la période."
    calendrier = holidays.country_holidays("FR", years=range(annee_debut, annee_fin + 1))
    return sorted(calendrier.keys())


def _verifier_grille_horaire(df: pl.DataFrame) -> None:
    pas = df.select(pl.col("ts_utc").diff().drop_nulls().unique()).to_series().to_list()
    if len(pas) != 1 or pas[0].total_seconds() != 3600:
        raise ValueError(
            f"La série doit être sur une grille horaire continue (pas observés : {pas})"
        )


def construire_features(
    df: pl.DataFrame,
    horizon: int,
    colonne_conso: str = "conso_mw",
    colonne_temp: str = "temp_moyenne",
) -> pl.DataFrame:
    """Construit le jeu de données d'un horizon de prévision.

    Chaque ligne correspond à une heure cible t. L'origine de prévision est T = t - horizon :
    seules les consommations observées jusqu'à T sont utilisées (aucune fuite temporelle).
    Les températures à l'heure t sont supposées connues (prévision météo) à l'origine.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"Horizon non prévu : {horizon} (valeurs admises : {HORIZONS})")
    df = df.sort("ts_utc")
    _verifier_grille_horaire(df)

    conso = pl.col(colonne_conso)
    temp = pl.col(colonne_temp)
    exprs = [
        pl.col("ts_utc").dt.offset_by(f"-{horizon}h").alias("origine_utc"),
        conso.alias("y"),
    ]

    # Décalages par rapport à l'heure cible, retenus s'ils sont disponibles à l'origine (k >= horizon)
    for k in LAGS_CIBLE:
        if k >= horizon:
            exprs.append(conso.shift(k).alias(f"conso_lag_{k}h"))

    # Fenêtres glissantes se terminant à l'origine T (série décalée de l'horizon)
    passe = conso.shift(horizon)
    for w in FENETRES:
        exprs.append(passe.rolling_mean(w).alias(f"conso_moy_{w}h"))
    exprs.append(passe.rolling_std(24).alias("conso_std_24h"))

    # Température à l'heure cible (prévision à l'origine) et dérivées
    exprs += [
        temp.alias("temp_cible"),
        temp.rolling_mean(24).alias("temp_moy_24h"),
        (temp - temp.shift(24)).alias("temp_delta_24h"),
    ]
    base = df.select("ts_utc", *exprs, *[c for c in ("conso_interpolee",) if c in df.columns])

    # Calendrier en heure de Paris
    feries = jours_feries_france(df["ts_utc"].dt.year().min() - 1, df["ts_utc"].dt.year().max() + 1)
    base = base.with_columns(pl.col("ts_utc").dt.convert_time_zone("Europe/Paris").alias("_paris"))
    base = base.with_columns(
        pl.col("_paris").dt.hour().alias("heure"),
        pl.col("_paris").dt.weekday().alias("jour_semaine"),
        pl.col("_paris").dt.month().alias("mois"),
        pl.col("_paris").dt.ordinal_day().alias("jour_annee"),
        pl.col("_paris").dt.date().alias("_jour"),
    ).with_columns(
        (pl.col("jour_semaine") >= 6).alias("week_end"),
        pl.col("_jour").is_in(feries).alias("ferie"),
        pl.col("_jour").dt.offset_by("1d").is_in(feries).alias("veille_ferie"),
        pl.col("_jour").dt.offset_by("-1d").is_in(feries).alias("lendemain_ferie"),
        (2 * math.pi * pl.col("heure") / 24).sin().alias("heure_sin"),
        (2 * math.pi * pl.col("heure") / 24).cos().alias("heure_cos"),
        (2 * math.pi * pl.col("jour_semaine") / 7).sin().alias("jsem_sin"),
        (2 * math.pi * pl.col("jour_semaine") / 7).cos().alias("jsem_cos"),
        (2 * math.pi * pl.col("jour_annee") / 365.25).sin().alias("an_sin"),
        (2 * math.pi * pl.col("jour_annee") / 365.25).cos().alias("an_cos"),
    )
    base = base.drop("_paris", "_jour")

    # Les premières lignes, privées d'historique suffisant, sont supprimées
    cles = [
        c for c in base.columns if c.startswith(("conso_lag", "conso_moy", "conso_std", "temp_"))
    ]
    return base.drop_nulls(cles)
