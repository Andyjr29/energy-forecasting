# Données temps réel : consommation récente (ODRÉ éCO2mix) et variables d'une prévision courante.
from __future__ import annotations

import io
from datetime import datetime, timedelta

import httpx
import polars as pl

from src.features import construire_features

ODRE_BASE = "https://odre.opendatasoft.com/api/explore/v2.1"
DATASET_TR = "eco2mix-national-tr"
HISTORIQUE_HEURES = 200  # historique minimal requis (fenêtre de 168 h et marge)


def telecharger_conso_recente(
    limite: int = 1500, dataset: str = DATASET_TR, client: httpx.Client | None = None
) -> pl.DataFrame:
    "Télécharge les `limite` lignes les plus récentes du jeu temps réel (export Parquet, UTC)."
    url = f"{ODRE_BASE}/catalog/datasets/{dataset}/exports/parquet"
    params = {
        "select": "date_heure,consommation",
        "order_by": "date_heure desc",
        "limit": limite,
        "timezone": "UTC",
    }
    propre = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True)
    try:
        reponse = client.get(url, params=params)
        reponse.raise_for_status()
        return pl.read_parquet(io.BytesIO(reponse.content))
    finally:
        if propre:
            client.close()


def parser_conso(df: pl.DataFrame) -> pl.DataFrame:
    "Horodatage UTC explicite, lignes mesurées uniquement, sans doublon, triées."
    manquantes = {"date_heure", "consommation"} - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes : {manquantes} (disponibles : {df.columns})")
    type_date = df.schema["date_heure"]
    if not isinstance(type_date, pl.Datetime):
        raise TypeError(f"Type inattendu pour date_heure : {type_date}")
    if type_date.time_zone is None:
        ts = pl.col("date_heure").dt.replace_time_zone("UTC")
    else:
        ts = pl.col("date_heure").dt.convert_time_zone("UTC")
    ts = ts.dt.cast_time_unit("us")  # unité homogène (l'API peut renvoyer des millisecondes)
    return (
        df.select(ts.alias("ts_utc"), pl.col("consommation").cast(pl.Float64))
        .filter(pl.col("consommation").is_not_null())
        .unique(subset="ts_utc", keep="first")
        .sort("ts_utc")
    )


def pas_modal(df: pl.DataFrame) -> timedelta:
    "Pas de temps le plus fréquent entre observations consécutives."
    repartition = df.select(pl.col("ts_utc").diff().drop_nulls().alias("pas")).group_by("pas").len()
    return repartition.sort("len", descending=True)["pas"][0]


def agreger_horaire(conso: pl.DataFrame) -> pl.DataFrame:
    "Moyenne horaire (MW) et nombre d'observations, comme à l'entraînement (heure étiquetée à son début)."
    return (
        conso.sort("ts_utc")
        .group_by_dynamic("ts_utc", every="1h")
        .agg(pl.col("consommation").mean().alias("conso_mw"), pl.len().alias("n_obs"))
    )


def heures_completes(brut: pl.DataFrame) -> pl.DataFrame:
    "Heures entièrement observées (ts_utc, conso_mw) à partir d'un export brut du jeu temps réel."
    conso = parser_conso(brut)
    n_attendu = int(timedelta(hours=1) / pas_modal(conso))
    return agreger_horaire(conso).filter(pl.col("n_obs") == n_attendu).select("ts_utc", "conso_mw")


def derniere_origine_complete(horaire: pl.DataFrame, n_attendu: int) -> datetime:
    "Dernière heure entièrement observée (toutes les observations attendues présentes)."
    completes = horaire.filter(pl.col("n_obs") == n_attendu)
    if completes.is_empty():
        raise ValueError("Aucune heure complète dans les données récentes")
    return completes["ts_utc"].max()


def construire_features_live(
    conso_horaire: pl.DataFrame,
    meteo: pl.DataFrame,
    origine: datetime,
    horizon: int,
) -> pl.DataFrame:
    """Variables de l'heure cible `origine + horizon`, avec les seules observations jusqu'à l'origine.

    `conso_horaire` : ts_utc, conso_mw (heures complètes). `meteo` : ts_utc, temp_moyenne,
    couvrant l'historique, l'origine et l'heure cible (observations et prévisions).
    La construction réutilise exactement `construire_features` de l'entraînement.
    """
    cible = origine + timedelta(hours=horizon)
    debut = origine - timedelta(hours=HISTORIQUE_HEURES)
    grille = pl.DataFrame(
        {"ts_utc": pl.datetime_range(debut, cible, interval="1h", time_zone="UTC", eager=True)}
    )
    observe = conso_horaire.filter(
        (pl.col("ts_utc") >= debut) & (pl.col("ts_utc") <= origine)
    ).select("ts_utc", "conso_mw")
    df = grille.join(observe, on="ts_utc", how="left").join(
        meteo.select("ts_utc", "temp_moyenne"), on="ts_utc", how="left"
    )

    historique = df.filter(pl.col("ts_utc") <= origine)
    if historique["conso_mw"].null_count() > 0:
        raise ValueError(
            f"Historique de consommation incomplet : {historique['conso_mw'].null_count()} heure(s) manquante(s)"
        )
    # La météo n'est requise que sur les 48 heures précédant la cible (fenêtres de 24 h et écart à la veille)
    recente = df.filter(pl.col("ts_utc") >= cible - timedelta(hours=48))
    if recente["temp_moyenne"].null_count() > 0:
        raise ValueError(
            f"Météo incomplète : {recente['temp_moyenne'].null_count()} heure(s) manquante(s)"
        )

    ligne = construire_features(df, horizon).filter(pl.col("ts_utc") == cible)
    if ligne.height != 1:
        raise ValueError("Impossible de construire les variables de l'heure cible")
    return ligne
