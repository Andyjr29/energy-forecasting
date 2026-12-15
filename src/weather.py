# Client Open-Meteo : archive historique et prévisions horaires.
from __future__ import annotations

import time
from datetime import date

import httpx
import polars as pl

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
VARIABLES_PAR_DEFAUT = ["temperature_2m"]

# Points d'échantillonnage (coordonnées approximatives des centres-villes), pondérations égales
VILLES = {
    "paris": (48.8566, 2.3522),
    "lyon": (45.7640, 4.8357),
    "marseille": (43.2965, 5.3698),
    "toulouse": (43.6047, 1.4442),
    "lille": (50.6292, 3.0573),
    "bordeaux": (44.8378, -0.5792),
    "nantes": (47.2184, -1.5536),
    "strasbourg": (48.5734, 7.7521),
}


def poids_egaux(villes: list[str] | None = None) -> dict[str, float]:
    "Pondérations égales sur les villes données (toutes les villes par défaut)."
    noms = villes or list(VILLES)
    return {v: 1 / len(noms) for v in noms}


def parse_hourly(payload: dict, variables: list[str]) -> pl.DataFrame:
    "Convertit la réponse JSON d'Open-Meteo en DataFrame Polars (horodatage UTC)."
    if "hourly" not in payload:
        raise ValueError(f"Réponse inattendue d'Open-Meteo : {list(payload)}")
    hourly = payload["hourly"]
    donnees = {"time": hourly["time"]}
    for variable in variables:
        donnees[variable] = hourly[variable]
    df = pl.DataFrame(donnees)
    return df.select(
        pl.col("time")
        .str.to_datetime("%Y-%m-%dT%H:%M")
        .dt.replace_time_zone("UTC")
        .alias("ts_utc"),
        *[pl.col(v).cast(pl.Float64) for v in variables],
    )


def _requete_json(
    url: str, params: dict, client: httpx.Client | None = None, tentatives: int = 4
) -> dict:
    "Requête GET avec nouvelles tentatives sur les erreurs temporaires (429 et 5xx)."
    propre = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0))
    try:
        for essai in range(tentatives):
            reponse = client.get(url, params=params)
            if reponse.status_code == 429 or reponse.status_code >= 500:
                time.sleep(2**essai * 5)
                continue
            reponse.raise_for_status()
            return reponse.json()
        raise RuntimeError(
            f"Open-Meteo : échec après {tentatives} tentatives ({reponse.status_code})"
        )
    finally:
        if propre:
            client.close()


def fetch_archive(
    latitude: float,
    longitude: float,
    debut: date,
    fin: date,
    variables: list[str] | None = None,
    client: httpx.Client | None = None,
    tentatives: int = 4,
) -> pl.DataFrame:
    "Télécharge l'archive horaire (UTC) pour un point et une période."
    variables = variables or VARIABLES_PAR_DEFAUT
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": debut.isoformat(),
        "end_date": fin.isoformat(),
        "hourly": ",".join(variables),
        "timezone": "GMT",
    }
    return parse_hourly(_requete_json(ARCHIVE_URL, params, client, tentatives), variables)


def fetch_archive_par_annee(
    latitude: float,
    longitude: float,
    debut: date,
    fin: date,
    variables: list[str] | None = None,
    pause: float = 1.0,
) -> pl.DataFrame:
    "Télécharge l'archive par blocs annuels afin de limiter la taille de chaque requête."
    morceaux = []
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
        for annee in range(debut.year, fin.year + 1):
            d = max(debut, date(annee, 1, 1))
            f = min(fin, date(annee, 12, 31))
            morceaux.append(fetch_archive(latitude, longitude, d, f, variables, client=client))
            time.sleep(pause)
    return (
        pl.concat(morceaux)
        .unique(subset="ts_utc", keep="first", maintain_order=True)
        .sort("ts_utc")
    )


def fetch_forecast(
    latitude: float,
    longitude: float,
    past_days: int = 3,
    forecast_days: int = 3,
    variables: list[str] | None = None,
    client: httpx.Client | None = None,
    tentatives: int = 4,
) -> pl.DataFrame:
    "Prévisions horaires (UTC) précédées de quelques jours récents, pour un point."
    variables = variables or VARIABLES_PAR_DEFAUT
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(variables),
        "timezone": "GMT",
        "past_days": past_days,
        "forecast_days": forecast_days,
    }
    return parse_hourly(_requete_json(FORECAST_URL, params, client, tentatives), variables)


def temperature_moyenne(
    meteos: dict[str, pl.DataFrame], poids: dict[str, float], colonne: str = "temperature_2m"
) -> pl.DataFrame:
    "Température moyenne pondérée ; seules les heures disponibles pour toutes les villes sont conservées."
    morceaux = [
        m.select("ts_utc", (pl.col(colonne) * poids[ville]).alias("t"))
        for ville, m in meteos.items()
    ]
    return (
        pl.concat(morceaux)
        .group_by("ts_utc")
        .agg(
            pl.col("t").sum().alias("temp_moyenne"),
            pl.col("t").null_count().alias("_nulls"),
            pl.len().alias("_n"),
        )
        .filter((pl.col("_nulls") == 0) & (pl.col("_n") == len(meteos)))
        .select("ts_utc", "temp_moyenne")
        .sort("ts_utc")
    )
