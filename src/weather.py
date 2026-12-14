# Client Open-Meteo : archive historique horaire.

from __future__ import annotations

import time
from datetime import date

import httpx
import polars as pl

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES_PAR_DEFAUT = ["temperature_2m"]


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
    propre = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0))
    try:
        for essai in range(tentatives):
            reponse = client.get(ARCHIVE_URL, params=params)
            if reponse.status_code == 429 or reponse.status_code >= 500:
                time.sleep(2**essai * 5)
                continue
            reponse.raise_for_status()
            return parse_hourly(reponse.json(), variables)
        raise RuntimeError(
            f"Open-Meteo : échec après {tentatives} tentatives ({reponse.status_code})"
        )
    finally:
        if propre:
            client.close()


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
