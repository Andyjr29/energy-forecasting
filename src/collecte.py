# Archive de la consommation horaire temps réel : le jeu ODRÉ ne conserve qu'une fenêtre récente.
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import polars as pl


def mettre_a_jour_stock(chemin, horaire_complet: pl.DataFrame) -> dict:
    """Ajoute au stock Parquet les heures complètes qui n'y figurent pas encore.

    Les valeurs déjà stockées ne sont jamais modifiées (elles sont provisoires, comme la source).
    Retourne un résumé : heures ajoutées, taille du stock, période et nombre d'heures manquantes.
    """
    chemin = Path(chemin)
    nouveau = horaire_complet.select(pl.col("ts_utc").dt.cast_time_unit("us"), "conso_mw").unique(
        "ts_utc"
    )
    if chemin.exists():
        existant = pl.read_parquet(chemin)
        a_ajouter = nouveau.join(existant.select("ts_utc"), on="ts_utc", how="anti")
        stock = pl.concat([existant, a_ajouter]).sort("ts_utc")
    else:
        a_ajouter = nouveau
        stock = nouveau.sort("ts_utc")
    chemin.parent.mkdir(parents=True, exist_ok=True)
    stock.write_parquet(chemin)

    premiere, derniere = stock["ts_utc"].min(), stock["ts_utc"].max()
    attendues = int((derniere - premiere) / timedelta(hours=1)) + 1
    return {
        "ajoutees": a_ajouter.height,
        "total": stock.height,
        "premiere": premiere,
        "derniere": derniere,
        "heures_manquantes": attendues - stock.height,
    }
