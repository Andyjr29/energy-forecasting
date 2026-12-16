# Service de prévision : sources de données avec cache, contrôle de fraîcheur, prévision et alertes.
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import polars as pl

from src import inference, live, weather
from src.alertes import evaluer_alertes
from src.monitoring import Journal


class DonneesObsoletes(Exception):
    "La dernière heure complète de consommation est trop ancienne."


class SourceIndisponible(Exception):
    "Une source de données externe n'a pas répondu correctement."


class SourcesReelles:
    "Consommation récente (ODRÉ) et prévisions de température (Open-Meteo), avec cache à durée de vie limitée."

    def __init__(self, ttl_conso_s: float = 300.0, ttl_meteo_s: float = 900.0):
        self.ttl_conso_s = ttl_conso_s
        self.ttl_meteo_s = ttl_meteo_s
        self._verrou = threading.Lock()
        self._cache: dict[str, tuple[float, object]] = {}

    def _obtenir(self, cle: str, ttl: float, fabrique: Callable[[], object]):
        with self._verrou:
            ancien = self._cache.get(cle)
            if ancien is not None and time.monotonic() - ancien[0] < ttl:
                return ancien[1]
            try:
                valeur = fabrique()
            except (httpx.HTTPError, OSError) as erreur:
                raise SourceIndisponible(f"{cle} : {type(erreur).__name__}") from erreur
            self._cache[cle] = (time.monotonic(), valeur)
            return valeur

    def conso_horaire(self) -> tuple[pl.DataFrame, datetime]:
        "Heures complètes de consommation (ts_utc, conso_mw) et dernière heure complète."

        def fabrique():
            conso = live.parser_conso(live.telecharger_conso_recente())
            n_attendu = int(timedelta(hours=1) / live.pas_modal(conso))
            horaire = live.agreger_horaire(conso)
            origine = live.derniere_origine_complete(horaire, n_attendu)
            completes = horaire.filter(pl.col("n_obs") == n_attendu).select("ts_utc", "conso_mw")
            return completes, origine

        return self._obtenir("consommation", self.ttl_conso_s, fabrique)

    def meteo(self) -> pl.DataFrame:
        "Température moyenne pondérée (ts_utc, temp_moyenne), jours récents et prévisions."

        def fabrique():
            meteos = {
                ville: weather.fetch_forecast(lat, lon, past_days=3, forecast_days=3)
                for ville, (lat, lon) in weather.VILLES.items()
            }
            return weather.temperature_moyenne(meteos, weather.poids_egaux())

        return self._obtenir("meteo", self.ttl_meteo_s, fabrique)

    def etat_cache(self) -> dict:
        maintenant = time.monotonic()
        return {cle: round(maintenant - t, 1) for cle, (t, _) in self._cache.items()}


class ServicePrevision:
    def __init__(
        self,
        modeles: dict[int, dict],
        references: dict,
        sources,
        retard_max_heures: float = 3.0,
        maintenant: Callable[[], datetime] = lambda: datetime.now(UTC),
        journal: Journal | None = None,
    ):
        self.modeles = modeles
        self.references = references
        self.sources = sources
        self.retard_max_heures = retard_max_heures
        self.maintenant = maintenant
        self.journal = journal

    @property
    def horizons(self) -> list[int]:
        return sorted(self.modeles)

    def prevoir(self, horizon: int) -> dict:
        if horizon not in self.modeles:
            raise KeyError(f"Horizon non disponible : {horizon}")
        conso_h, origine = self.sources.conso_horaire()
        retard = self.maintenant() - (origine + timedelta(hours=1))
        if retard > timedelta(hours=self.retard_max_heures):
            raise DonneesObsoletes(
                f"Dernière heure complète : {origine.isoformat()} (retard de {retard.total_seconds() / 3600:.1f} h, "
                f"maximum toléré {self.retard_max_heures} h)"
            )
        ligne = live.construire_features_live(conso_h, self.sources.meteo(), origine, horizon)
        resultat = inference.predire(self.modeles[horizon], ligne)
        alertes = evaluer_alertes(ligne, resultat, self.references[str(horizon)])
        reponse = {
            "horizon_heures": horizon,
            "origine_utc": origine,
            "cible_utc": resultat["ts_cible"],
            "cible_paris": resultat["ts_cible"].astimezone(ZoneInfo("Europe/Paris")),
            "p10_mw": resultat["p10"],
            "p50_mw": resultat["p50"],
            "p90_mw": resultat["p90"],
            "niveau_intervalle": self.modeles[horizon]["calibration"]["niveau"],
            "p10_brut_mw": resultat["p10_brut"],
            "p90_brut_mw": resultat["p90_brut"],
            "methode_calibration": resultat["methode_calibration"],
            "retard_donnees_minutes": round(retard.total_seconds() / 60, 1),
            "alertes": alertes,
            "modele_entraine_le": self.modeles[horizon]["meta"]["date_entrainement_utc"],
        }
        if self.journal is not None:
            try:
                self.journal.ajouter(reponse)
            except OSError:
                pass  # la journalisation ne doit jamais empêcher de répondre
        return reponse

    def sante(self) -> dict:
        return {
            "statut": "ok",
            "horizons_disponibles": self.horizons,
            "modeles_entraines_jusqu_au": max(
                m["meta"]["periode_cibles_entrainement"][1] for m in self.modeles.values()
            ),
            "retard_max_heures": self.retard_max_heures,
            "cache": self.sources.etat_cache() if hasattr(self.sources, "etat_cache") else {},
        }
