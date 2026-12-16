# Schémas de réponse de l'API.
from datetime import datetime

from pydantic import BaseModel, Field


class PrevisionReponse(BaseModel):
    horizon_heures: int = Field(description="Horizon de prévision en heures (1 ou 24)")
    origine_utc: datetime = Field(
        description="Dernière heure entièrement observée (début de l'heure)"
    )
    cible_utc: datetime = Field(description="Heure prévue (début de l'heure), en UTC")
    cible_paris: datetime = Field(description="Heure prévue, en heure de Paris")
    p10_mw: float = Field(description="Quantile 10 % calibré (MW)")
    p50_mw: float = Field(description="Prévision centrale, quantile 50 % (MW)")
    p90_mw: float = Field(description="Quantile 90 % calibré (MW)")
    niveau_intervalle: float = Field(description="Niveau de l'intervalle [p10 ; p90]")
    p10_brut_mw: float = Field(description="Quantile 10 % avant calibration (MW)")
    p90_brut_mw: float = Field(description="Quantile 90 % avant calibration (MW)")
    methode_calibration: str
    retard_donnees_minutes: float = Field(
        description="Minutes écoulées depuis la fin de l'heure d'origine"
    )
    alertes: list[str] = Field(
        description="Codes d'alerte ; liste vide si aucune anomalie détectée"
    )
    modele_entraine_le: str = Field(description="Date d'entraînement du modèle (UTC)")


class SanteReponse(BaseModel):
    statut: str
    horizons_disponibles: list[int]
    modeles_entraines_jusqu_au: str
    retard_max_heures: float
    cache: dict
