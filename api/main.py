# API FastAPI : prévision de la demande électrique à H+1 et H+24 avec intervalles P10 / P50 / P90.
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request

from api.schemas import PrevisionReponse, SanteReponse
from api.service import DonneesObsoletes, ServicePrevision, SourceIndisponible, SourcesReelles
from src.inference import charger_modeles
from src.monitoring import Journal

RACINE = Path(__file__).resolve().parents[1]


def construire_service_par_defaut() -> ServicePrevision:
    "Service configuré par variables d'environnement (valeurs par défaut documentées dans le README)."
    dossier = Path(os.environ.get("MODELS_DIR", RACINE / "models"))
    modeles = charger_modeles(dossier)
    references = json.loads((dossier / "references_alertes.json").read_text(encoding="utf-8"))
    sources = SourcesReelles(
        ttl_conso_s=float(os.environ.get("TTL_CONSO_S", 300)),
        ttl_meteo_s=float(os.environ.get("TTL_METEO_S", 900)),
    )
    return ServicePrevision(
        modeles,
        references,
        sources,
        retard_max_heures=float(os.environ.get("RETARD_MAX_HEURES", 3)),
        journal=Journal(os.environ.get("JOURNAL_PREVISIONS", RACINE / "logs" / "previsions.jsonl")),
    )


def creer_app(service: ServicePrevision | None = None) -> FastAPI:
    @asynccontextmanager
    async def cycle_de_vie(app: FastAPI):
        app.state.service = service if service is not None else construire_service_par_defaut()
        yield

    app = FastAPI(
        title="Prévision de la demande électrique (France)",
        description="Prévision à H+1 et H+24 de la consommation nationale (MW) avec intervalle P10 – P90 calibré.",
        version="1.0.0",
        lifespan=cycle_de_vie,
    )

    @app.get("/health", response_model=SanteReponse)
    def health(request: Request):
        return request.app.state.service.sante()

    @app.get("/forecast", response_model=PrevisionReponse)
    def forecast(
        request: Request,
        horizon: Annotated[int, Query(description="Horizon de prévision en heures (1 ou 24)")],
    ):
        service = request.app.state.service
        if horizon not in service.horizons:
            raise HTTPException(
                status_code=422,
                detail=f"Horizon non disponible : {horizon} (valeurs admises : {service.horizons})",
            )
        try:
            return service.prevoir(horizon)
        except DonneesObsoletes as erreur:
            raise HTTPException(
                status_code=503, detail=f"Données de consommation obsolètes : {erreur}"
            ) from erreur
        except SourceIndisponible as erreur:
            raise HTTPException(
                status_code=502, detail=f"Source de données indisponible : {erreur}"
            ) from erreur
        except ValueError as erreur:
            raise HTTPException(
                status_code=503, detail=f"Données insuffisantes : {erreur}"
            ) from erreur

    return app


app = creer_app()
