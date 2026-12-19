[![CI](https://github.com/Andyjr29/energy-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Andyjr29/energy-forecasting/actions/workflows/ci.yml)

# Prévision de la demande électrique (France) à H+1 et H+24

Prévision de la consommation nationale d'électricité (MW) à **H+1** et **H+24**, avec un **intervalle P10 – P90 calibré**, exposée par une API FastAPI alimentée par la consommation récente (RTE éCO2mix via ODRÉ) et la météo (Open-Meteo), avec suivi de la dérive.

Objectif initial : limiter le coût des écarts de prévision (jusqu'à 100 k€ par heure selon le cahier des charges) avec un **MAPE inférieur à 3 % à H+1**, validé sans fuite temporelle.

## Résultats

Tous les chiffres proviennent des notebooks exécutés (dossier `notebooks/`).

| Évaluation | Période | H+1 | H+24 |
|---|---|---|---|
| **Backtest à origine glissante** (9 plis annuels, toutes les heures, LightGBM) | 2018 – 08/2026 | **MAPE 0,745 %** | **MAPE 1,714 %** |
| Meilleure baseline (persistance à H+1, même heure la veille à H+24) | idem | 3,415 % | 5,300 % |
| Baseline saisonnière J-7 | idem | 6,494 % | 6,494 % |
| **Hors échantillon** (modèles figés, météo d'archive) | 08/11 – 10/12/2026 | MAPE 1,160 % (naïf : 2,902 %) | MAPE 1,958 % (naïf : 5,389 %) |

Sur les mêmes heures cibles (2023 – 2026, une origine par jour), le modèle statistique MSTL obtient 0,744 % à H+1 (LightGBM : 0,805 %), mais 3,647 % à H+24 (LightGBM : 1,727 %).

**Intervalles P10 – P90 (niveau visé : 0,80)** : couverture de 0,676 (H+1) et 0,592 (H+24) avant calibration, de **0,788 et 0,796** après calibration conforme (backtest 2019 – 2026). Hors échantillon : 0,634 (H+1) et 0,788 (H+24).

## Architecture

```
ODRÉ éCO2mix (consolidé + temps réel)   Open-Meteo (archive + prévisions, 8 villes)
              \                                   /
               v                                 v
        Série horaire UTC alignée (Polars)  ->  Variables : lags H-1/H-24/H-168, fenêtres,
                                                 température, calendrier, jours fériés
                                                              |
                                  Baselines  ->  StatsForecast (AutoETS, MSTL)  ->  LightGBM (quantiles)
                                                              |
                                  Calibration conforme des intervalles (CQR)
                                                              |
                         API FastAPI (/forecast, /health) -- Docker --> journal des prévisions
                                                              |
                          Monitoring : rapprochement, MAPE et couverture glissants,
                                       alertes de dérive, tableau de bord Streamlit
```

## Structure du dépôt

```
src/            weather.py, features.py, forecasting.py, backtest.py, calibration.py,
                live.py, inference.py, alertes.py, monitoring.py, collecte.py
api/            main.py (application), service.py, schemas.py, README.md
monitoring/     dashboard.py (Streamlit)
scripts/        collecter_conso.py, actualiser_suivi.py
models/         modèles LightGBM, metadata.json, références d'alerte et de monitoring
tests/          tests anti-fuite temporelle, contrat de l'API, monitoring, calibration, ...
notebooks/      étapes 00 à 12 (données, variables, benchmark, API, monitoring, validation)
docs/           procédure de réentraînement
```

## Utilisation

```
pip install -r requirements-api.txt        # dépendances de l'API
uvicorn api.main:app --port 8000           # lancement local
curl "http://localhost:8000/forecast?horizon=1"
curl "http://localhost:8000/health"
```

Docker (image non construite à ce jour) : `docker build -t energy-forecast-api .` puis `docker run -p 8000:8000 energy-forecast-api`. Détails, codes d'erreur et variables d'environnement : `api/README.md`.

Tests et qualité (environnement de développement : `requirements-ci.txt`) : `ruff check . && ruff format --check . && pytest -q`.

Suivi : `python scripts/actualiser_suivi.py` (chaque jour), `streamlit run monitoring/dashboard.py`. Archive de la consommation : `python scripts/collecter_conso.py` (chaque jour, voir ci-dessous).

## Méthodologie

- **Pas de fuite temporelle** : validation à origine glissante par années civiles, fenêtre d'entraînement extensible, aucun entraînement sur des cibles inconnues à l'origine ; chaque jeu de variables est testé par perturbation des valeurs futures.
- **Variables** : décalages de la consommation disponibles à l'origine, moyennes et écart-type glissants, température moyenne de huit villes, calendrier en heure de Paris, jours fériés nationaux.
- **Température** : la moyenne multi-villes bat Paris seule (MAPE H+24 : 1,714 % contre 1,922 %) ; sans température, 2,501 %.
- **Parité hors ligne / en ligne** : les variables de l'API sont construites par la même fonction qu'à l'entraînement, avec un test d'égalité exacte.

## Limites connues

- Les modèles sont entraînés sur des cibles allant jusqu'au **31/08/2026** et ne sont pas réentraînés automatiquement. Le jeu consolidé a depuis été actualisé (jusqu'au 31/10/2026) : la validation sur cette période est décrite dans le notebook 13. Le jeu temps réel, lui, ne contenait qu'environ 47 jours de mesures au 17/12/2026 : `scripts/collecter_conso.py` archive la consommation horaire chaque jour pour que la période récente reste disponible lorsque le jeu consolidé tarde à être publié.
- **H+1 hors échantillon** : MAPE de 1,160 % sur 33 jours (novembre et décembre 2026), supérieur au backtest (0,745 %), avec une couverture calibrée de 0,634. La cause n'est pas établie ; l'écart entre données consolidées et temps réel n'a pas encore été mesuré (voir notebook 13).
- **H+24** : surestimation moyenne d'environ 1,2 % observée sur deux fenêtres indépendantes (étape 9 et validation prolongée), même avec une météo d'archive.
- La température d'entraînement provient de réanalyses ; la production utilise des prévisions (biais moyen de +0,86 °C de l'API par rapport à l'archive sur six jours).
- Seuls H+1 et H+24 sont modélisés (pas d'horizons intermédiaires).
- Les seuils d'alerte reposent sur un historique unique et sont provisoires.
- L'image Docker a été construite et la CI a été exécutée sur GitHub.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT
