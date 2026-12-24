# Prévision de la demande électrique (France) à H+1 et H+24

[![CI](https://github.com/Andyjr29/energy-forecasting/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Andyjr29/energy-forecasting/actions/workflows/ci.yml)
[![Application Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://energy-forecasting-by-msja.streamlit.app/)

**Application en ligne : [energy-forecasting-by-msja.streamlit.app](https://energy-forecasting-by-msja.streamlit.app/)** (prévision en direct à H+1 et H+24 et suivi des prévisions).

Prévision de la consommation nationale d'électricité (MW) à **H+1** et **H+24**, avec un **intervalle P10 – P90 calibré**, exposée par une API FastAPI alimentée par la consommation récente (RTE éCO2mix via ODRÉ) et la météo (Open-Meteo), avec suivi de la dérive et application Streamlit.

Objectif initial : limiter le coût des écarts de prévision (jusqu'à 100 k€ par heure selon le cahier des charges) avec un **MAPE inférieur à 3 % à H+1**, validé sans fuite temporelle.

## Résultats

Tous les chiffres proviennent des notebooks exécutés (dossier `notebooks/`).

| Évaluation | Période | H+1 | H+24 |
|---|---|---|---|
| **Backtest à origine glissante** (9 plis annuels, toutes les heures, LightGBM) | 2018 – 08/2026 | **MAPE 0,745 %** | **MAPE 1,714 %** |
| Meilleure baseline (persistance à H+1, même heure la veille à H+24) | idem | 3,415 % | 5,300 % |
| Baseline saisonnière J-7 | idem | 6,494 % | 6,494 % |
| **Hors échantillon** (modèles figés, météo d'archive, 2 545 heures par horizon) | 01/09 – 15/12/2026 | **MAPE 0,954 %** (naïf : 3,308 %) | **MAPE 1,595 %** (naïf : 4,887 %) |

Hors échantillon, par source de consommation :

| Source (période) | MAPE H+1 | MAPE H+24 |
|---|---|---|
| Consolidé (septembre – octobre) | 0,780 % | 1,253 % |
| Temps réel (novembre – décembre) | 1,191 % | 2,058 % (biais de +1,4 %) |

L'erreur augmente sur la période temps réel. La cause (changement de source ou évolution réelle, la saison jouant aussi à H+24) n'est pas établie.

Sur les mêmes heures cibles (2023 – 2026, une origine par jour), le modèle statistique MSTL obtient 0,744 % à H+1 (LightGBM : 0,805 %), mais 3,647 % à H+24 (LightGBM : 1,727 %).

**Intervalles P10 – P90 (niveau visé : 0,80)** : couverture de 0,676 (H+1) et 0,592 (H+24) avant calibration, de **0,788 et 0,796** après calibration conforme (backtest 2019 – 2026). Hors échantillon (01/09 – 15/12/2026) : 0,699 (H+1) et 0,817 (H+24) ; après recalibrage de la calibration statique (décalages de 213,9 MW à H+1 et 369,2 MW à H+24, en partie en échantillon sur cette période), 0,75 et 0,81 ; une calibration adaptative sur 30 jours, testée avant ce recalibrage, portait la couverture à H+1 à 0,778.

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
                                       alertes de dérive ; application Streamlit
```

## Structure du dépôt

```
src/            weather.py, features.py, forecasting.py, backtest.py, calibration.py,
                live.py, inference.py, alertes.py, monitoring.py, collecte.py
api/            main.py (application), service.py, schemas.py, README.md
monitoring/     dashboard.py (application Streamlit), requirements.txt, snapshot/
scripts/        collecter_conso.py, actualiser_suivi.py
models/         modèles LightGBM, metadata.json, références d'alerte et de monitoring
tests/          tests anti-fuite temporelle, contrat de l'API, monitoring, calibration, ...
notebooks/      étapes 00 à 14 (données, variables, benchmark, API, monitoring, validation, bilan)
docs/           déploiement, procédure de réentraînement
```

## Utilisation

```
pip install -r requirements-api.txt        # dépendances de l'API
uvicorn api.main:app --port 8000           # lancement local
curl "http://localhost:8000/forecast?horizon=1"
curl "http://localhost:8000/health"
```

Docker : `docker build -t energy-forecast-api .` puis `docker run -p 8000:8000 energy-forecast-api` ; la CI construit et teste l'image à chaque `push`, puis la publie sur GitHub Container Registry lorsque les droits du dépôt le permettent (voir `docs/deploiement.md`).

Application Streamlit : en ligne sur https://energy-forecasting-by-msja.streamlit.app/ ; en local, `pip install -r monitoring/requirements.txt` puis `streamlit run monitoring/dashboard.py` (déploiement décrit dans `docs/deploiement.md`).

Tests et qualité (environnement de développement : `requirements-ci.txt`) : `ruff check . && ruff format --check . && pytest -q`.

Suivi : `python scripts/actualiser_suivi.py` (chaque jour). Archive de la consommation : `python scripts/collecter_conso.py` (chaque jour).

## Méthodologie

- **Pas de fuite temporelle** : validation à origine glissante par années civiles, fenêtre d'entraînement extensible, aucun entraînement sur des cibles inconnues à l'origine ; chaque jeu de variables est testé par perturbation des valeurs futures.
- **Variables** : décalages de la consommation disponibles à l'origine, moyennes et écart-type glissants, température moyenne de huit villes, calendrier en heure de Paris, jours fériés nationaux.
- **Température** : la moyenne multi-villes bat Paris seule (MAPE H+24 : 1,714 % contre 1,922 %) ; sans température, 2,501 %.
- **Parité hors ligne / en ligne** : les variables de l'API sont construites par la même fonction qu'à l'entraînement, avec un test d'égalité exacte.

## Limites connues

- Les modèles sont entraînés sur des cibles allant jusqu'au **31/08/2026** et ne sont pas réentraînés automatiquement.
- **Erreur plus élevée sur la période temps réel** (novembre – décembre) : H+1 à 1,191 % contre 0,780 % sur le consolidé (septembre – octobre). Le jeu temps réel (pas de 15 minutes, valeurs provisoires) n'a aucune heure commune avec le consolidé : l'écart entre sources n'a pas pu être mesuré. `scripts/collecter_conso.py` archive la consommation horaire pour pouvoir la comparer aux valeurs consolidées lorsqu'elles seront publiées.
- **H+24** : surestimation moyenne de +1,4 % sur la période temps réel, observée sur plusieurs fenêtres, même avec une météo d'archive.
- Couverture de l'intervalle à H+1 insuffisante hors échantillon (0,699) ; la calibration statique a été recalculée sur les douze derniers mois hors échantillon (décalages de 213,9 MW à H+1 et 369,2 MW à H+24, voir `models/metadata.json`).
- La température d'entraînement provient de réanalyses ; la production utilise des prévisions (biais moyen de +0,86 °C de l'API par rapport à l'archive sur six jours).
- Une heure par an manque dans le jeu consolidé, à 00:00 UTC le dernier dimanche d'octobre (changement d'heure) ; elle est interpolée.
- Seuls H+1 et H+24 sont modélisés (pas d'horizons intermédiaires).
- Les seuils d'alerte reposent sur un historique unique et sont provisoires.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

**MIT**

## Données utilisées :
- **RTE éCO2mix**, via le portail ODRÉ (Open Data Réseaux Énergies) : Licence Ouverte v2.0 (Etalab), avec mention de la source (« RTE – éCO2mix, ODRÉ ») ;
- **Open-Meteo** : service gratuit pour un usage non commercial ; consulter les conditions du service pour l'attribution et pour tout usage commercial.
