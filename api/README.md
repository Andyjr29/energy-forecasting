# API de prévision de la demande électrique

Prévision de la consommation nationale française (MW) à **H+1** et **H+24**, avec un intervalle P10 – P90 calibré.

## Points d'accès

| Méthode | Chemin | Description |
|---|---|---|
| GET | `/health` | État du service (modèles chargés, horizons, tolérance de retard, âge des caches). N'interroge pas les sources externes. |
| GET | `/forecast?horizon=1` ou `24` | Prévision de l'heure `origine + horizon`. |
| GET | `/docs` | Documentation interactive (OpenAPI). |

La réponse de `/forecast` contient : `origine_utc`, `cible_utc`, `cible_paris`, `p10_mw`, `p50_mw`, `p90_mw` (calibrés), `p10_brut_mw`, `p90_brut_mw`, `methode_calibration`, `retard_donnees_minutes`, `alertes` et `modele_entraine_le`.

## Codes d'erreur

| Code | Cause |
|---|---|
| 422 | Horizon invalide (valeurs admises : 1 et 24) |
| 503 | Données de consommation obsolètes (retard supérieur à `RETARD_MAX_HEURES`) ou historique insuffisant |
| 502 | Source externe (ODRÉ, Open-Meteo) indisponible |

## Codes d'alerte (champ `alertes`)

- `variable_hors_plage:<variable>` : une variable d'entrée sort de la plage observée à l'entraînement ;
- `croisement_quantiles` : les quantiles bruts n'étaient pas ordonnés (ils sont triés avant calibration) ;
- `prevision_hors_plage_historique` : la prévision centrale sort de la plage historique de consommation ;
- `variation_inhabituelle` : l'écart relatif avec la dernière consommation observée dépasse le p99 de l'entraînement.

## Variables d'environnement

| Variable | Défaut | Rôle |
|---|---|---|
| `MODELS_DIR` | `models/` du dépôt | Dossier des modèles et de leurs métadonnées |
| `RETARD_MAX_HEURES` | 3 | Retard maximal toléré (heures) avant de refuser de prévoir |
| `TTL_CONSO_S` | 300 | Durée de vie du cache de consommation (secondes) |
| `TTL_METEO_S` | 900 | Durée de vie du cache météo (secondes) |

## Lancement

Local : `uvicorn api.main:app --port 8000` (depuis la racine du dépôt).

Docker : `docker build -t energy-forecast-api .` puis `docker run -p 8000:8000 energy-forecast-api`.

## Limites connues

- Les modèles sont entraînés sur des cibles allant jusqu'au 31/08/2026 et ne sont pas réentraînés automatiquement.
- La température d'entraînement provient de réanalyses ; la production utilise les prévisions Open-Meteo (écart mesuré : biais moyen de +0,86 °C sur six jours).
- Les intervalles calibrés sont améliorés mais non strictement calibrés (couverture instable d'une année à l'autre).

## Journal des prévisions et suivi

Chaque nouvelle prévision (horizon, origine, version du modèle) est ajoutée à un journal JSON Lines, sans doublon.

| Variable | Défaut | Rôle |
|---|---|---|
| `JOURNAL_PREVISIONS` | `logs/previsions.jsonl` | Fichier du journal (à monter comme volume sous Docker : `-v $(pwd)/logs:/app/logs`) |

Le suivi (rapprochement avec les observations, MAPE et couverture glissants, alertes de dérive) est décrit dans le notebook 10 ; le tableau de bord se lance avec `streamlit run monitoring/dashboard.py` (variables `DONNEES_MONITORING` et `REFERENCE_MONITORING`).
