# Procédure de réentraînement et de mise à jour

Cette procédure est une **recommandation** ; les déclencheurs et critères chiffrés sont à ajuster avec l'expérience.

## 1. Déclencheurs

- alertes de dérive soutenues sur 7 jours (MAPE glissant au-dessus du p90 de référence, couverture glissante sous le minimum) ;
- alertes critiques répétées (MAPE journalier au-dessus du p99 de référence) ;
- mise à disposition de nouvelles données consolidées couvrant une période longue (plusieurs mois) ;
- à défaut, revue périodique (par exemple trimestrielle).

## 2. Données

1. Archiver régulièrement la consommation temps réel : `python scripts/collecter_conso.py` (une fois par jour). Le jeu ODRÉ temps réel ne contenait qu'environ 47 jours de mesures au 17/12/2026.
2. Vérifier si le jeu consolidé a été actualisé (dernière date disponible) ; le cas échéant, le retélécharger (notebook 01) et recomposer la série (notebooks 01 et 02).
3. Compléter la météo d'archive pour la période (notebook 02) ; contrôler la continuité de la série (trous, heures interpolées).
4. Entre les deux sources (consolidé demi-heure, temps réel quart d'heure), comparer les heures communes dès qu'il en existe (les heures archivées par `scripts/collecter_conso.py` seront comparables aux valeurs consolidées lorsqu'elles seront publiées) et consigner l'écart : à ce jour, l'erreur à H+1 est plus élevée sur le temps réel que sur le consolidé, sans que la cause (source ou évolution réelle) soit établie.
5. Une heure manque chaque année à 00:00 UTC le dernier dimanche d'octobre dans le jeu consolidé (anomalie liée au changement d'heure) ; elle est interpolée et exclue des métriques.

## 3. Entraînement et calibration

Une calibration adaptative (décalage recalculé sur les 30 derniers jours) a donné de meilleures couvertures à H+1 sur la validation étendue (0,778 contre 0,699 pour la calibration statique) ; elle n'est pas encore en production.

1. Reconstruire les variables avec `src/features.py` (notebook 03).
2. Évaluer le candidat avec le protocole de validation (`src/backtest.py`), puis **sur une période postérieure aux données d'entraînement** (notebook 11) : ne jamais valider sur des données d'entraînement.
3. Entraîner les modèles finaux et calculer le décalage de calibration sur les prévisions hors échantillon récentes (notebook 07, section 8).

## 4. Critères d'acceptation (à valider)

- MAPE à H+1 inférieur à 3 % en validation glissante (objectif du projet) et non dégradé par rapport au modèle en production sur la même période hors échantillon ;
- couverture de l'intervalle P10 – P90 au moins aussi bonne que celle du modèle en production ;
- tous les tests passent (`pytest -q`).

## 5. Déploiement

1. Étiqueter le dépôt (`git tag`) avant de remplacer les fichiers de `models/` afin de pouvoir revenir en arrière.
2. Remplacer `models/` (modèles, `metadata.json`, références et seuils de monitoring recalculés).
3. Reconstruire et publier l'image Docker.
4. Surveiller le tableau de bord pendant au moins 7 jours après la mise en production.
