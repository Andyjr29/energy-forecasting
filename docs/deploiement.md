# Déploiement

Deux éléments se déploient séparément : l'**API FastAPI** (conteneur Docker) et l'**application Streamlit** (prévision en direct et suivi). Streamlit Community Cloud n'héberge que des applications Streamlit : l'API nécessite un hébergeur de conteneurs.

## 1. API FastAPI avec Docker

### Construction et publication par la CI
À chaque `push` sur `main`, le job `docker` de `.github/workflows/ci.yml` construit l'image, la teste (démarrage du conteneur, `/health`, rejet de `horizon=2` en 422) puis la publie sur GitHub Container Registry sous `ghcr.io/<propriétaire en minuscules>/energy-forecast-api` (étiquettes `latest` et SHA du commit). Résultat consultable dans l'onglet **Actions** ; l'image apparaît dans la section **Packages** du compte GitHub.

### Construction locale
```
docker build -t energy-forecast-api .
docker run -d --name energy-api -p 8000:8000 -v "$(pwd)/logs:/app/logs" energy-forecast-api
curl http://localhost:8000/health
curl "http://localhost:8000/forecast?horizon=1"
```
Le volume `logs` conserve le journal des prévisions (`/app/logs/previsions.jsonl`) entre deux démarrages.

### Utilisation de l'image publiée
```
docker pull ghcr.io/<proprietaire>/energy-forecast-api:latest
docker run -d -p 8000:8000 -v "$(pwd)/logs:/app/logs" ghcr.io/<proprietaire>/energy-forecast-api:latest
```
Un paquet GHCR est privé par défaut : le rendre public (Paramètres du paquet) ou se connecter avec `docker login ghcr.io` et un jeton ayant le droit `read:packages`.

### Variables d'environnement
`RETARD_MAX_HEURES` (défaut 3), `TTL_CONSO_S` (300), `TTL_METEO_S` (900), `JOURNAL_PREVISIONS` (`/app/logs/previsions.jsonl` dans l'image), `MODELS_DIR` (`/app/models`). Exemple : `docker run -e RETARD_MAX_HEURES=2 ...`.

### Hébergement du conteneur
Tout service acceptant une image Docker convient (machine virtuelle, service de conteneurs d'un fournisseur cloud, plateforme de type PaaS). Points à prévoir : le port 8000, la sonde de santé `GET /health`, un volume pour `/app/logs`, l'accès sortant vers `odre.opendatasoft.com` et `api.open-meteo.com`.

## 2. Application Streamlit (Streamlit Community Cloud)

Fichier principal : `monitoring/dashboard.py`. Deux onglets : **Prévision en direct** (calcule la prévision H+1 ou H+24 à la demande, avec les modèles du dépôt et les sources ODRÉ et Open-Meteo) et **Suivi des prévisions** (lit les fichiers de `monitoring/snapshot/`).

Les fichiers de configuration sont déjà dans le dépôt : `monitoring/requirements.txt` (dépendances, dans le dossier du fichier principal) et `packages.txt` (bibliothèque système `libgomp1` pour LightGBM).

### Étapes
1. Vérifier que le dépôt GitHub contient `models/` (modèles, `metadata.json`, `references_alertes.json`, `reference_monitoring.json`) et `monitoring/snapshot/` ; les modèles pèsent environ 17 Mo.
2. Se connecter à **share.streamlit.io** avec le compte GitHub et autoriser l'accès au dépôt (privé ou public).
3. Choisir **Create app**, puis le dépôt `energy-forecasting`, la branche `main` et le fichier principal `monitoring/dashboard.py`.
4. Dans **Advanced settings**, choisir la version de Python (3.12 ou 3.13). Aucun secret n'est nécessaire : les deux sources de données sont publiques.
5. Lancer le déploiement. Le premier démarrage installe les dépendances et peut durer quelques minutes ; les journaux s'affichent dans l'interface.
6. Contrôler : l'onglet « Prévision en direct » (bouton **Calculer la prévision**) et l'onglet « Suivi » (courbes et alertes).
7. Actualiser le suivi : régénérer le snapshot (`python scripts/actualiser_suivi.py --sortie monitoring/snapshot`, ou le notebook 14), puis `git add monitoring/snapshot && git commit && git push`. L'application se met à jour à chaque push sur la branche déployée.

### Points d'attention
- Le système de fichiers de Streamlit Community Cloud n'est pas persistant : l'application ne journalise pas les prévisions et le suivi repose sur le snapshot du dépôt.
- Les intitulés de l'interface de Streamlit Community Cloud et sa recherche des fichiers de dépendances peuvent évoluer : en cas d'écart, se référer à la documentation de la plateforme.
- Sans trafic, l'application peut se mettre en veille et redémarrer à la première visite.
