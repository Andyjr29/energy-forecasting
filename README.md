# 05-energy-forecasting

Prévision de la demande électrique française à H+1 et H+24 avec intervalles de confiance (P10 / P50 / P90).

- Données énergétiques : RTE éCO2mix via ODRÉ (France)
- Données météo : Open-Meteo
- Objectif : MAPE < 3 % à H+1 en validation temporelle glissante (rolling origin CV)

Le projet est réalisé par étapes ; chaque étape correspond à un notebook du dossier `notebooks/`.
