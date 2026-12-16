# Tableau de bord de suivi des prévisions (Streamlit).
import json
import os
from pathlib import Path

import polars as pl
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
DOSSIER = Path(os.environ.get("DONNEES_MONITORING", RACINE / "monitoring" / "donnees"))

st.set_page_config(page_title="Suivi des prévisions", layout="wide")
st.title("Suivi des prévisions de consommation électrique")

fichiers = {nom: DOSSIER / f"{nom}.parquet" for nom in ("quotidiennes", "alertes", "rapproche")}
if not all(chemin.exists() for chemin in fichiers.values()):
    st.warning(
        f"Données de suivi absentes dans {DOSSIER}. Exécuter le notebook de monitoring pour les produire."
    )
    st.stop()

quotidiennes = pl.read_parquet(fichiers["quotidiennes"])
alertes = pl.read_parquet(fichiers["alertes"])
rapproche = pl.read_parquet(fichiers["rapproche"])
CHEMIN_REFERENCE = Path(
    os.environ.get("REFERENCE_MONITORING", RACINE / "models" / "reference_monitoring.json")
)
reference = json.loads(CHEMIN_REFERENCE.read_text(encoding="utf-8"))

horizon = st.sidebar.selectbox(
    "Horizon (heures)", sorted(quotidiennes["horizon_heures"].unique().to_list())
)
ref = reference[f"H+{horizon}"]["mape_jour_pct"]
q = quotidiennes.filter(pl.col("horizon_heures") == horizon).sort("jour")

derniere = q.tail(1)
c1, c2, c3 = st.columns(3)
c1.metric("Dernier jour suivi", str(derniere["jour"][0]))
c2.metric(
    "MAPE du dernier jour (%)",
    f"{derniere['mape_pct'][0]:.2f}",
    help=f"p95 de référence : {ref['p95']}",
)
c3.metric("Alertes sur la période", int(alertes.filter(pl.col("horizon_heures") == horizon).height))

st.subheader("MAPE journalier et seuils de référence (%)")
courbe = q.select("jour", "mape_pct").with_columns(
    pl.lit(ref["p95"]).alias("seuil_p95"), pl.lit(ref["p99"]).alias("seuil_p99")
)
st.line_chart(courbe.to_pandas().set_index("jour"))

colonne_couverture = [c for c in q.columns if c.startswith("couverture_") and c.endswith("j")]
if colonne_couverture:
    st.subheader("Couverture glissante de l'intervalle P10 – P90")
    st.line_chart(q.select("jour", colonne_couverture[0]).to_pandas().set_index("jour"))

st.subheader("Alertes")
st.dataframe(
    alertes.filter(pl.col("horizon_heures") == horizon).sort("jour", descending=True).to_pandas()
)

st.subheader("Dernières prévisions rapprochées des observations")
st.dataframe(
    rapproche.filter(pl.col("horizon_heures") == horizon)
    .sort("cible_utc", descending=True)
    .head(48)
    .select("cible_utc", "p10_mw", "p50_mw", "p90_mw", "y_obs", "ape_pct", "dans_intervalle")
    .to_pandas()
)
