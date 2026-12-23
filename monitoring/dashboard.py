# Application Streamlit : prévision en direct et suivi des prévisions.
import json
import os
import sys
from pathlib import Path

import polars as pl
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

DOSSIER = Path(os.environ.get("DONNEES_MONITORING", RACINE / "monitoring" / "snapshot"))
CHEMIN_REFERENCE = Path(
    os.environ.get("REFERENCE_MONITORING", RACINE / "models" / "reference_monitoring.json")
)


@st.cache_resource(show_spinner="Chargement des modèles...")
def charger_service():
    "Service de prévision (modèles du dépôt, sources ODRÉ et Open-Meteo avec cache), sans journalisation."
    from api.service import ServicePrevision, SourcesReelles
    from src.inference import charger_modeles

    dossier = RACINE / "models"
    references = json.loads((dossier / "references_alertes.json").read_text(encoding="utf-8"))
    return ServicePrevision(
        charger_modeles(dossier), references, SourcesReelles(), retard_max_heures=3.0
    )


def onglet_direct():
    st.subheader("Prévision en direct")
    st.caption(
        "Dernière heure complète de consommation (ODRÉ) et prévisions de température (Open-Meteo). "
        "Les intervalles P10 – P90 sont calibrés ; les alertes signalent une prévision anormale."
    )
    service = st.session_state.get("service_injecte") or charger_service()
    horizon = st.selectbox("Horizon (heures)", service.horizons, key="horizon_direct")
    if st.button("Calculer la prévision"):
        try:
            r = service.prevoir(horizon)
        except Exception as erreur:  # noqa: BLE001 - toute erreur de source ou de données est affichée à l'utilisateur
            st.error(f"Prévision impossible : {type(erreur).__name__} : {erreur}")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("P10 (MW)", f"{r['p10_mw']:,.0f}".replace(",", " "))
        c2.metric("P50 (MW)", f"{r['p50_mw']:,.0f}".replace(",", " "))
        c3.metric("P90 (MW)", f"{r['p90_mw']:,.0f}".replace(",", " "))
        st.write(
            f"Heure prévue (Paris) : **{r['cible_paris']:%d/%m/%Y %H:%M}** | origine (UTC) : {r['origine_utc']:%d/%m/%Y %H:%M}"
        )
        st.write(
            f"Retard des données : {r['retard_donnees_minutes']:.0f} min | calibration : {r['methode_calibration']}"
        )
        if r["alertes"]:
            st.warning("Alertes : " + ", ".join(r["alertes"]))
        else:
            st.success("Aucune alerte sur cette prévision.")


def onglet_suivi():
    st.subheader("Suivi des prévisions")
    fichiers = {nom: DOSSIER / f"{nom}.parquet" for nom in ("quotidiennes", "alertes", "rapproche")}
    if not all(chemin.exists() for chemin in fichiers.values()):
        st.warning(
            f"Données de suivi absentes dans {DOSSIER}. Produire le snapshot avec scripts/actualiser_suivi.py."
        )
        return

    quotidiennes = pl.read_parquet(fichiers["quotidiennes"])
    alertes = pl.read_parquet(fichiers["alertes"])
    rapproche = pl.read_parquet(fichiers["rapproche"])
    reference = json.loads(CHEMIN_REFERENCE.read_text(encoding="utf-8"))

    horizon = st.selectbox(
        "Horizon suivi (heures)",
        sorted(quotidiennes["horizon_heures"].unique().to_list()),
        key="horizon_suivi",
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
    c3.metric(
        "Alertes sur la période", int(alertes.filter(pl.col("horizon_heures") == horizon).height)
    )

    st.markdown("**MAPE journalier et seuils de référence (%)**")
    courbe = q.select("jour", "mape_pct").with_columns(
        pl.lit(ref["p95"]).alias("seuil_p95"), pl.lit(ref["p99"]).alias("seuil_p99")
    )
    st.line_chart(courbe.to_pandas().set_index("jour"))

    colonne_couverture = [c for c in q.columns if c.startswith("couverture_") and c.endswith("j")]
    if colonne_couverture:
        st.markdown("**Couverture glissante de l'intervalle P10 – P90**")
        st.line_chart(q.select("jour", colonne_couverture[0]).to_pandas().set_index("jour"))

    st.markdown("**Alertes**")
    st.dataframe(
        alertes.filter(pl.col("horizon_heures") == horizon)
        .sort("jour", descending=True)
        .to_pandas()
    )

    st.markdown("**Dernières prévisions rapprochées des observations**")
    st.dataframe(
        rapproche.filter(pl.col("horizon_heures") == horizon)
        .sort("cible_utc", descending=True)
        .head(48)
        .select("cible_utc", "p10_mw", "p50_mw", "p90_mw", "y_obs", "ape_pct", "dans_intervalle")
        .to_pandas()
    )


st.set_page_config(page_title="Prévision de la demande électrique", layout="wide")
st.title("Prévision de la demande électrique (France)")
tab_direct, tab_suivi = st.tabs(["Prévision en direct", "Suivi des prévisions"])
with tab_direct:
    onglet_direct()
with tab_suivi:
    onglet_suivi()
