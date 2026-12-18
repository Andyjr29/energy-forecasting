# Suivi des prévisions : journal, rapprochement avec les observations, métriques et alertes de dérive.
from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import polars as pl


class Journal:
    "Journal JSON Lines des prévisions émises, sans doublon (horizon, origine, version du modèle)."

    def __init__(self, chemin):
        self.chemin = Path(chemin)
        self._verrou = threading.Lock()
        self._cles: set[tuple] = set()
        if self.chemin.exists():
            for ligne in self.chemin.read_text(encoding="utf-8").splitlines():
                if ligne.strip():
                    self._cles.add(self._cle(json.loads(ligne)))

    @staticmethod
    def _cle(enregistrement: dict) -> tuple:
        return (
            enregistrement["horizon_heures"],
            str(enregistrement["origine_utc"]),
            enregistrement["modele_entraine_le"],
        )

    def ajouter(self, enregistrement: dict) -> bool:
        "Ajoute une prévision ; retourne False si elle figure déjà dans le journal."
        horodatage = datetime.now(UTC).isoformat(timespec="seconds")
        ligne = json.loads(
            json.dumps(
                {**enregistrement, "enregistre_le": horodatage}, default=lambda o: o.isoformat()
            )
        )
        cle = self._cle(ligne)
        with self._verrou:
            if cle in self._cles:
                return False
            self.chemin.parent.mkdir(parents=True, exist_ok=True)
            with self.chemin.open("a", encoding="utf-8") as fichier:
                fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            self._cles.add(cle)
            return True


def lire_journal(chemin) -> pl.DataFrame:
    "Prévisions journalisées, avec dates typées (UTC) et nombre d'alertes."
    lignes = [
        json.loads(ligne)
        for ligne in Path(chemin).read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]
    if not lignes:
        return pl.DataFrame()
    df = pl.DataFrame(lignes, infer_schema_length=None)
    dates = ["origine_utc", "cible_utc", "enregistre_le"]
    return df.with_columns(
        *[pl.col(c).str.to_datetime(time_zone="UTC").dt.cast_time_unit("us") for c in dates],
        pl.col("alertes").list.len().alias("n_alertes"),
    )


def rapprocher(previsions: pl.DataFrame, observations: pl.DataFrame) -> pl.DataFrame:
    "Joint chaque prévision à la consommation observée de son heure cible (heures complètes : ts_utc, conso_mw)."
    obs = observations.select(
        pl.col("ts_utc").dt.cast_time_unit("us"), pl.col("conso_mw").alias("y_obs")
    )
    joint = previsions.join(obs, left_on="cible_utc", right_on="ts_utc", how="inner")
    y = pl.col("y_obs")
    return joint.with_columns(
        ((pl.col("p50_mw") - y) / y * 100).alias("erreur_signee_pct"),
        ((y >= pl.col("p10_mw")) & (y <= pl.col("p90_mw"))).alias("dans_intervalle"),
        ((y >= pl.col("p10_brut_mw")) & (y <= pl.col("p90_brut_mw"))).alias("dans_intervalle_brut"),
    ).with_columns(pl.col("erreur_signee_pct").abs().alias("ape_pct"))


def metriques_quotidiennes(rapproche: pl.DataFrame) -> pl.DataFrame:
    "Métriques par horizon et par jour calendaire (heure de Paris), selon la date de la cible."
    alertes = pl.col("n_alertes").sum() if "n_alertes" in rapproche.columns else pl.lit(0)
    return (
        rapproche.with_columns(
            pl.col("cible_utc").dt.convert_time_zone("Europe/Paris").dt.date().alias("jour")
        )
        .group_by(["horizon_heures", "jour"])
        .agg(
            pl.len().alias("n"),
            pl.col("ape_pct").sum().alias("somme_ape"),
            pl.col("ape_pct").mean().alias("mape_pct"),
            pl.col("erreur_signee_pct").mean().alias("biais_pct"),
            pl.col("dans_intervalle").sum().alias("n_dans"),
            pl.col("dans_intervalle").mean().alias("couverture"),
            alertes.alias("n_alertes"),
        )
        .sort("horizon_heures", "jour")
    )


def metriques_glissantes(quotidiennes: pl.DataFrame, jours: int = 7) -> pl.DataFrame:
    "Ajoute le MAPE et la couverture sur une fenêtre glissante de `jours` jours calendaires."
    fenetre = f"{jours}d"
    morceaux = []
    for (_,), g in quotidiennes.group_by(["horizon_heures"], maintain_order=True):
        g = g.sort("jour").with_columns(
            pl.col("n").rolling_sum_by("jour", window_size=fenetre).alias("n_fen"),
            pl.col("somme_ape").rolling_sum_by("jour", window_size=fenetre).alias("ape_fen"),
            pl.col("n_dans").rolling_sum_by("jour", window_size=fenetre).alias("dans_fen"),
        )
        morceaux.append(
            g.with_columns(
                (pl.col("ape_fen") / pl.col("n_fen")).alias(f"mape_{jours}j_pct"),
                (pl.col("dans_fen") / pl.col("n_fen")).alias(f"couverture_{jours}j"),
            ).drop("ape_fen", "dans_fen")
        )
    return pl.concat(morceaux)


SCHEMA_ALERTES = {
    "horizon_heures": pl.Int64,
    "jour": pl.Date,
    "regle": pl.String,
    "niveau": pl.String,
    "valeur": pl.Float64,
    "seuil": pl.Float64,
}


def alertes_derive(
    glissantes: pl.DataFrame,
    reference: dict,
    couverture_min: dict[int, float] | None = None,
    n_min_jour: int = 12,
    n_min_fenetre: int = 84,
    jours: int = 7,
) -> pl.DataFrame:
    """Alertes de dérive, calculées jour par jour.

    Règles : MAPE journalier au-dessus du p95 (avertissement) ou du p99 (critique) de la référence ;
    MAPE glissant au-dessus du p90 journalier de la référence ; couverture glissante sous le minimum
    donné ; présence d'alertes émises par l'API. Les jours et fenêtres trop peu fournis sont ignorés.
    """
    couverture_min = couverture_min or {}
    lignes = []
    for ligne in glissantes.iter_rows(named=True):
        h, jour = ligne["horizon_heures"], ligne["jour"]
        ref = reference[f"H+{h}"]["mape_jour_pct"]

        def ajouter(regle, niveau, valeur, seuil, h=h, jour=jour):
            lignes.append(
                {
                    "horizon_heures": h,
                    "jour": jour,
                    "regle": regle,
                    "niveau": niveau,
                    "valeur": valeur,
                    "seuil": seuil,
                }
            )

        if ligne["n"] >= n_min_jour:
            if ligne["mape_pct"] > ref["p99"]:
                ajouter("mape_jour_au_dessus_p99", "critique", ligne["mape_pct"], ref["p99"])
            elif ligne["mape_pct"] > ref["p95"]:
                ajouter("mape_jour_au_dessus_p95", "avertissement", ligne["mape_pct"], ref["p95"])
        if ligne["n_fen"] >= n_min_fenetre:
            if ligne[f"mape_{jours}j_pct"] > ref["p90"]:
                ajouter(
                    f"mape_{jours}j_au_dessus_p90",
                    "avertissement",
                    ligne[f"mape_{jours}j_pct"],
                    ref["p90"],
                )
            minimum = couverture_min.get(h)
            if minimum is not None and ligne[f"couverture_{jours}j"] < minimum:
                ajouter(
                    f"couverture_{jours}j_sous_minimum",
                    "avertissement",
                    ligne[f"couverture_{jours}j"],
                    minimum,
                )
        if ligne["n_alertes"] > 0:
            ajouter("alertes_emises_par_l_api", "information", float(ligne["n_alertes"]), 0.0)
    return pl.DataFrame(lignes, schema=SCHEMA_ALERTES)


def actualiser(
    journal_chemin,
    observations: pl.DataFrame,
    reference: dict,
    seuils: dict,
    dossier_sortie,
    rejeu_rapproche: pl.DataFrame | None = None,
) -> dict:
    """Met à jour les fichiers lus par le tableau de bord (rapproché, métriques quotidiennes, alertes).

    `observations` : heures complètes (ts_utc, conso_mw). `rejeu_rapproche` : prévisions rejouées déjà
    rapprochées, étiquetées « rejeu ». Sans aucune prévision rapprochée, rien n'est écrit.
    """
    rapproches = []
    if rejeu_rapproche is not None:
        rapproches.append(rejeu_rapproche.with_columns(pl.lit("rejeu").alias("source")))
    n_journal = 0
    if Path(journal_chemin).exists():
        previsions = lire_journal(journal_chemin)
        n_journal = previsions.height
        if not previsions.is_empty():
            api = rapprocher(previsions, observations)
            if not api.is_empty():
                rapproches.append(api.with_columns(pl.lit("api").alias("source")))
    if not rapproches:
        return {"n_journal": n_journal, "n_rapproches": 0, "n_alertes": 0, "ecrit": False}

    rapproche = pl.concat(rapproches, how="diagonal_relaxed")
    jours = int(seuils.get("fenetre_jours", 7))
    quotidiennes = metriques_glissantes(metriques_quotidiennes(rapproche), jours)
    alertes = alertes_derive(
        quotidiennes,
        reference,
        couverture_min={int(h): v for h, v in seuils.get("couverture_min_7j", {}).items()},
        n_min_jour=int(seuils.get("n_min_jour", 12)),
        n_min_fenetre=int(seuils.get("n_min_fenetre", 84)),
        jours=jours,
    )
    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    rapproche.write_parquet(dossier / "rapproche.parquet")
    quotidiennes.write_parquet(dossier / "quotidiennes.parquet")
    alertes.write_parquet(dossier / "alertes.parquet")
    return {
        "n_journal": n_journal,
        "n_rapproches": rapproche.height,
        "n_alertes": alertes.height,
        "ecrit": True,
    }
