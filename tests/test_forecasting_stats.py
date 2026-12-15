# Tests de l'évaluation StatsForecast : origines, horizons retenus, absence de fuite.
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

pytest.importorskip("statsforecast")

from statsforecast.models import MSTL, AutoETS, SeasonalNaive  # noqa: E402

from src.forecasting import previsions_statsforecast  # noqa: E402

DEBUT = datetime(2022, 11, 1, tzinfo=UTC)
FIN = datetime(2022, 11, 11, tzinfo=UTC)


def serie(n_jours: int = 400) -> pl.DataFrame:
    n = n_jours * 24
    debut = datetime(2022, 1, 1, tzinfo=UTC)
    ts = [debut + timedelta(hours=i) for i in range(n)]
    return (
        pl.DataFrame({"ts_utc": ts})
        .with_row_index("i")
        .with_columns(
            (50000 + 8000 * (pl.col("i") * 2 * 3.14159 / 24).sin() + pl.col("i") % 53 * 15).alias(
                "conso_mw"
            )
        )
        .drop("i")
    )


def test_origines_horizons_et_bornes():
    res = previsions_statsforecast(serie(), [SeasonalNaive(season_length=24)], DEBUT, FIN, h=24)
    assert set(res["pas_horizon"].to_list()) == {1, 24}
    cutoffs = sorted(res["cutoff"].unique().to_list())
    assert len(cutoffs) == 9
    assert {b - a for a, b in zip(cutoffs, cutoffs[1:], strict=False)} == {timedelta(hours=25)}
    assert res["ts_utc"].min() >= DEBUT
    assert res["ts_utc"].max() <= FIN - timedelta(hours=1)
    assert {"p10", "p50", "p90"} <= set(res.columns)


FABRIQUES = {
    "autoets": lambda: AutoETS(season_length=24, alias="autoets"),
    "mstl": lambda: MSTL(
        season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"), alias="mstl"
    ),
}


@pytest.mark.parametrize("nom", ["autoets", "mstl"])
def test_absence_de_fuite_avec_modele_ajuste(nom):
    modeles = [FABRIQUES[nom]()]
    ref = previsions_statsforecast(serie(), modeles, DEBUT, FIN, input_size=24 * 60)
    cutoffs = sorted(ref["cutoff"].unique().to_list())
    coupure = cutoffs[3]
    perturbe = serie().with_columns(
        pl.when(pl.col("ts_utc") > coupure)
        .then(1e9)
        .otherwise(pl.col("conso_mw"))
        .alias("conso_mw")
    )
    alt = previsions_statsforecast(perturbe, modeles, DEBUT, FIN, input_size=24 * 60)
    # Les fenêtres dont l'origine précède la coupure ne dépendent pas des valeurs postérieures
    avant = ["cutoff", "pas_horizon", "p50"]
    a = ref.filter(pl.col("cutoff") <= coupure).select(avant).sort("cutoff", "pas_horizon")
    b = alt.filter(pl.col("cutoff") <= coupure).select(avant).sort("cutoff", "pas_horizon")
    assert a["p50"].to_list() == pytest.approx(b["p50"].to_list())
    # Le test est discriminant : les fenêtres suivantes sont bien affectées
    a2 = ref.filter(pl.col("cutoff") > coupure).sort("cutoff", "pas_horizon")["p50"].to_list()
    b2 = alt.filter(pl.col("cutoff") > coupure).sort("cutoff", "pas_horizon")["p50"].to_list()
    assert a2 != b2
