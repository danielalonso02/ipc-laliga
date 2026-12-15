"""Validación de la posesión de valor frente a posesión, field tilt y xG, a nivel de equipo y temporada.

Con 20 equipos, una correlación tiene un margen de error de unas ±0,3: las
diferencias pequeñas entre métricas no son concluyentes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .eventos import SHOT_TYPES

METRICS = ["possession_pct", "field_tilt", "pvalor_pesos_fijos", "pvalor", "pvalor_continuo", "pvalor_calidad", "xg_share"]
LABELS = {"possession_pct": "Posesión %", "field_tilt": "Field tilt", "pvalor_pesos_fijos": "Posesión de valor, pesos fijos",
          "pvalor": "Posesión de valor (pesos con xG)", "pvalor_continuo": "Posesión de valor continua", "pvalor_calidad": "Valor por segundo",
          "xg_share": "% de xG"}


def _m(mt: pd.DataFrame) -> list[str]:
    """Métricas presentes (pvalor_continuo solo existe si se ajustó el modelo continuo)."""
    return [k for k in METRICS if k in mt]


def match_level(tm: pd.DataFrame, matches: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Una fila por equipo y partido con métricas, resultado, xG y tiros (sin penaltis)."""
    m = matches.set_index("game_id")
    tm = tm.copy()
    tm["home"] = tm["team_id"] == tm["game_id"].map(m["home_team_id"])
    tm["team"] = np.where(tm["home"], tm["game_id"].map(m["home_team"]), tm["game_id"].map(m["away_team"]))
    gf = np.where(tm["home"], tm["game_id"].map(m["home_score"]), tm["game_id"].map(m["away_score"]))
    ga = np.where(tm["home"], tm["game_id"].map(m["away_score"]), tm["game_id"].map(m["home_score"]))
    tm["gf"], tm["ga"] = gf, ga
    tm["points"] = np.select([gf > ga, gf == ga], [3, 1], 0)
    tm["matchday"] = tm["game_id"].map(m["matchday"])

    shots = events[events["type_id"].isin(SHOT_TYPES) & ~events["penalty"]]
    by = shots.groupby(["game_id", "team_id"])
    idx = pd.MultiIndex.from_frame(tm[["game_id", "team_id"]])
    tm["shots"] = by.size().reindex(idx).fillna(0).to_numpy()
    tm["xg"] = by["xg"].sum().reindex(idx).fillna(0).to_numpy()
    g = tm.groupby("game_id")
    tm["shots_against"] = g["shots"].transform("sum") - tm["shots"]
    tm["xga"] = g["xg"].transform("sum") - tm["xg"]
    tm["xg_share"] = 100 * tm["xg"] / (tm["xg"] + tm["xga"])
    return tm


def season_table(mt: pd.DataFrame) -> pd.DataFrame:
    agg = mt.groupby("team").agg(
        matches=("game_id", "size"), points=("points", "sum"), gf=("gf", "sum"), ga=("ga", "sum"),
        xg=("xg", "sum"), xga=("xga", "sum"), shots=("shots", "sum"), shots_against=("shots_against", "sum"),
        **{k: (k, "mean") for k in _m(mt)},
    )
    agg["gd"] = agg["gf"] - agg["ga"]
    agg["xgd"] = agg["xg"] - agg["xga"]
    return agg.sort_values("points", ascending=False)


def split_half_reliability(mt: pd.DataFrame) -> pd.Series:
    """Correlación entre jornadas impares y pares (20 equipos). Mide estabilidad de la métrica."""
    ms = _m(mt)
    odd = mt[mt["matchday"] % 2 == 1].groupby("team")[ms].mean()
    even = mt[mt["matchday"] % 2 == 0].groupby("team")[ms].mean()
    return pd.Series({k: odd[k].corr(even[k]) for k in ms}, name="fiabilidad")


def predictive_validity(mt: pd.DataFrame, split: int = 19) -> pd.DataFrame:
    """¿La métrica en la 1ª vuelta predice puntos, diferencia de goles y % de xG en la 2ª?"""
    ms = _m(mt)
    a = mt[mt["matchday"] <= split].groupby("team")[ms].mean()
    b = mt[mt["matchday"] > split].groupby("team").agg(ppg=("points", "mean"), gf=("gf", "sum"), ga=("ga", "sum"),
                                                        xg=("xg", "sum"), xga=("xga", "sum"))
    b["gd"] = b["gf"] - b["ga"]
    b["xg_share"] = b["xg"] / (b["xg"] + b["xga"])
    return pd.DataFrame({k: {"pred_puntos": a[k].corr(b["ppg"]), "pred_dif_goles": a[k].corr(b["gd"]),
                             "pred_pct_xg": a[k].corr(b["xg_share"])} for k in ms}).T


def win_rate_when_higher(mt: pd.DataFrame) -> pd.Series:
    """% de victorias del equipo que supera al rival en cada métrica dentro del partido."""
    ms = _m(mt)
    opp = mt[["game_id", "team_id", *ms]].rename(columns={k: k + "_rival" for k in ms + ["team_id"]})
    x = mt.merge(opp, on="game_id")
    x = x[x["team_id"] != x["team_id_rival"]]
    return pd.Series({k: 100 * (x.loc[x[k] > x[k + "_rival"], "points"] == 3).mean() for k in ms},
                     name="pct_victorias_si_mayor")


def summary(mt: pd.DataFrame) -> pd.DataFrame:
    ms = _m(mt)
    st = season_table(mt)
    out = pd.DataFrame({
        "r_puntos": st[ms].corrwith(st["points"]),
        "r_dif_goles": st[ms].corrwith(st["gd"]),
        "r_dif_xg": st[ms].corrwith(st["xgd"]),
        "r_posesion": st[ms].corrwith(st["possession_pct"]),
        "r_field_tilt": st[ms].corrwith(st["field_tilt"]),
        "fiabilidad": split_half_reliability(mt),
    })
    return out.join(predictive_validity(mt)).join(win_rate_when_higher(mt))
