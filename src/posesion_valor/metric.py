"""Tipos de posesión, pesos aprendidos con xG y cálculo del índice.

Idea: cada segundo con balón vale lo que, de media, acaba produciendo en los
10 s siguientes en xG a favor MENOS xG en contra. Ese valor medio
por tipo de posesión es el peso del tipo (Amenaza = 100). Así un tipo puede
tener peso negativo si, de media, regala más de lo que genera.

Posesión de valor de un equipo en un partido = % del "valor de posesión" del partido que es
suyo: 100 · V_equipo / (V_equipo + V_rival), con V = Σ peso_tipo · segundos.
50 = igualdad. Es un reparto de la posesión ponderado por contexto, no un %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .possession import TRANSITION_WINDOW

TYPES = ["Defensiva", "Gestión", "Construcción", "Territorial", "Amenaza"]
# Pesos de la propuesta inicial, solo para comparar
WEIGHTS_ORIGINAL = {"Defensiva": 0, "Gestión": 20, "Construcción": 40, "Territorial": 70, "Amenaza": 100}

FEATURES = ["bx", "by_c", "log_t_in_poss", "transition", "poss_start_x"]


def classify(seg: pd.DataFrame) -> pd.Series:
    """Tipo de posesión de cada segmento.

    Amenaza y Territorial dependen de dónde está el balón. Defensiva y
    Construcción, de lo que pasa en los 10 s siguientes: con eventos no se puede
    medir la presión real del rival (lo comprobamos con tracking de Metrica),
    así que 'Defensiva' se define por su consecuencia: balón en campo propio que
    el equipo pierde en <= 10 s sin haber progresado.
    """
    by_c = (seg["by"] - 34).abs()
    amenaza = (seg["bx"] >= 80) & (by_c <= 20.16)
    rival_half = seg["bx"] >= 52.5
    forced = seg["lost_next"] & (seg["progress_next"] < 10)
    builds = seg["progress_next"] >= 10
    out = np.select(
        [amenaza, rival_half, forced, builds],
        ["Amenaza", "Territorial", "Defensiva", "Construcción"],
        default="Gestión",
    )
    return pd.Series(pd.Categorical(out, categories=TYPES), index=seg.index)


def add_features(seg: pd.DataFrame) -> pd.DataFrame:
    seg = seg.copy()
    seg["by_c"] = (seg["by"] - 34).abs()
    seg["log_t_in_poss"] = np.log1p(seg["t_in_poss"])
    seg["transition"] = (seg["poss_open_play"].fillna(False) & (seg["t_in_poss"] <= TRANSITION_WINDOW)).astype(int)
    seg["tipo"] = classify(seg)
    seg["net_xg_next"] = seg["xg_for_next"] - seg["xg_against_next"]
    return seg


def learned_weights(seg: pd.DataFrame) -> dict:
    """Peso de cada tipo = xG neto medio en los 10 s siguientes (ponderado por tiempo), Amenaza = 100."""
    w = seg.groupby("tipo", observed=True).apply(lambda d: np.average(d["net_xg_next"], weights=d["dt"]))
    return (100 * w / w["Amenaza"]).round(1).to_dict()


def weights_bootstrap(seg: pd.DataFrame, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Intervalo del 90 % de los pesos remuestreando partidos completos."""
    agg = (seg.assign(v=seg["net_xg_next"] * seg["dt"])
              .groupby(["game_id", "tipo"], observed=True)[["v", "dt"]].sum())
    games = seg["game_id"].unique()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = agg.loc[rng.choice(games, len(games))].groupby("tipo").sum()
        r = a["v"] / a["dt"]
        out.append(100 * r / r["Amenaza"])
    return pd.DataFrame(out).quantile([0.05, 0.95]).T.rename(columns={0.05: "p05", 0.95: "p95"})


def fit_xg_model(seg: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> pd.Series:
    """Versión continua: xG esperado en los 10 s siguientes según el estado, out-of-fold por partido."""
    X, y, groups = seg[FEATURES].to_numpy(), seg["xg_for_next"].to_numpy(), seg["game_id"].to_numpy()
    oof = np.zeros(len(seg))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05,
                                          min_samples_leaf=200, random_state=seed)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return pd.Series(oof, index=seg.index, name="xg_model")


def team_match_table(seg: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Reparto del tiempo por tipo e índices por equipo y partido."""
    key = [seg["game_id"], seg["poss_team"]]
    share = (seg.pivot_table(index=["game_id", "poss_team"], columns="tipo", values="dt",
                             aggfunc="sum", observed=False).fillna(0))
    share.columns = share.columns.astype(str)
    secs = share.sum(axis=1)
    out = share.div(secs, axis=0)
    out["poss_seconds"] = secs
    w = seg["tipo"].astype(str).map(weights).astype(float)
    out["value"] = (w * seg["dt"]).groupby(key).sum()
    w0 = seg["tipo"].astype(str).map(WEIGHTS_ORIGINAL).astype(float)
    out["value_orig"] = (w0 * seg["dt"]).groupby(key).sum()
    if "xg_model" in seg:
        out["value_cont"] = (seg["xg_model"] * seg["dt"]).groupby(key).sum()
    out["ft_secs"] = seg["dt"].where(seg["bx"] >= 70, 0).groupby(key).sum()
    out = out.reset_index().rename(columns={"poss_team": "team_id"})

    g = out.groupby("game_id")
    for col, src in [("possession_pct", "poss_seconds"), ("field_tilt", "ft_secs"), ("pvalor", "value"),
                     ("pvalor_pesos_fijos", "value_orig"), ("pvalor_continuo", "value_cont")]:
        if src in out:
            out[col] = 100 * out[src] / g[src].transform("sum")
    # Calidad: valor por segundo de posesión, independiente de cuánto tiempo tengas el balón
    out["pvalor_calidad"] = out["value"] / out["poss_seconds"]
    return out
