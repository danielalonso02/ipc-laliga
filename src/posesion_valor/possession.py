"""De eventos a segmentos de posesión con tiempo de balón en juego.

Cada evento abre un segmento que dura hasta el siguiente evento. El segmento se
asigna al equipo que tiene la posesión en ese momento y solo cuenta si el balón
está en juego (no tras un fuera, una falta o un gol) y dura <= MAX_GAP segundos.
Así medimos posesión por TIEMPO, como plantea la posesión de valor, y no por número de pases.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import eventos as o

L, W = o.PITCH_LENGTH, o.PITCH_WIDTH
MAX_GAP = 10.0          # s; huecos mayores se consideran balón parado / datos ausentes
HORIZON = 10.0          # s; ventana para medir progresión y "amenaza" futura
TRANSITION_WINDOW = 8.0  # s desde que se recupera el balón en juego

# Eventos tras los que el balón queda parado
DEAD_AFTER = {o.OUT, o.FOUL, o.CORNER_AWARDED, o.GOAL, o.OFFSIDE_PASS, 17, 55, 18, 19, 27, 28, 32, 30}
# Eventos sin significado espacial para la posesión
IGNORE = {43, 34, 18, 19, 17, 30, 32, 37, 40, 24, 25, 27, 28, 57, 58, 59, 65, 68, 70, 71, 79, 83}


def _possession_team(ev: pd.DataFrame) -> pd.Series:
    """Equipo con posesión = equipo de la última acción de control."""
    ctrl = ev["type_id"].isin(o.CONTROL_TYPES) | ((ev["type_id"] == o.INTERCEPTION) & (ev["outcome"] == 1))
    team = ev["team_id"].where(ctrl)
    return team.groupby([ev["game_id"], ev["period"]]).ffill()


def build_segments(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev[~ev["type_id"].isin(IGNORE)].copy()
    ev = ev.sort_values(["game_id", "period", "t", "event_id"]).reset_index(drop=True)
    ev["poss_team"] = _possession_team(ev)
    ev = ev.dropna(subset=["poss_team"])
    ev["poss_team"] = ev["poss_team"].astype(int)

    # Coordenadas en la dirección de ataque del equipo con posesión
    flip = ev["team_id"] != ev["poss_team"]
    ev["bx"] = np.where(flip, L - ev["x"], ev["x"])
    ev["by"] = np.where(flip, W - ev["y"], ev["y"])

    g = ev.groupby(["game_id", "period"])
    ev["dt"] = g["t"].shift(-1) - ev["t"]
    ev["live"] = (~ev["type_id"].isin(DEAD_AFTER)) & (ev["dt"] > 0) & (ev["dt"] <= MAX_GAP)

    # Identificador de posesión: cambia cuando cambia el equipo
    new_poss = (ev["poss_team"] != g["poss_team"].shift()) | (ev["period"] != g["period"].shift())
    ev["poss_id"] = new_poss.cumsum()
    pg = ev.groupby("poss_id")
    ev["poss_start_t"] = pg["t"].transform("min")
    ev["t_in_poss"] = ev["t"] - ev["poss_start_t"]
    first = pg.head(1).set_index("poss_id")
    # ¿La posesión nace de una recuperación en juego (transición) o de balón parado?
    open_play_start = (~first["set_piece"]) & first["type_id"].isin(
        [o.RECOVERY, o.INTERCEPTION, o.TACKLE, o.KEEPER_PICKUP, o.CLAIM, o.PASS, o.TAKE_ON, o.BALL_TOUCH])
    ev["poss_open_play"] = ev["poss_id"].map(open_play_start)
    ev["poss_start_x"] = ev["poss_id"].map(first["bx"])

    ev = _future_features(ev)
    return ev


def _future_features(ev: pd.DataFrame) -> pd.DataFrame:
    """Mira HORIZON segundos hacia delante dentro del mismo partido/parte."""
    n = len(ev)
    t = ev["t"].to_numpy()
    key = (ev["game_id"].astype(np.int64) * 10 + ev["period"]).to_numpy()
    poss = ev["poss_id"].to_numpy()
    team = ev["poss_team"].to_numpy()
    bx = ev["bx"].to_numpy()
    is_shot = ev["type_id"].isin(o.SHOT_TYPES).to_numpy() & ~ev["penalty"].to_numpy()
    shooter = ev["team_id"].to_numpy()
    is_goal = (ev["type_id"] == o.GOAL).to_numpy() & ~ev["penalty"].to_numpy() & ~ev["own_goal"].to_numpy()
    # xG si se ha unido a los eventos; sin penaltis
    xg = ev["xg"].fillna(0).to_numpy() * is_shot if "xg" in ev else np.zeros(n)

    max_adv = np.zeros(n)
    lost = np.zeros(n, bool)
    shot_next = np.zeros(n, bool)
    goal_next = np.zeros(n, bool)
    xg_for = np.zeros(n)
    xg_against = np.zeros(n)
    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j + 1 < n and key[j + 1] == key[i] and t[j + 1] - t[i] <= HORIZON:
            j += 1
        sl = slice(i, j + 1)
        same = poss[sl] == poss[i]
        max_adv[i] = (bx[sl][same].max() - bx[i]) if same.any() else 0.0
        lost[i] = (~same).any() and not (is_shot[sl] & (shooter[sl] == team[i])).any()
        shot_next[i] = (is_shot[sl] & (shooter[sl] == team[i])).any()
        goal_next[i] = (is_goal[sl] & (shooter[sl] == team[i])).any()
        mine = shooter[sl] == team[i]
        xg_for[i] = xg[sl][mine].sum()
        xg_against[i] = xg[sl][~mine].sum()
    ev["progress_next"] = max_adv
    ev["lost_next"] = lost
    ev["shot_next"] = shot_next
    ev["goal_next"] = goal_next
    ev["xg_for_next"] = xg_for
    ev["xg_against_next"] = xg_against
    return ev
