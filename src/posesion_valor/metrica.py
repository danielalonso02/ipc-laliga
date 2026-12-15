"""Tracking abierto de Metrica Sports (sample-data, partidos 1 y 2).

Lo usamos para una sola cosa: comprobar si lo que inferimos del rival a partir
de EVENTOS (que es lo que tenemos) se parece a lo que hace de verdad
según el TRACKING. Todas las distancias en metros y en la dirección de ataque
del equipo con balón (x = 105 es la portería rival).

Repositorio: https://github.com/metrica-sports/sample-data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

L, W = 105.0, 68.0


def _read_tracking(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, skiprows=2)
    cols = list(raw.columns)
    new = []
    for i, c in enumerate(cols):
        if c.startswith("Player") or c == "Ball":
            new.append(f"{c}_x")
        elif c.startswith("Unnamed"):
            new.append(new[-1][:-2] + "_y")
        else:
            new.append(c)
    raw.columns = new
    raw = raw.rename(columns={"Period": "period", "Frame": "frame", "Time [s]": "time"})
    return raw.set_index("frame")


def load_game(folder: str | Path, game: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = Path(folder) / f"Sample_Game_{game}"
    home = _read_tracking(folder / f"Sample_Game_{game}_RawTrackingData_Home_Team.csv")
    away = _read_tracking(folder / f"Sample_Game_{game}_RawTrackingData_Away_Team.csv")
    ev = pd.read_csv(folder / f"Sample_Game_{game}_RawEventsData.csv")
    ev.columns = ["team", "type", "subtype", "period", "start_frame", "start_time", "end_frame",
                  "end_time", "from", "to", "x", "y", "end_x", "end_y"]
    return home, away, ev


def _xy(df: pd.DataFrame, frame: int) -> np.ndarray:
    """Posiciones (n, 2) en metros de los jugadores presentes en un frame (coords absolutas)."""
    row = df.loc[frame]
    xs = row[[c for c in df.columns if c.startswith("Player") and c.endswith("_x")]].to_numpy(float)
    ys = row[[c for c in df.columns if c.startswith("Player") and c.endswith("_y")]].to_numpy(float)
    m = ~np.isnan(xs)
    return np.c_[xs[m] * L, ys[m] * W]


def _home_attacks_right(home: pd.DataFrame, period: int) -> bool:
    first = home[home["period"] == period].index[0]
    return _xy(home, first)[:, 0].mean() < L / 2


def build_validation_table(folder: str | Path, game: int) -> pd.DataFrame:
    """Una fila por acción con balón: zona del balón, proxy por eventos y verdad por tracking."""
    home, away, ev = load_game(folder, game)
    right = {p: _home_attacks_right(home, p) for p in (1, 2)}

    ev = ev.copy()
    # Dirección de ataque del equipo de cada evento -> pasamos todo a "ataca a la derecha"
    flip = ev.apply(lambda r: (r.team == "Home") != right[r.period], axis=1)
    for c, size in (("x", L), ("end_x", L), ("y", W), ("end_y", W)):
        ev[c] = ev[c] * size
        ev.loc[flip, c] = (L if "x" in c else W) - ev.loc[flip, c]

    # Acciones defensivas "de bloque" del equipo sin balón: recuperaciones y duelos ganados.
    # Tras normalizar, x de una acción del defensor = metros desde SU portería (altura del bloque).
    is_def = (ev["type"] == "RECOVERY") | ((ev["type"] == "CHALLENGE") & ev["subtype"].fillna("").str.contains("WON"))
    defs = ev[is_def][["team", "period", "start_time", "x"]].rename(columns={"x": "def_x"})

    on_ball = ev[ev["type"].isin(["PASS", "SHOT"]) | (ev["type"] == "RECOVERY")].copy()
    rows = []
    for _, r in on_ball.iterrows():
        frame = int(r.start_frame)
        if frame not in home.index or np.isnan(r.x):
            continue
        att, dfn = (home, away) if r.team == "Home" else (away, home)
        d_xy = _xy(dfn, frame)
        if len(d_xy) < 10:
            continue
        # Pasamos defensores a la dirección del atacante
        att_right = right[r.period] if r.team == "Home" else not right[r.period]
        if not att_right:
            d_xy = np.c_[L - d_xy[:, 0], W - d_xy[:, 1]]
        # Quitamos al portero (el más cercano a su portería, x máxima en coords del atacante)
        gk = np.argmax(d_xy[:, 0])
        outfield = np.delete(d_xy, gk, axis=0)
        depth_from_own_goal = L - outfield[:, 0]  # metros desde la portería del defensor
        ball = np.array([r.x, r.y])
        dist = np.linalg.norm(outfield - ball, axis=1)

        rival = "Away" if r.team == "Home" else "Home"
        w = defs[(defs.team == rival) & (defs.period == r.period) & (defs.start_time.sub(r.start_time).abs() <= 150)]
        rows.append(
            {
                "game": game,
                "period": r.period,
                "time": r.start_time,
                "team": r.team,
                "ball_x": r.x,
                "ball_y": r.y,
                # Verdad (tracking)
                "block_height": depth_from_own_goal.mean(),
                "def_line_height": np.sort(depth_from_own_goal)[:4].mean(),
                "nearest_defender": dist.min(),
                "defenders_within_10m": int((dist < 10).sum()),
                # Proxy (eventos) en ventana de +-150 s
                "proxy_def_height": w["def_x"].median() if len(w) >= 3 else np.nan,
                "proxy_n": len(w),
            }
        )
    return pd.DataFrame(rows)
