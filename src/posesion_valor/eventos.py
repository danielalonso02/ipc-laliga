"""Lectura de ficheros XML de eventos a pandas.

Coordenadas: 0-100 en ambos ejes, normalizadas para que el equipo que
realiza la acción ataque siempre de izquierda a derecha (x=100 es la portería
rival). Las convertimos a metros (105 x 68) para trabajar en unidades físicas.
"""
from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

# Tipos de evento relevantes (type_id)
PASS, OFFSIDE_PASS, TAKE_ON, FOUL, OUT, CORNER_AWARDED = 1, 2, 3, 4, 5, 6
TACKLE, INTERCEPTION, SAVE, CLAIM, CLEARANCE = 7, 8, 10, 11, 12
MISS, POST, ATTEMPT_SAVED, GOAL = 13, 14, 15, 16
AERIAL, CHALLENGE, RECOVERY, DISPOSSESSED, ERROR = 44, 45, 49, 50, 51
KEEPER_PICKUP, BALL_TOUCH, BLOCKED_PASS = 52, 61, 74

SHOT_TYPES = {MISS, POST, ATTEMPT_SAVED, GOAL}
# Acciones con las que un equipo demuestra control del balón
CONTROL_TYPES = {PASS, OFFSIDE_PASS, TAKE_ON, *SHOT_TYPES, RECOVERY, KEEPER_PICKUP, CLAIM}
# Acciones defensivas del equipo SIN balón (sirven para inferir su bloque)
DEFENSIVE_TYPES = {TACKLE, INTERCEPTION, CLEARANCE, CHALLENGE, BLOCKED_PASS, RECOVERY, FOUL, AERIAL}

# Qualifiers útiles
Q_PASS_END_X, Q_PASS_END_Y = 140, 141
Q_PENALTY = 9
Q_SET_PIECE = {5, 6, 107, 124, 9}  # falta, córner, saque de banda, saque de puerta, penalti
Q_OWN_GOAL = 28


def _open(path: Path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def read_events_file(path: str | Path) -> tuple[dict, pd.DataFrame]:
    """Devuelve (metadatos del partido, DataFrame de eventos)."""
    path = Path(path)
    with _open(path) as fh:
        root = ET.parse(fh).getroot()
    game = root.find("Game")
    meta = {
        "game_id": int(game.get("id")),
        "date": game.get("game_date"),
        "matchday": int(game.get("matchday", 0) or 0),
        "home_team_id": int(game.get("home_team_id")),
        "away_team_id": int(game.get("away_team_id")),
        "home_team": game.get("home_team_name"),
        "away_team": game.get("away_team_name"),
        "home_score": int(game.get("home_score")),
        "away_score": int(game.get("away_score")),
    }

    rows = []
    for ev in game.iter("Event"):
        period = int(ev.get("period_id"))
        if period not in (1, 2):  # descartamos prepartido, prórroga, penaltis
            continue
        quals = {int(q.get("qualifier_id")): q.get("value") for q in ev.iter("Q")}
        rows.append(
            {
                "event_id": int(ev.get("id")),
                "type_id": int(ev.get("type_id")),
                "period": period,
                "minute": int(ev.get("min")),
                "second": int(ev.get("sec")),
                "timestamp": ev.get("timestamp"),
                "team_id": int(ev.get("team_id")),
                "player_id": ev.get("player_id"),
                "outcome": int(ev.get("outcome", 0)),
                "x": float(ev.get("x", 0.0)),
                "y": float(ev.get("y", 0.0)),
                "end_x": float(quals[Q_PASS_END_X]) if Q_PASS_END_X in quals else None,
                "end_y": float(quals[Q_PASS_END_Y]) if Q_PASS_END_Y in quals else None,
                "set_piece": any(q in quals for q in Q_SET_PIECE),
                "penalty": Q_PENALTY in quals,
                "own_goal": Q_OWN_GOAL in quals,
            }
        )

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["period", "timestamp", "event_id"]).reset_index(drop=True)
    # Segundos desde el inicio de cada parte (más preciso que min/sec)
    start = df.groupby("period")["timestamp"].transform("min")
    df["t"] = (df["timestamp"] - start).dt.total_seconds()
    # A metros
    for c, scale in (("x", PITCH_LENGTH), ("end_x", PITCH_LENGTH), ("y", PITCH_WIDTH), ("end_y", PITCH_WIDTH)):
        df[c] = df[c] * scale / 100.0
    df.insert(0, "game_id", meta["game_id"])
    return meta, df


def read_season(folder: str | Path, pattern: str = "*-23-2025-*") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lee todos los ficheros de eventos de una carpeta. Si existe .xml y .xml.gz del mismo partido, usa uno."""
    folder = Path(folder)
    files = {}
    for p in sorted(folder.glob(pattern)):
        game = p.name.split("-")[3]
        files.setdefault(game, p)
    metas, events = [], []
    for p in files.values():
        m, e = read_events_file(p)
        metas.append(m)
        events.append(e)
    return pd.DataFrame(metas), pd.concat(events, ignore_index=True)


# ---------------------------------------------------------------------------
# Expected goals por disparo
# ---------------------------------------------------------------------------
Q_XG, Q_XGOT = 321, 322


def read_xg_file(path: str | Path) -> pd.DataFrame:
    """xG por disparo. Se une a los eventos por (game_id, event_id), donde event_id es el id global."""
    path = Path(path)
    with _open(path) as fh:
        root = ET.parse(fh).getroot()
    game = root.find("Game")
    gid = int(game.get("id"))
    rows = []
    for e in game.iter("Event"):
        q = {int(x.get("qualifier_id")): x.get("value") for x in e.findall("Q")}
        if Q_XG not in q:
            continue
        rows.append({
            "game_id": gid,
            "event_id": int(e.get("id")),
            "team_id": int(e.get("team_id")),
            "type_id": int(e.get("type_id")),
            "period": int(e.get("period_id")),
            "xg": float(q[Q_XG]),
            "penalty": Q_PENALTY in q,
        })
    return pd.DataFrame(rows)


def read_xg_season(folder: str | Path, pattern: str = "*-23-2025-*") -> pd.DataFrame:
    files = {}
    for p in sorted(Path(folder).glob(pattern)):
        gid = p.name.split("-")[3]
        if gid not in files or p.suffix == ".gz":
            files[gid] = p
    return pd.concat([read_xg_file(p) for p in files.values()], ignore_index=True)
