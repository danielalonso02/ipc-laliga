"""Genera web/data.json para la app interactiva de la posesión de valor.

Solo exporta datos agregados (por equipo, partido y tramo), nunca eventos sueltos.

Uso:
    python scripts/build_web_data.py --eventos RUTA/eventos --xg RUTA/xg --out web/data.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posesion_valor import evaluate, metric, eventos, possession  # noqa: E402
from posesion_valor.metric import TYPES  # noqa: E402

XB, YB = 6, 4  # rejilla del mapa de campo (6 franjas a lo largo, 4 a lo ancho)
BLOCK_MIN = 15


def r(x, n=1):
    return None if x is None or pd.isna(x) else round(float(x), n)


def zones(d: pd.DataFrame) -> list:
    """[xb, yb, % del tiempo con balón, % del valor, tipo dominante] por celda."""
    tot_t, tot_v = d["dt"].sum(), (d["w"] * d["dt"]).clip(lower=0).sum()
    out = []
    for (xb, yb), z in d.groupby(["xb", "yb"]):
        ts = z.groupby("tipo", observed=False)["dt"].sum()
        v = (z["w"] * z["dt"]).sum()
        out.append([int(xb), int(yb), r(100 * z["dt"].sum() / tot_t, 2), r(100 * max(v, 0) / tot_v, 2),
                    TYPES.index(ts.idxmax())])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eventos", required=True, type=Path)
    ap.add_argument("--xg", required=True, type=Path)
    ap.add_argument("--summary", type=Path, default=Path("outputs/resumen.json"),
                    help="resumen.json del pipeline (para los números de tracking)")
    ap.add_argument("--out", default=Path("web/data.json"), type=Path)
    a = ap.parse_args()

    matches, events = eventos.read_season(a.eventos)
    xg = eventos.read_xg_season(a.xg)
    events = events.merge(xg[["game_id", "event_id", "xg"]], on=["game_id", "event_id"], how="left")
    seg = possession.build_segments(events)
    seg = metric.add_features(seg[seg["live"]].copy())
    w = metric.learned_weights(seg)
    ci = metric.weights_bootstrap(seg)
    seg["w"] = seg["tipo"].astype(str).map(w).astype(float)
    tm = metric.team_match_table(seg, w)
    mt = evaluate.match_level(tm, matches, events)
    summ = evaluate.summary(mt)

    # --- Línea temporal: posesión de valor por tramos de 15 min (reparto del valor entre los dos equipos) ---
    mins = np.where(seg["period"] == 1, seg["t"] / 60, 45 + seg["t"] / 60)
    seg["block"] = np.clip(mins // BLOCK_MIN, 0, 90 // BLOCK_MIN - 1).astype(int)
    blk = (seg.assign(v=seg["w"] * seg["dt"]).groupby(["game_id", "poss_team", "block"])[["v", "dt"]].sum())

    # --- Mapa de campo ---
    seg["xb"] = np.clip((seg["bx"] / 105 * XB).astype(int), 0, XB - 1)
    seg["yb"] = np.clip((seg["by"] / 68 * YB).astype(int), 0, YB - 1)
    names = mt.drop_duplicates("team_id").set_index("team_id")["team"]
    seg["team"] = seg["poss_team"].map(names)

    # --- Equipos ---
    st = evaluate.season_table(mt).join(mt.groupby("team")[TYPES].mean())
    teams = []
    for name, s in st.iterrows():
        g = mt[mt["team"] == name].sort_values("matchday")
        res = np.select([g["gf"] > g["ga"], g["gf"] == g["ga"]], ["V", "E"], "D")
        teams.append({
            "name": name, "pts": int(s.points), "gf": int(s.gf), "ga": int(s.ga),
            "xg": r(s.xg), "xga": r(s.xga), "poss": r(s.possession_pct), "ft": r(s.field_tilt),
            "pv": r(s.pvalor), "pv0": r(s.pvalor_pesos_fijos), "q": r(s.pvalor_calidad), "xgs": r(s.xg_share),
            "sh": [r(100 * s[t]) for t in TYPES],
            "md": [[int(x.matchday), r(x.pvalor), r(x.possession_pct), r(x.xg_share), int(x.game_id), rr]
                   for x, rr in zip(g.itertuples(), res)],
            "zones": zones(seg[seg["team"] == name]),
        })

    # --- Partidos ---
    mrows = []
    m = matches.set_index("game_id")
    for gid, g in mt.groupby("game_id"):
        h, aw = g[g["home"]].iloc[0], g[~g["home"]].iloc[0]
        tl = []
        for b in range(90 // BLOCK_MIN):
            vh = blk["v"].get((gid, h.team_id, b), 0.0)
            va = blk["v"].get((gid, aw.team_id, b), 0.0)
            secs = blk["dt"].get((gid, h.team_id, b), 0.0) + blk["dt"].get((gid, aw.team_id, b), 0.0)
            tl.append(r(100 * vh / (vh + va)) if secs > 120 and vh + va > 0 else None)

        def side(x):
            return {"pv": r(x.pvalor), "poss": r(x.possession_pct), "ft": r(x.field_tilt), "xg": r(x.xg, 2),
                    "shots": int(x.shots), "sh": [r(100 * x[t]) for t in TYPES]}
        mrows.append({"id": int(gid), "md": int(h.matchday), "date": str(m.loc[gid, "date"])[:10],
                      "home": h.team, "away": aw.team, "hs": int(h.gf), "as": int(aw.gf),
                      "h": side(h), "a": side(aw), "tl": tl})
    mrows.sort(key=lambda x: (x["md"], x["date"]))

    # --- Diagnóstico ---
    by_type = seg.groupby("tipo", observed=True).apply(lambda d: pd.Series({
        "time": 100 * d["dt"].sum() / seg["dt"].sum(),
        "xg_for": 100 * np.average(d["xg_for_next"], weights=d["dt"]),
        "xg_against": 100 * np.average(d["xg_against_next"], weights=d["dt"]),
        "loss": 100 * np.average(d["lost_next"], weights=d["dt"])}))
    trk = {}
    if a.summary.exists():
        trk = json.loads(a.summary.read_text()).get("tracking_metrica", {})
    keys = ["possession_pct", "field_tilt", "pvalor_pesos_fijos", "pvalor", "pvalor_continuo", "pvalor_calidad", "xg_share"]
    cols = ["r_puntos", "r_dif_xg", "fiabilidad", "pred_puntos", "pred_pct_xg", "r_field_tilt"]
    diag = {
        "weights": w, "weights_ci": {t: [r(ci.loc[t, "p05"]), r(ci.loc[t, "p95"])] for t in TYPES},
        "weights_orig": metric.WEIGHTS_ORIGINAL,
        "by_type": {t: {k: r(v[k], 2) for k in by_type.columns} for t, v in by_type.iterrows()},
        "metrics": {k: {"label": evaluate.LABELS[k], **{c: r(summ.loc[k, c], 2) for c in cols}} for k in keys
                    if k in summ.index},
        "tracking": {k: r(100 * v) for k, v in trk.items()},
    }
    data = {"types": TYPES, "grid": [XB, YB], "block_min": BLOCK_MIN, "teams": teams, "matches": mrows,
            "league_zones": zones(seg), "diag": diag,
            "source": "Eventos y xG · LaLiga 2025/26 · 380 partidos"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{a.out} ({a.out.stat().st_size / 1024:.0f} KB)")
    print(json.dumps(diag, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
