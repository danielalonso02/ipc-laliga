"""Pipeline completo de la posesión de valor.

Uso:
    python scripts/run_pipeline.py --eventos RUTA/eventos --xg RUTA/xg \
        --metrica RUTA/sample-data/data --out outputs

Genera tablas agregadas (CSV) y figuras (PNG) en --out. No escribe datos brutos.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posesion_valor import evaluate, metric, metrica, eventos, possession, viz  # noqa: E402


def tracking_validation(metrica_dir: Path) -> tuple[pd.DataFrame, dict]:
    """¿Cuánto del bloque rival (tracking) explican la zona del balón y el proxy de eventos?"""
    v = pd.concat([metrica.build_validation_table(metrica_dir, g) for g in (1, 2)]).dropna()
    res = {}
    for name, feats in {"balon": ["ball_x", "ball_y"], "balon+proxy": ["ball_x", "ball_y", "proxy_def_height"]}.items():
        for tgt in ("block_height", "nearest_defender"):
            scores = []
            for tr, te in ((1, 2), (2, 1)):
                a, b = v[v.game == tr], v[v.game == te]
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0)
                m.fit(a[feats], a[tgt])
                scores.append(r2_score(b[tgt], m.predict(b[feats])))
            res[f"r2_{tgt}_{name}"] = float(np.mean(scores))
    return v, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eventos", required=True, type=Path)
    ap.add_argument("--xg", required=True, type=Path)
    ap.add_argument("--metrica", required=True, type=Path)
    ap.add_argument("--out", default=Path("outputs"), type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("1/5 Leyendo eventos y xG...")
    matches, events = eventos.read_season(args.eventos)
    xg = eventos.read_xg_season(args.xg)
    events = events.merge(xg[["game_id", "event_id", "xg"]], on=["game_id", "event_id"], how="left")
    print(f"    {len(matches)} partidos, {len(events):,} eventos, {len(xg):,} tiros con xG")

    print("2/5 Segmentos de posesión y tipos de posesión...")
    seg = possession.build_segments(events)
    seg = metric.add_features(seg[seg["live"]].copy())

    print("3/5 Pesos aprendidos con xG...")
    w = metric.learned_weights(seg)
    ci = metric.weights_bootstrap(seg)
    seg["xg_model"] = metric.fit_xg_model(seg)
    y = seg["xg_for_next"]
    r2 = 1 - ((y - seg["xg_model"]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    tm = metric.team_match_table(seg, w)

    print("4/5 Validación...")
    mt = evaluate.match_level(tm, matches, events)
    season = evaluate.season_table(mt).join(mt.groupby("team")[metric.TYPES].mean())
    summ = evaluate.summary(mt)
    v, trk = tracking_validation(args.metrica)

    season.round(4).to_csv(args.out / "temporada_equipos.csv")
    mt.drop(columns=["value", "value_orig", "value_cont", "ft_secs"]).round(4).to_csv(
        args.out / "partidos_equipos.csv", index=False)
    summ.round(3).to_csv(args.out / "validacion.csv")
    share = seg.groupby("tipo", observed=True)["dt"].sum() / seg["dt"].sum()
    report = {"partidos": int(len(matches)), "tiros_con_xg": int(len(xg)),
              "pesos_aprendidos": w, "pesos_ic90": ci.round(1).to_dict(orient="index"),
              "pesos_originales": metric.WEIGHTS_ORIGINAL, "r2_modelo_xg_continuo": round(float(r2), 3),
              "reparto_liga": share.round(3).to_dict(), "tracking_metrica": {k: round(x, 3) for k, x in trk.items()}}
    (args.out / "resumen.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print("5/5 Figuras...")
    viz.hero(season, str(args.out / "posesion_valor_laliga_2025_26.png"))
    viz.validation(summ, str(args.out / "validacion_metricas.png"))
    viz.weights(w, metric.WEIGHTS_ORIGINAL, str(args.out / "pesos_tipos.png"))
    viz.tracking_check(v, trk["r2_block_height_balon"],
                       trk["r2_block_height_balon+proxy"] - trk["r2_block_height_balon"],
                       str(args.out / "tracking_bloque_rival.png"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
