"""Figuras del proyecto (matplotlib). Paleta ordinal azul validada (claro -> oscuro = menos -> más valor)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import LABELS
from .metric import TYPES

ORDINAL = dict(zip(TYPES, ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]))
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ACCENT = "#f47230"  # segunda serie (posesión de valor)
SOURCE = "Datos: eventos y xG, LaLiga 2025/26, 380 partidos · Análisis: Daniel Alonso Curiel"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def _clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def hero(season: pd.DataFrame, path: str) -> None:
    """Izquierda: en qué se va el tiempo con balón. Derecha: posesión clásica vs posesión de valor."""
    d = season.sort_values("pvalor")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 10), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.05})
    y = np.arange(len(d))
    left = np.zeros(len(d))
    for t in TYPES:
        v = 100 * d[t].to_numpy()
        a1.barh(y, v, left=left, color=ORDINAL[t], height=0.72, edgecolor=SURFACE, linewidth=2, label=t)
        left += v
    a1.set_yticks(y, d.index)
    a1.set_xlim(0, 100)
    a1.set_xlabel("% del tiempo con balón en juego")
    a1.xaxis.grid(True, color=GRID, lw=0.8)
    a1.set_axisbelow(True)
    _clean(a1)
    a1.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1.2,
              columnspacing=1.2, fontsize=10.5)
    a1.set_title("Qué hace cada equipo con el balón", loc="left", fontsize=13, pad=30, color=TEXT)

    for yi, (_, r) in zip(y, d.iterrows()):
        a2.plot([r.possession_pct, r.pvalor], [yi, yi], color=GRID, lw=2, zorder=1)
    a2.scatter(d["possession_pct"], y, s=70, color="#9c9c9c", zorder=2, label="Posesión clásica",
               edgecolor=SURFACE, linewidth=2)
    a2.scatter(d["pvalor"], y, s=70, color=ACCENT, zorder=3, label="Posesión de valor",
               edgecolor=SURFACE, linewidth=2)
    a2.axvline(50, color=TEXT_2, lw=0.8, ls=(0, (3, 3)))
    a2.set_yticks(y, [""] * len(y))
    lo, hi = min(d["possession_pct"].min(), d["pvalor"].min()), max(d["possession_pct"].max(), d["pvalor"].max())
    a2.set_xlim(np.floor(lo / 5) * 5 - 1, np.ceil(hi / 5) * 5 + 1)
    a2.set_xlabel("% del partido (media de la temporada)")
    a2.xaxis.grid(True, color=GRID, lw=0.8)
    a2.set_axisbelow(True)
    _clean(a2)
    a2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2, fontsize=10.5, handletextpad=0.3)
    a2.set_title("Posesión clásica vs posesión de valor", loc="left", fontsize=13, pad=30, color=TEXT)

    fig.suptitle("Cómo usa cada equipo el balón · LaLiga 2025/26", x=0.06, y=0.99, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.06, 0.935, "Posesión de valor = % del valor de la posesión del partido que es tuyo: cada segundo con balón pesa "
             "según el xG neto que suele producir su tipo. 50 = igualdad.", fontsize=11.5, color=TEXT_2)
    fig.text(0.06, 0.015, SOURCE, fontsize=9, color=TEXT_2)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.84, bottom=0.07)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def validation(summ: pd.DataFrame, path: str) -> None:
    """Correlación con puntos (misma temporada y 2ª vuelta) y fiabilidad entre jornadas pares/impares."""
    keys = ["possession_pct", "field_tilt", "pvalor_pesos_fijos", "pvalor", "xg_share"]
    cols = [("r_puntos", "Correlación con los puntos"), ("pred_puntos", "1ª vuelta → puntos de la 2ª"),
            ("fiabilidad", "Estabilidad (jornadas pares vs impares)")]
    d = summ.loc[keys]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    y = np.arange(len(d))[::-1]
    for ax, (c, title) in zip(axes, cols):
        colors = [ACCENT if k == "pvalor" else "#9c9c9c" for k in d.index]
        ax.barh(y, d[c], color=colors, height=0.6)
        for yi, v in zip(y, d[c]):
            ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=10.5, color=TEXT)
        ax.set_xlim(0, 1.05)
        ax.set_title(title, loc="left", fontsize=12)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        _clean(ax)
    axes[0].set_yticks(y, [LABELS[k] for k in d.index])
    fig.suptitle("¿Qué métrica de posesión dice más? (20 equipos, r de Pearson)", x=0.02, ha="left",
                 fontsize=15, fontweight="bold")
    fig.text(0.02, 0.01, SOURCE + " · Con 20 equipos, diferencias < 0,15 no son concluyentes.", fontsize=9, color=TEXT_2)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.84, bottom=0.1, wspace=0.12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def weights(w_learned: dict, w_original: dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(TYPES))[::-1]
    for yi, t in zip(y, TYPES):
        ax.plot([w_original[t], w_learned[t]], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter([w_original[t] for t in TYPES], y, s=80, color="#9c9c9c", label="Pesos de la idea original", zorder=2)
    ax.scatter([w_learned[t] for t in TYPES], y, s=80, color=ACCENT, label="Pesos aprendidos con xG", zorder=3)
    for yi, t in zip(y, TYPES):
        ax.text(w_learned[t], yi + 0.22, f"{w_learned[t]:.0f}", ha="center", va="bottom", fontsize=10, color=TEXT)
    ax.set_yticks(y, TYPES)
    ax.set_xlim(-20, 108)
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.set_ylim(-0.5, len(TYPES) - 0.3)
    ax.set_xlabel("Peso (Amenaza = 100)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _clean(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2)
    ax.set_title("El valor no es lineal, y perder el balón atrás resta", loc="left",
                 fontsize=13.5, fontweight="bold", pad=28)
    fig.text(0.01, 0.01, "Peso = xG a favor menos xG en contra en los 10 s siguientes, relativo a Amenaza.\n"
             + SOURCE, fontsize=7.5, color=TEXT_2)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.8, bottom=0.17)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tracking_check(v: pd.DataFrame, r2_ball: float, r2_proxy_gain: float, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(v["ball_x"], v["block_height"], s=10, color="#257de0", alpha=0.35, edgecolor="none")
    b = np.polyfit(v["ball_x"], v["block_height"], 1)
    xs = np.linspace(0, 105, 50)
    ax.plot(xs, np.polyval(b, xs), color=TEXT, lw=2)
    ax.set_xlabel("Posición del balón (m desde la portería propia del equipo con balón)")
    ax.set_ylabel("Altura media del bloque rival (m desde su portería)")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _clean(ax)
    ax.set_title(f"Con tracking, la zona del balón explica el {100 * r2_ball:.0f} %\nde la altura del bloque rival",
                 loc="left", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.01, f"Inferir el bloque con eventos defensivos añade {100 * r2_proxy_gain:+.1f} puntos de R². "
             "Datos: Metrica Sports sample-data (2 partidos, tracking 25 Hz).", fontsize=8.5, color=TEXT_2)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.14)
    fig.savefig(path, dpi=200)
    plt.close(fig)
