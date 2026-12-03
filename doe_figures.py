"""Рисунок к ПФЭ и ДФЭ для статьи: коэффициенты и медианы ошибки по радиусам.

Точные решения берутся из кэша pfe.py. Результат: output/article/fig_doe.png.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from doe_common import (
    SOLVERS, _effect_name, approximate_results, errors_percent, exact_results,
    fractional_design, full_design,
)
from main import OUTPUT_DIR, RADIUS_FRACTIONS

MODE = "linear"
COLORS = {"schuster": "C0", "modified": "C3"}


def coefficients(design, y):
    x = np.array([[np.prod([row[i] for i in e]) if e else 1 for e in design.effects]
                  for row in design.rows])
    return dict(zip(map(_effect_name, design.effects), x.T @ y / len(y)))


def main() -> None:
    full, half = full_design(), fractional_design()
    exact = exact_results(full, MODE)
    names = [_effect_name(e) for e in full.effects if 1 <= len(e) <= 2]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained",
                                         gridspec_kw={"width_ratios": (1.35, 1)})
    positions = np.arange(len(names))
    for shift, (solver, (label, _)) in zip((-0.2, 0.2), SOLVERS.items()):
        errors = [errors_percent(e, a)
                  for e, a in zip(exact, approximate_results(full, solver, MODE))]
        y = np.array([np.nanmedian(x) for x in errors])
        b_full = coefficients(full, y)
        b_half = coefficients(half, np.array([y[full.rows.index(r)] for r in half.rows]))
        left.bar(positions + shift, [b_full[k] for k in names], 0.38,
                 color=COLORS[solver], label=f"ПФЭ, {label}")
        shown = [i for i, k in enumerate(names) if k in b_half]
        left.scatter(positions[shown] + shift, [b_half[names[i]] for i in shown], marker="D",
                     s=34, color="white", edgecolor="black", zorder=3,
                     label="ДФЭ" if solver == "modified" else None)
        radial = np.array([[np.nanmedian(part) for part in x] for x in errors])
        for i in range(len(RADIUS_FRACTIONS)):
            right.scatter(np.full(len(radial), i + shift / 1.6), radial[:, i], s=24,
                          alpha=0.6, color=COLORS[solver], linewidths=0)
            right.plot([i + shift / 1.6 - 0.09, i + shift / 1.6 + 0.09],
                       [np.median(radial[:, i])] * 2, color="black", linewidth=2)
        right.scatter([], [], s=24, color=COLORS[solver], label=label)
    left.axhline(0, color="0.3", linewidth=0.8)
    left.set_xticks(positions, names, rotation=35, ha="right")
    left.set(ylabel="b, % на единицу кода", title="Главные эффекты и парные взаимодействия")
    right.plot([], [], color="black", linewidth=2, label="медиана по 16 опытам")
    right.set_xticks(range(len(RADIUS_FRACTIONS)), [f"{f:g}" for f in RADIUS_FRACTIONS])
    right.set(yscale="log", xlabel="r/R", ylabel="медиана ε в опыте, %",
              title="Медианная ошибка по радиусам, опыты ПФЭ")
    for ax in (left, right):
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=9)
    path = OUTPUT_DIR / "article" / "fig_doe.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    main()
