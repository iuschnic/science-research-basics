"""Рисунки и числа для черновика статьи (docs/ARTICLE_DRAFT.docx).

Базовый вариант: T₀ = 11 000 К, T_w = 3000 К, R = 1 см, n = 2, вся таблица.
Сохраняет рисунки и article_numbers.json в output/article. Точное решение
на 21 радиусе кэшируется в output/article/exact_21.npz.
Рисунки многофакторного эксперимента строит experiment.py.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from exact_method import solve_exact
from main import FREQUENCY_SCALE_HZ, N, R, T0, TABLE_PATH, TW
from modified_schuster import solve_modified_schuster_schwarzschild
from opacity_table import OpacityTable, load_opacity_table
from schuster_schwarzschild import solve_schuster_schwarzschild
from transfer_common import TransferResult, planck

OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "article"
FRACTIONS = tuple(np.round(np.linspace(0, 1, 21), 4))
GROUPS = ((0, 0.1, "< 0,1"), (0.1, 1, "0,1–1"), (1, 10, "1–10"), (10, np.inf, "≥ 10"))
METHODS = (("base", "Шустер — Шварцшильд", "C1"), ("modified", "Модифицированный ШШ", "C2"))


def band_integral(nu_star: np.ndarray, values: np.ndarray) -> np.ndarray:
    """∫ по ν, Гц. values: [..., полоса, отсчёт]."""
    widths = np.diff(nu_star, axis=-1) * FREQUENCY_SCALE_HZ
    return (0.5 * (values[..., 1:] + values[..., :-1]) * widths).sum(axis=(-1, -2))


def exact_solution(table: OpacityTable) -> TransferResult:
    path = OUTPUT_DIR / "exact_21.npz"
    if path.exists():
        data = np.load(path)
        return TransferResult(**{k: data[k] for k in data.files})
    result = solve_exact(table, T0, TW, R, N, frequency_scale_hz=FREQUENCY_SCALE_HZ,
                         radius_fractions=FRACTIONS)
    np.savez(path, **{k: getattr(result, k) for k in (
        "nu_star", "tau_radial", "radii_m", "flux_plus", "flux_minus", "div_flux")})
    return result


def verification(table: OpacityTable) -> dict:
    """Проверки численной реализации, вошедшие в раздел 4 статьи."""
    out = {}
    # Однородный цилиндр: аналитическое решение двухпоточной задачи (w = 0, b = 2).
    temps = np.array([2000.0, 13000.0])
    fr = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    for kR in (1.0, 100.0):
        uniform = OpacityTable(np.array([[0.5, 0.6]]), temps, np.full((2, 1), kR / R))
        k = kR / R
        r = np.array(fr) * R
        source = np.pi * planck(np.linspace(0.5, 0.6, 9) * FREQUENCY_SCALE_HZ, 6000.0)
        f_minus = source * (1 - np.exp(-2 * k * (R - r)))[:, None]
        x = 4 * k * r
        ratio = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x > 0)
        f_plus = source * (1 - np.exp(-2 * k * (R - r)) * ratio)[:, None]
        for name, solver, kw in (
            ("base", solve_schuster_schwarzschild, {}),
            ("modified_w0_b2", solve_modified_schuster_schwarzschild,
             dict(closure_weight=0.0, step_factor=2.0)),
        ):
            res = solver(uniform, 6000.0, 6000.0, R, 1.0, radius_fractions=fr, **kw)
            err = max(np.abs(res.flux_minus[:, 0] - f_minus).max(),
                      np.abs(res.flux_plus[:, 0] - f_plus).max()) / source.max()
            out[f"uniform_kR{kR:g}_{name}"] = float(err)
    # Сходимость базового ШШ и модифицированного по радиальному шагу.
    ref = solve_schuster_schwarzschild(table, T0, TW, R, N, flow_cells=4096)
    coarse = solve_schuster_schwarzschild(table, T0, TW, R, N, flow_cells=1024)
    out["base_grid_1024_vs_4096"] = float(
        np.abs(coarse.div_flux - ref.div_flux).max() / np.abs(ref.div_flux).max())
    # Мелкую сетку считаем кусками по 16 полос, чтобы не занимать гигабайты памяти.
    worst = 0.0
    for start in range(0, len(table.bands), 16):
        part = OpacityTable(table.bands[start:start + 16], table.temperatures_k,
                            table.coefficients_m_inv[:, start:start + 16])
        ref = solve_modified_schuster_schwarzschild(part, T0, TW, R, N, flow_cells=32768)
        coarse = solve_modified_schuster_schwarzschild(part, T0, TW, R, N)
        rel = np.abs(coarse.div_flux - ref.div_flux).max(axis=(0, 2)) / np.abs(ref.div_flux).max(axis=(0, 2))
        worst = max(worst, float(rel.max()))
    out["modified_grid_8192_vs_32768_per_band"] = worst
    # Совпадение модифицированного решателя с базовым при w = 0, b = 2.
    base = solve_schuster_schwarzschild(table, T0, TW, R, N, flow_cells=8192)
    same = solve_modified_schuster_schwarzschild(table, T0, TW, R, N,
                                                 closure_weight=0.0, step_factor=2.0)
    rel = np.abs(same.div_flux - base.div_flux).max(axis=(0, 2)) / np.abs(base.div_flux).max(axis=(0, 2))
    out["modified_w0b2_vs_base_tau_lt_100"] = float(rel[base.tau_radial < 100].max())
    out["modified_w0b2_vs_base_tau_ge_100"] = float(rel[base.tau_radial >= 100].max())
    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = load_opacity_table(TABLE_PATH)
    options = dict(frequency_scale_hz=FREQUENCY_SCALE_HZ, radius_fractions=FRACTIONS)
    print("Точный метод на 21 радиусе…", flush=True)
    exact = exact_solution(table)
    results = {
        "base": solve_schuster_schwarzschild(table, T0, TW, R, N, **options),
        "modified": solve_modified_schuster_schwarzschild(table, T0, TW, R, N, **options),
    }
    tau = exact.tau_radial
    nu = exact.nu_star
    fractions = np.array(FRACTIONS)
    numbers = {"parameters": dict(T0=T0, Tw=TW, R=R, n=N, bands=int(len(tau)))}
    numbers["tau"] = dict(min=float(tau.min()), max=float(tau.max()), median=float(np.median(tau)),
                          groups={label: int(((tau >= lo) & (tau < hi)).sum())
                                  for lo, hi, label in GROUPS})

    # Рис. 1: спектр τ.
    edges = np.append(nu[:, 0], nu[-1, -1])
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.stairs(tau, edges, color="C0", linewidth=1.4, baseline=None)
    ax.axhline(1, color="0.4", linestyle="--", linewidth=0.8, label=r"$\tau=1$")
    ax.axhline(10, color="0.4", linestyle=":", linewidth=0.8, label=r"$\tau=10$")
    ax.axvline(1.5, color="C3", linestyle="-.", linewidth=0.9, label=r"$\nu^*=1{,}5$")
    ax.set(yscale="log", xlabel=r"$\nu^*=\nu/10^{15}$ Гц", ylabel=r"$\tau_\nu$ (ось → поверхность)",
           title="Радиальная оптическая толщина полос")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(OUTPUT_DIR / "fig1_tau.png", dpi=180)
    plt.close(fig)

    # Рис. 2: спектр q на оси.
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for index, (label, spectrum, color) in enumerate(
        [("Точный метод", exact.div_flux[0], "C0")]
        + [(lab, results[key].div_flux[0], col) for key, lab, col in METHODS]
    ):
        lines = ax.plot(nu.T, spectrum.T, color=color, linewidth=1.3 if index else 2.2)
        lines[0].set_label(label)
    ax.set(xlabel=r"$\nu^*$", ylabel=r"$q_\nu(0)$, Вт/(м³·Гц)", title="Спектр дивергенции на оси")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(OUTPUT_DIR / "fig2_axis_spectrum.png", dpi=180)
    plt.close(fig)

    # Рис. 3: отношение q_ШШ/q_точн от τ (центральный отсчёт полосы).
    shown = [0.0, 0.5, 0.9, 1.0]
    rows = [int(np.argmin(abs(fractions - f))) for f in shown]
    mid = nu.shape[1] // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
    numbers["axis_ratio"] = {}
    for ax, (key, label, _) in zip(axes, METHODS):
        for row, frac, color in zip(rows, shown, ("C0", "C1", "C2", "C3")):
            ratio = results[key].div_flux[row, :, mid] / exact.div_flux[row, :, mid]
            ax.scatter(tau, ratio, s=10, color=color, label=rf"$r/R={frac:g}$")
        for value, text in ((1, "совпадение"), (0.75, "3/4"), (0.375, "3/8")):
            ax.axhline(value, color="0.4", linestyle="--", linewidth=0.8)
            ax.text(tau.min(), value, text, fontsize=8, va="bottom", color="0.3")
        ax.set(xscale="log", ylim=(-0.2, 1.6), xlabel=r"$\tau_\nu$ полосы", title=label)
        ax.grid(alpha=0.25)
        ratio_axis = results[key].div_flux[0] / exact.div_flux[0]
        numbers["axis_ratio"][key] = {}
        for lo, hi, group in GROUPS:
            sel = (tau >= lo) & (tau < hi)
            values = ratio_axis[sel].ravel()
            numbers["axis_ratio"][key][group] = dict(
                count=int(sel.sum()), median=float(np.median(values)),
                low=float(values.min()), high=float(values.max()))
        half = results[key].div_flux[10] / exact.div_flux[10]
        numbers["axis_ratio"][key]["half_radius_tau_ge_10_median"] = float(np.median(half[tau >= 10]))
    axes[0].set_ylabel(r"$q^{\rm ШШ}_\nu / q^{\rm точн}_\nu$")
    axes[0].legend(fontsize=8, ncols=2)
    fig.suptitle("Отношение приближённой дивергенции к точной в зависимости от τ полосы")
    fig.savefig(OUTPUT_DIR / "fig3_ratio_vs_tau.png", dpi=180)
    plt.close(fig)

    # Рис. 4: интегральная дивергенция Q(r) и отношения.
    q_exact = band_integral(nu, exact.div_flux)
    q_methods = {key: band_integral(nu, results[key].div_flux) for key, _, _ in METHODS}
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), layout="constrained", sharex=True)
    axes[0].plot(fractions, q_exact, "o-", color="C0", label="Точный метод")
    for key, label, color in METHODS:
        axes[0].plot(fractions, q_methods[key], "s--", color=color, label=label)
        valid = np.abs(q_exact) > 0.005 * np.abs(q_exact).max()
        axes[1].plot(fractions[valid], q_methods[key][valid] / q_exact[valid], "o-",
                     color=color, label=label)
    axes[0].set_yscale("symlog", linthresh=1e6)
    axes[0].set(ylabel=r"$Q=\int q_\nu\,d\nu$, Вт/м³",
                title="Интегральная по спектру дивергенция потока")
    axes[0].axhline(0, color="0.3", linewidth=0.8)
    axes[1].axhline(1, color="0.3", linewidth=0.8)
    axes[1].set(xlabel=r"$r/R$", ylabel=r"$Q_{\rm ШШ}/Q_{\rm точн}$",
                title=r"Отношение (пропуски при $|Q_{\rm точн}|\leq0{,}5\%\,\max|Q_{\rm точн}|$)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(OUTPUT_DIR / "fig4_integral_q.png", dpi=180)
    plt.close(fig)

    table_fracs = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    idx = [int(np.argmin(abs(fractions - f))) for f in table_fracs]
    numbers["Q"] = {
        "r_over_R": table_fracs,
        "exact": [float(q_exact[i]) for i in idx],
        **{key: [float(q_methods[key][i] / q_exact[i]) for i in idx] for key, _, _ in METHODS},
    }
    sign = np.where(np.diff(np.sign(q_exact)) != 0)[0]
    if sign.size:
        i = sign[0]
        numbers["Q"]["zero_crossing_r_over_R"] = float(
            fractions[i] - q_exact[i] * (fractions[i + 1] - fractions[i]) / (q_exact[i + 1] - q_exact[i]))
    flux_exact = float(band_integral(nu, exact.flux[-1]))
    numbers["surface_flux"] = {"exact": flux_exact,
                               **{key: float(band_integral(nu, results[key].flux[-1])) for key, _, _ in METHODS}}

    # Вклад групп полос в Q(0).
    numbers["axis_groups"] = {}
    for lo, hi, group in GROUPS:
        sel = (tau >= lo) & (tau < hi)
        part_exact = band_integral(nu[sel], exact.div_flux[0][sel])
        numbers["axis_groups"][group] = dict(
            share=float(part_exact / q_exact[0]),
            **{key: float(band_integral(nu[sel], results[key].div_flux[0][sel]) / part_exact)
               for key, _, _ in METHODS})

    # Баланс ∫q·2πr dr = 2πR F(R).
    r = fractions * R
    numbers["balance"] = {}
    for key, res in (("exact", exact), *((k, results[k]) for k, _, _ in METHODS)):
        q_int = band_integral(nu, res.div_flux)
        lhs = np.trapezoid(q_int * 2 * np.pi * r, r)
        rhs = 2 * np.pi * R * band_integral(nu, res.flux[-1])
        numbers["balance"][key] = float(abs(lhs - rhs) / abs(rhs))

    print("Проверки…", flush=True)
    numbers["verification"] = verification(table)
    (OUTPUT_DIR / "article_numbers.json").write_text(
        json.dumps(numbers, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(numbers, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
