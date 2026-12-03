"""Упрощённый многофакторный эксперимент для приближения Шустера — Шварцшильда.

Вопросы эксперимента (по замечаниям преподавателя):
1. Как радиальная оптическая толщина τ меняется от T₀, n, R и k?
2. Определяется ли ошибка ШШ в основном толщиной τ, а T₀ и n дают лишь
   поправки?
3. Можно ли уменьшить ошибку, изменив оптический шаг (множитель b в
   Δτ = b·k·Δr) и замыкание касательного члена (вес w)?

Рассматриваем частоты ν* ≤ NU_STAR_MAX и толщины τ ≤ TAU_MAX.
Факторы: T₀, n, R, множитель коэффициентов поглощения κ (k → κ·k).
План: полный факторный эксперимент 2⁴ и центральная точка.

Запуск: python experiment.py. Точные решения кэшируются в
output/experiment/cache, повторный запуск занимает около минуты.
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from exact_method import solve_exact
from modified_schuster import (
    DEFAULT_CLOSURE_WEIGHT,
    DEFAULT_STEP_FACTOR,
    solve_modified_schuster_schwarzschild,
)
from opacity_table import OpacityTable, load_opacity_table
from schuster_schwarzschild import solve_schuster_schwarzschild
from transfer_common import TransferResult, prepare_case

PROJECT_DIR = Path(__file__).resolve().parent
TABLE_PATH = PROJECT_DIR / "real_opacity_clean.txt"
OUTPUT_DIR = PROJECT_DIR / "output" / "experiment"
CACHE_DIR = OUTPUT_DIR / "cache"

TW = 3_000.0
NU_STAR_MAX = 1.5      # обрезка по частотам: выше лежат линии с τ ~ 10²–10⁴
TAU_MAX = 10.0         # оптические толщины считаем до τ = 10
FREQUENCY_SCALE_HZ = 1e15
RADIUS_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
ERROR_FLOOR_PERCENT = 1e-4  # для логарифмических осей

# Сетка калибровки модифицированного ШШ.
CALIBRATION_WEIGHTS = (0.0, 0.125, 0.25, 0.375, 0.5)
CALIBRATION_STEPS = (1.5, 1.6, 1.7, 1.8, 1.9, 2.0)
CALIBRATION_CELLS = 2048
STEP_STUDY_CELLS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


@dataclass(frozen=True)
class Factor:
    key: str
    label: str
    unit: str
    low: float
    high: float
    logarithmic: bool

    def value(self, coded: float) -> float:
        """Натуральное значение по кодированному уровню −1 … +1."""
        if self.logarithmic:
            return float(np.sqrt(self.low * self.high) * np.sqrt(self.high / self.low) ** coded)
        return float((self.low + self.high) / 2 + coded * (self.high - self.low) / 2)

    def describe(self, coded: float) -> str:
        symbol = self.label.split(" (")[0]
        value = self.value(coded)
        text = f"{value:.0f}" if value >= 1000 else f"{value:.4g}"
        return f"{symbol} = {text} {self.unit}".rstrip()


FACTORS = (
    Factor("T0", r"$T_0$", "К", 9_000.0, 13_000.0, False),
    Factor("n", r"$n$", "", 1.0, 3.0, False),
    # Одинаковое отношение границ у R и κ: опыты (R+, κ−) и (R−, κ+) имеют
    # одно и то же κ·R. Максимум κ·R = 0.49 м даёт τ ≲ 10 при ν* ≤ 1.5.
    Factor("R", r"$R$", "м", 0.01, 0.07, True),
    Factor("kappa", r"$\kappa$ (множитель при $k$)", "", 1.0, 7.0, True),
)


@dataclass(frozen=True)
class Run:
    coded: tuple[float, ...]

    @property
    def values(self) -> dict[str, float]:
        return {f.key: f.value(x) for f, x in zip(FACTORS, self.coded)}

    @property
    def name(self) -> str:
        signs = {-1.0: "-", 0.0: "0", 1.0: "+"}
        return "".join(signs[x] for x in self.coded)


def factorial_runs() -> list[Run]:
    """Полный факторный план 2⁴ в стандартном порядке и центральная точка."""
    corners = [Run(tuple(float(x) for x in reversed(levels)))
               for levels in product((-1, 1), repeat=len(FACTORS))]
    return corners + [Run((0.0,) * len(FACTORS))]


def load_table() -> OpacityTable:
    return load_opacity_table(TABLE_PATH).up_to(NU_STAR_MAX)


def case_args(run: Run) -> tuple[OpacityTable, float, float, float, float]:
    v = run.values
    return load_table().scaled(v["kappa"]), v["T0"], TW, v["R"], v["n"]


def solver_options() -> dict:
    return dict(frequency_scale_hz=FREQUENCY_SCALE_HZ, radius_fractions=RADIUS_FRACTIONS)


# ---------------------------------------------------------------- точный метод

def _cache_path(run: Run) -> Path:
    key = json.dumps([run.values, TW, NU_STAR_MAX, RADIUS_FRACTIONS], sort_keys=True)
    return CACHE_DIR / f"exact_{run.name}_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz"


def _compute_exact(run: Run) -> str:
    path = _cache_path(run)
    if not path.exists():
        result = solve_exact(*case_args(run), **solver_options())
        np.savez(path, nu_star=result.nu_star, tau_radial=result.tau_radial,
                 radii_m=result.radii_m, flux_plus=result.flux_plus,
                 flux_minus=result.flux_minus, div_flux=result.div_flux)
    return str(path)


def exact_results(runs: list[Run]) -> dict[Run, TransferResult]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    missing = [run for run in runs if not _cache_path(run).exists()]
    if missing:
        print(f"Точный метод: {len(missing)} расчётов…", flush=True)
        with ProcessPoolExecutor(max_workers=min(2, len(missing))) as pool:
            for path in pool.map(_compute_exact, missing):
                print(f"  готово: {Path(path).name}", flush=True)
    results = {}
    for run in runs:
        data = np.load(_cache_path(run))
        results[run] = TransferResult(**{k: data[k] for k in data.files})
    return results


def base_ss(run: Run, **kw) -> TransferResult:
    return solve_schuster_schwarzschild(*case_args(run), **solver_options(), **kw)


def modified_ss(run: Run, **kw) -> TransferResult:
    return solve_modified_schuster_schwarzschild(*case_args(run), **solver_options(), **kw)


# ---------------------------------------------------------------- отклики

def sample_errors(exact: TransferResult, approx: TransferResult) -> tuple[NDArray, NDArray]:
    """Ошибки в % для каждого частотного отсчёта: [полоса, отсчёт].

    ε_q — max по радиусам |Δq|, отнесённый к max по радиусам |q_точн|;
    ε_F — относительная ошибка потока на поверхности r = R.
    """
    scale = np.abs(exact.div_flux).max(axis=0)
    eps_q = 100 * np.abs(approx.div_flux - exact.div_flux).max(axis=0) / scale
    eps_f = 100 * np.abs(approx.flux[-1] - exact.flux[-1]) / np.abs(exact.flux[-1])
    return eps_q, eps_f


def _band_integral(nu_star: NDArray, values: NDArray) -> float:
    widths = np.diff(nu_star, axis=-1)
    return float((0.5 * (values[..., 1:] + values[..., :-1]) * widths).sum())


def integral_errors(exact: TransferResult, approx: TransferResult) -> tuple[float, float]:
    """Ошибки в % интегралов по частоте: потока на поверхности и q на оси."""
    nu = exact.nu_star
    flux_exact = _band_integral(nu, exact.flux[-1])
    flux_approx = _band_integral(nu, approx.flux[-1])
    axis_exact = _band_integral(nu, exact.div_flux[0])
    axis_approx = _band_integral(nu, approx.div_flux[0])
    return (100 * abs(flux_approx - flux_exact) / abs(flux_exact),
            100 * abs(axis_approx - axis_exact) / abs(axis_exact))


def pooled_samples(runs: list[Run], exact: dict, approx: dict) -> dict[str, NDArray]:
    """Все частотные отсчёты всех опытов с τ ≤ TAU_MAX в одной таблице."""
    rows = {key: [] for key in ("tau", "eps_q", "eps_f", "run", *[f.key for f in FACTORS])}
    for index, run in enumerate(runs):
        eps_q, eps_f = sample_errors(exact[run], approx[run])
        tau = np.broadcast_to(exact[run].tau_radial[:, None], eps_q.shape)
        keep = tau <= TAU_MAX
        rows["tau"].append(tau[keep])
        rows["eps_q"].append(eps_q[keep])
        rows["eps_f"].append(eps_f[keep])
        rows["run"].append(np.full(keep.sum(), index))
        for factor, coded in zip(FACTORS, run.coded):
            rows[factor.key].append(np.full(keep.sum(), coded))
    return {key: np.concatenate(value) for key, value in rows.items()}


def tau_bins() -> NDArray:
    return np.arange(-5.0, np.log10(TAU_MAX) + 0.25, 0.25)


def master_curve(tau: NDArray, eps: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Медиана log10 ε в интервалах log10 τ шириной 0.25 декады."""
    edges = tau_bins()
    index = np.clip(np.digitize(np.log10(tau), edges) - 1, 0, len(edges) - 2)
    log_eps = np.log10(np.maximum(eps, ERROR_FLOOR_PERCENT))
    centers, medians = [], []
    curve = np.full_like(log_eps, np.nan)
    for i in range(len(edges) - 1):
        mask = index == i
        if mask.sum() >= 3:
            centers.append((edges[i] + edges[i + 1]) / 2)
            medians.append(np.median(log_eps[mask]))
            curve[mask] = medians[-1]
    return np.array(centers), np.array(medians), curve


def tau_dominance(samples: dict[str, NDArray], eps_key: str) -> dict[str, float]:
    """Доля дисперсии log ε, объяснённая одной τ, и поправки от факторов.

    Остаток после вычитания кривой ε(τ) раскладываем по кодированным
    уровням T₀, n, R, κ методом наименьших квадратов.
    """
    eps = samples[eps_key]
    _, _, curve = master_curve(samples["tau"], eps)
    log_eps = np.log10(np.maximum(eps, ERROR_FLOOR_PERCENT))
    ok = np.isfinite(curve)
    residual = log_eps[ok] - curve[ok]
    design = np.column_stack([np.ones(ok.sum())] + [samples[f.key][ok] for f in FACTORS])
    coefficients, *_ = np.linalg.lstsq(design, residual, rcond=None)
    out = {"R2_tau": 1 - residual.var() / log_eps[ok].var(),
           "residual_std_dex": float(residual.std())}
    for factor, value in zip(FACTORS, coefficients[1:]):
        out[f"corr_{factor.key}_dex"] = float(value)
    return out


def factorial_coefficients(runs: list[Run], response: NDArray) -> dict[str, float]:
    """Коэффициенты регрессии ПФЭ 2⁴: b₀, bᵢ и парные bᵢⱼ (ортогональный план)."""
    corners = [i for i, run in enumerate(runs) if 0.0 not in run.coded]
    x = np.array([runs[i].coded for i in corners])
    y = response[corners]
    out = {"b0": float(y.mean())}
    for i, factor in enumerate(FACTORS):
        out[factor.key] = float((x[:, i] * y).mean())
    for i, j in combinations(range(len(FACTORS)), 2):
        out[f"{FACTORS[i].key}·{FACTORS[j].key}"] = float((x[:, i] * x[:, j] * y).mean())
    return out


def regression_predict(coeffs: dict[str, float], coded: NDArray) -> NDArray:
    """Значение модели ПФЭ (главные эффекты и парные взаимодействия).

    coded: [..., число факторов] — кодированные уровни от −1 до +1.
    """
    y = np.full(coded.shape[:-1], coeffs["b0"])
    for i, factor in enumerate(FACTORS):
        y = y + coeffs[factor.key] * coded[..., i]
    for i, j in combinations(range(len(FACTORS)), 2):
        y = y + coeffs[f"{FACTORS[i].key}·{FACTORS[j].key}"] * coded[..., i] * coded[..., j]
    return y


# ---------------------------------------------------------------- графики

# Пары осей поверхностей отклика. «kR» — общая ось для R и κ: так как они
# входят в задачу только через произведение κ·R, по ней x_R = x_κ = z.
SURFACE_PAIRS = (("T0", "kR"), ("T0", "n"), ("n", "kR"))


def _axis_values(key: str, coded: NDArray) -> tuple[NDArray, str]:
    """Натуральные значения для подписи оси."""
    if key == "kR":
        r, kappa = FACTORS[2], FACTORS[3]
        return np.log10([r.value(x) * kappa.value(x) for x in coded]), r"$\lg(\kappa R$, м$)$"
    factor = next(f for f in FACTORS if f.key == key)
    label = factor.label.split(" (")[0] + (f", {factor.unit}" if factor.unit else "")
    return np.array([factor.value(x) for x in coded]), label


def _coded_grid(pair: tuple[str, str], gx: NDArray, gy: NDArray) -> NDArray:
    coded = np.zeros((*gx.shape, len(FACTORS)))
    keys = [f.key for f in FACTORS]
    for key, grid in zip(pair, (gx, gy)):
        if key == "kR":
            coded[..., keys.index("R")] = grid
            coded[..., keys.index("kappa")] = grid
        else:
            coded[..., keys.index(key)] = grid
    return coded


SURFACE_FONT = {"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12}


def _short_method(label: str) -> str:
    return "базовый" if label.startswith("баз") else "модифиц."


def _set_level_ticks(ax, axis: str, key: str) -> None:
    """Три деления по уровням −1, 0, +1, чтобы подписи не налезали друг на друга."""
    values, _ = _axis_values(key, np.array([-1.0, 0.0, 1.0]))
    labels = [f"{v:.1f}".replace(".", ",") if key == "kR" else f"{v:g}" for v in values]
    getattr(ax, f"set_{axis}ticks")(values, labels)


def plot_response_surfaces(path: Path, runs: list[Run], responses: dict[str, NDArray],
                           column: int, name: str) -> None:
    """3D-поверхности модели ПФЭ lg δ(x_i, x_j); остальные факторы в центре.

    Точки — наблюдённые отклики угловых опытов, усреднённые по прочим
    факторам. В ортогональном плане это значение модели в данной плоскости.
    """
    from matplotlib.ticker import MaxNLocator

    grid = np.linspace(-1, 1, 25)
    gx, gy = np.meshgrid(grid, grid)
    labels = list(responses)
    coeffs = {label: factorial_coefficients(runs, np.log10(values[:, column]))
              for label, values in responses.items()}
    z_all = np.concatenate([regression_predict(c, _coded_grid(p, gx, gy)).ravel()
                            for c in coeffs.values() for p in SURFACE_PAIRS])
    z_lim = (np.floor(z_all.min() * 4) / 4, np.ceil(z_all.max() * 4) / 4)
    keys = [f.key for f in FACTORS]
    with plt.rc_context(SURFACE_FONT):
        figure = plt.figure(figsize=(12, 8.6), layout="constrained")
        for row, label in enumerate(labels):
            y_obs = np.log10(responses[label][:, column])
            for col, pair in enumerate(SURFACE_PAIRS):
                ax = figure.add_subplot(len(labels), len(SURFACE_PAIRS),
                                        row * len(SURFACE_PAIRS) + col + 1, projection="3d")
                surface = regression_predict(coeffs[label], _coded_grid(pair, gx, gy))
                vx, x_label = _axis_values(pair[0], grid)
                vy, y_label = _axis_values(pair[1], grid)
                mx, my = np.meshgrid(vx, vy)
                ax.plot_surface(mx, my, surface, cmap="viridis", vmin=z_lim[0], vmax=z_lim[1],
                                alpha=0.85, linewidth=0, antialiased=True)
                ax.contour(mx, my, surface, zdir="z", offset=z_lim[0], cmap="viridis",
                           levels=8, linewidths=0.8)
                groups: dict[tuple[float, float], list[float]] = {}
                for i, run in enumerate(runs):
                    if 0.0 in run.coded:
                        continue
                    c = dict(zip(keys, run.coded))
                    c["kR"] = c["R"] if c["R"] == c["kappa"] else 0.0
                    groups.setdefault((c[pair[0]], c[pair[1]]), []).append(y_obs[i])
                for (cx, cy), values in groups.items():
                    px = _axis_values(pair[0], np.array([cx]))[0][0]
                    py = _axis_values(pair[1], np.array([cy]))[0][0]
                    ax.scatter(px, py, np.mean(values), color="C3", s=34, depthshade=False)
                _set_level_ticks(ax, "x", pair[0])
                _set_level_ticks(ax, "y", pair[1])
                ax.zaxis.set_major_locator(MaxNLocator(4))
                ax.set(xlabel=x_label, ylabel=y_label, zlim=z_lim)
                ax.set_zlabel(f"lg {name}, %", labelpad=4)
                names = {"T0": "$T_0$", "n": "$n$", "kR": r"$\kappa R$"}
                ax.set_title(f"{_short_method(label)}: {names[pair[0]]} × {names[pair[1]]}")
                ax.view_init(elev=24, azim=-128)
        figure.suptitle(f"Поверхности отклика модели ПФЭ для lg {name}")
        figure.savefig(path, dpi=170)
        plt.close(figure)


def plot_error_surface(path: Path, pooled: dict[str, dict[str, NDArray]]) -> None:
    """Эмпирические поверхности медианы lg ε по осям (lg τ, T₀) и (lg τ, n)."""
    from matplotlib.ticker import MaxNLocator

    edges = tau_bins()
    centers = (edges[:-1] + edges[1:]) / 2
    # Строки — методы, столбцы — (ε_q по T₀), (ε_q по n), (ε_F по T₀).
    panels = [(label, key, fk) for label in pooled
              for key, fk in (("eps_q", "T0"), ("eps_q", "n"), ("eps_f", "T0"))]
    with plt.rc_context(SURFACE_FONT):
        figure = plt.figure(figsize=(13, 8.6), layout="constrained")
        for index, (label, key, factor_key) in enumerate(panels):
            samples = pooled[label]
            factor = next(f for f in FACTORS if f.key == factor_key)
            levels = (-1.0, 0.0, 1.0)
            bin_index = np.clip(np.digitize(np.log10(samples["tau"]), edges) - 1, 0, len(centers) - 1)
            z = np.full((len(levels), len(centers)), np.nan)
            for li, level in enumerate(levels):
                for bi in range(len(centers)):
                    mask = (samples[factor_key] == level) & (bin_index == bi)
                    if mask.sum() >= 3:
                        z[li, bi] = np.median(np.log10(np.maximum(samples[key][mask], ERROR_FLOOR_PERCENT)))
            keep = np.all(np.isfinite(z), axis=0)
            x, y = np.meshgrid(centers[keep], [factor.value(l) for l in levels])
            ax = figure.add_subplot(2, 3, index + 1, projection="3d")
            ax.plot_surface(x, y, z[:, keep], cmap="plasma", alpha=0.9, linewidth=0.3, edgecolor="0.4")
            title_key = r"$\varepsilon_q$" if key == "eps_q" else r"$\varepsilon_F$"
            unit = f", {factor.unit}" if factor.unit else ""
            _set_level_ticks(ax, "y", factor_key)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.zaxis.set_major_locator(MaxNLocator(4))
            ax.set(xlabel=r"$\lg\tau$", ylabel=factor.label.split(" (")[0] + unit)
            # Подпись оси z перекрывается соседней панелью, поэтому величина — в заголовке.
            ax.set_title(f"{_short_method(label)}: lg {title_key} (%) по τ и {factor.label.split(' (')[0]}")
            ax.view_init(elev=26, azim=-35)
        figure.suptitle("Медиана погрешности по интервалам τ при разных уровнях T₀ и n")
        figure.savefig(path, dpi=170)
        plt.close(figure)


def plot_tau_vs_factors(path: Path) -> list[tuple[str, float, float]]:
    """Как τ(ν*) меняется при изменении одного фактора в центре плана."""
    table = load_table()
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharey=True)
    summary = []
    for ax, (index, factor) in zip(axes.ravel(), enumerate(FACTORS)):
        for color, coded in zip(("C0", "C1", "C3"), (-1.0, 0.0, 1.0)):
            levels = [0.0] * len(FACTORS)
            levels[index] = coded
            v = Run(tuple(levels)).values
            _, nu, tau, _ = prepare_case(table.scaled(v["kappa"]), v["T0"], TW, v["R"],
                                         v["n"], FREQUENCY_SCALE_HZ, (0.0,), 4096, 2)
            ax.stairs(tau, np.append(nu[:, 0], nu[-1, -1]), color=color, linewidth=1.4,
                      label=factor.describe(coded), baseline=None)
            summary.append((factor.key, factor.value(coded), float(np.exp(np.log(tau).mean()))))
        ax.axhline(TAU_MAX, color="0.3", linestyle="--", linewidth=0.8)
        ax.axhline(1, color="0.6", linestyle=":", linewidth=0.8)
        ax.set(yscale="log", xlabel=r"$\nu^*$", title=f"Варьируем {factor.label}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\tau_\nu$ от оси до поверхности")
    figure.suptitle("Радиальная оптическая толщина: один фактор меняется, остальные в центре плана")
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return summary


def plot_error_vs_tau(path: Path, pooled: dict[str, dict[str, NDArray]]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained",
                                sharex=True, sharey="row")
    t0_factor = FACTORS[0]
    for col, (label, samples) in enumerate(pooled.items()):
        for row, (key, title) in enumerate((("eps_q", r"$\varepsilon_q$, % (дивергенция)"),
                                            ("eps_f", r"$\varepsilon_F$, % (поток на $r=R$)"))):
            ax = axes[row, col]
            for coded, color in zip((-1.0, 0.0, 1.0), ("C0", "C2", "C3")):
                for n_coded, marker in zip((-1.0, 0.0, 1.0), ("o", "s", "^")):
                    mask = (samples["T0"] == coded) & (samples["n"] == n_coded)
                    if mask.any():
                        ax.scatter(samples["tau"][mask],
                                   np.maximum(samples[key][mask], ERROR_FLOOR_PERCENT),
                                   s=5, alpha=0.35, color=color, marker=marker, linewidths=0)
            centers, medians, _ = master_curve(samples["tau"], samples[key])
            ax.plot(10**centers, 10**medians, color="k", linewidth=2, label="медиана по τ")
            ax.set(xscale="log", yscale="log", title=f"{label}")
            if col == 0:
                ax.set_ylabel(title)
            if row == 1:
                ax.set_xlabel(r"$\tau_\nu$ полосы (от оси до поверхности)")
            ax.grid(alpha=0.25, which="both")
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="",
                          label=t0_factor.describe(x))
               for x, c in zip((-1.0, 0.0, 1.0), ("C0", "C2", "C3"))]
    handles += [plt.Line2D([], [], color="0.3", marker=m, linestyle="", label=FACTORS[1].describe(x))
                for x, m in zip((-1.0, 0.0, 1.0), ("o", "s", "^"))]
    handles.append(plt.Line2D([], [], color="k", linewidth=2, label="медиана по τ"))
    figure.legend(handles=handles, loc="outside right center", fontsize=9)
    figure.suptitle(rf"Ошибка ШШ относительно точного метода, все опыты плана, $\nu^*\leq{NU_STAR_MAX}$, $\tau\leq{TAU_MAX:g}$")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_effects(path: Path, effects: dict[str, dict[str, float]]) -> None:
    names = [k for k in next(iter(effects.values())) if k != "b0"]
    figure, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    width = 0.8 / len(effects)
    x = np.arange(len(names))
    for i, (label, coeffs) in enumerate(effects.items()):
        ax.bar(x + (i - (len(effects) - 1) / 2) * width, [coeffs[k] for k in names],
               width, label=f"{label} (b₀ = {coeffs['b0']:.3g})")
    ax.axhline(0, color="0.3", linewidth=0.8)
    ax.set_xticks(x, names, rotation=30)
    ax.set_ylabel(r"коэффициент $b$ (кодированные факторы), $\log_{10}$ ошибки в %")
    ax.set_title("ПФЭ 2⁴: эффекты факторов на ошибку интегральных величин")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_calibration(path: Path, scores: NDArray) -> None:
    figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    image = ax.imshow(scores, origin="lower", cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(CALIBRATION_STEPS)), [f"{b:g}" for b in CALIBRATION_STEPS])
    ax.set_yticks(range(len(CALIBRATION_WEIGHTS)), [f"{w:g}" for w in CALIBRATION_WEIGHTS])
    for (i, j), value in np.ndenumerate(scores):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if value > scores.mean() else "black")
    ax.set(xlabel=r"множитель оптического шага $b$ ($\Delta\tau=b\,k\,\Delta r$)",
           ylabel=r"вес замыкания $w$",
           title="Средняя по τ медианная ошибка, %\n(базовый ШШ: w = 0, b = 2)")
    figure.colorbar(image, ax=ax)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_step_study(path: Path, rows: list[tuple[str, int, float, float]]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for label, color in (("базовый ШШ", "C0"), ("модифицированный ШШ", "C3")):
        data = np.array([(c, q, f) for name, c, q, f in rows if name == label])
        axes[0].plot(data[:, 0], data[:, 1], "o-", color=color, label=label)
        axes[1].plot(data[:, 0], data[:, 2], "o-", color=color, label=label)
    for ax, title in zip(axes, (r"медиана $\varepsilon_q$, %", r"медиана $\varepsilon_F$, %")):
        ax.set(xscale="log", yscale="log", xlabel="число радиальных ячеек (шаг $R/N$)",
               ylabel=title)
        ax.grid(alpha=0.25, which="both")
        ax.legend()
    figure.suptitle("Влияние радиального шага на ошибку относительно точного метода (центр плана)")
    figure.savefig(path, dpi=160)
    plt.close(figure)


# ---------------------------------------------------------------- сценарий

def calibration_score(samples: dict[str, NDArray]) -> float:
    """Среднее по интервалам τ медиан ε_q и ε_F (в %)."""
    parts = []
    for key in ("eps_q", "eps_f"):
        _, medians, _ = master_curve(samples["tau"], samples[key])
        parts.append(np.mean(10**medians))
    return float(np.mean(parts))


def plot_3d(runs: list[Run], responses: dict[str, NDArray], pooled: dict) -> None:
    """Трёхмерные графики: поверхности отклика ПФЭ и ошибка по (τ, фактор)."""
    plot_response_surfaces(OUTPUT_DIR / "06_response_surface_Q0.png", runs, responses, 1, "δQ₀")
    plot_response_surfaces(OUTPUT_DIR / "07_response_surface_Phi.png", runs, responses, 0, "δΦ")
    plot_error_surface(OUTPUT_DIR / "08_error_surface_tau.png", pooled)


def surfaces_only() -> None:
    """Только 3D-графики, без калибровки (python experiment.py --surfaces)."""
    runs = factorial_runs()
    exact = exact_results(runs)
    methods = {
        "базовый ШШ": {run: base_ss(run) for run in runs},
        "модифицированный ШШ": {run: modified_ss(run) for run in runs},
    }
    pooled = {label: pooled_samples(runs, exact, approx) for label, approx in methods.items()}
    responses = {label: np.array([integral_errors(exact[run], approx[run]) for run in runs])
                 for label, approx in methods.items()}
    plot_3d(runs, responses, pooled)
    print(f"Готово: {OUTPUT_DIR}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = factorial_runs()
    corners = [run for run in runs if 0.0 not in run.coded]
    report = ["# Многофакторный эксперимент: результаты", ""]
    report += [f"Частоты ν* ≤ {NU_STAR_MAX}, толщины τ ≤ {TAU_MAX:g}, T_w = {TW:.0f} К.", ""]
    report += ["| Фактор | −1 | 0 | +1 | шкала |", "|---|---|---|---|---|"]
    for f in FACTORS:
        report.append(f"| {f.key} | {f.value(-1):.4g} | {f.value(0):.4g} | {f.value(1):.4g} | "
                      f"{'логарифмическая' if f.logarithmic else 'линейная'} |")

    print("1. Зависимость τ от факторов…", flush=True)
    tau_summary = plot_tau_vs_factors(OUTPUT_DIR / "01_tau_vs_factors.png")
    report += ["", "## 1. Оптическая толщина", "",
               "Среднее геометрическое τ по полосам при изменении одного фактора (остальные в центре):", "",
               "| Фактор | значение | ⟨τ⟩ геом. |", "|---|---|---|"]
    report += [f"| {k} | {v:.4g} | {t:.3g} |" for k, v, t in tau_summary]

    exact = exact_results(runs)

    print("2. Калибровка модифицированного ШШ (w, b)…", flush=True)
    scores = np.empty((len(CALIBRATION_WEIGHTS), len(CALIBRATION_STEPS)))
    for (i, w), (j, b) in product(enumerate(CALIBRATION_WEIGHTS), enumerate(CALIBRATION_STEPS)):
        approx = {run: modified_ss(run, closure_weight=w, step_factor=b,
                                   flow_cells=CALIBRATION_CELLS) for run in corners}
        scores[i, j] = calibration_score(pooled_samples(corners, exact, approx))
    plot_calibration(OUTPUT_DIR / "04_calibration.png", scores)
    best_i, best_j = np.unravel_index(np.argmin(scores), scores.shape)
    best_w, best_b = CALIBRATION_WEIGHTS[best_i], CALIBRATION_STEPS[best_j]
    base_score = scores[CALIBRATION_WEIGHTS.index(0.0), CALIBRATION_STEPS.index(2.0)]
    report += ["", "## 2. Калибровка модифицированного ШШ", "",
               f"Метрика — среднее по интервалам τ медианных ε_q и ε_F (опыты ПФЭ).",
               f"Базовый ШШ (w = 0, b = 2): {base_score:.3f} %.",
               f"Лучший узел сетки: w = {best_w:g}, b = {best_b:g}: {scores.min():.3f} %.",
               f"В modified_schuster.py по умолчанию w = {DEFAULT_CLOSURE_WEIGHT:g}, "
               f"b = {DEFAULT_STEP_FACTOR:g}."]

    print("3. Отклики ШШ во всех опытах…", flush=True)
    methods = {
        "базовый ШШ": {run: base_ss(run) for run in runs},
        "модифицированный ШШ": {run: modified_ss(run) for run in runs},
    }
    pooled = {label: pooled_samples(runs, exact, approx) for label, approx in methods.items()}
    plot_error_vs_tau(OUTPUT_DIR / "02_error_vs_tau.png", pooled)

    report += ["", "## 3. План ПФЭ 2⁴ и отклики", "",
               "δΦ — ошибка интеграла потока на поверхности по ν*, δQ₀ — ошибка интеграла q на оси.", "",
               "| опыт | " + " | ".join(f.key for f in FACTORS) + " | τ_max | δΦ баз., % | δQ₀ баз., % | δΦ мод., % | δQ₀ мод., % |",
               "|" + "---|" * (len(FACTORS) + 6)]
    responses = {label: np.array([integral_errors(exact[run], approx[run]) for run in runs])
                 for label, approx in methods.items()}
    for i, run in enumerate(runs):
        v = run.values
        cells = [f"{v[f.key]:.4g}" for f in FACTORS]
        base_row, mod_row = responses["базовый ШШ"][i], responses["модифицированный ШШ"][i]
        report.append(f"| {run.name} | " + " | ".join(cells)
                      + f" | {exact[run].tau_radial.max():.3g} | {base_row[0]:.3g} | {base_row[1]:.3g}"
                      + f" | {mod_row[0]:.3g} | {mod_row[1]:.3g} |")

    effects = {}
    for label, values in responses.items():
        short = "баз." if label.startswith("баз") else "мод."
        for column, name in enumerate(("δΦ", "δQ₀")):
            effects[f"lg {name} {short}"] = factorial_coefficients(runs, np.log10(values[:, column]))
    plot_effects(OUTPUT_DIR / "03_factor_effects.png", effects)
    plot_3d(runs, responses, pooled)
    names = list(next(iter(effects.values())))
    report += ["", "Коэффициенты регрессии по кодированным факторам (отклик — lg ошибки в %):", "",
               "| коэффициент | " + " | ".join(effects) + " |", "|---|" + "---|" * len(effects)]
    for name in names:
        report.append(f"| {name} | " + " | ".join(f"{e[name]:+.3f}" for e in effects.values()) + " |")

    # R и κ входят в задачу только через произведение κ·R, т. е. через τ.
    pairs = [(a, b) for a in corners for b in corners
             if a.coded[:2] == b.coded[:2] and a.coded[2:] == (1.0, -1.0)
             and b.coded[2:] == (-1.0, 1.0)]
    diff = max(abs(x - y) for label in responses for a, b in pairs
               for x, y in zip(responses[label][runs.index(a)], responses[label][runs.index(b)]))
    report += ["", f"Пары опытов (R+, κ−) и (R−, κ+) имеют одинаковое κ·R = "
               f"{FACTORS[2].high * FACTORS[3].low:g} м. Наибольшее различие их откликов "
               f"по обоим методам: {diff:.1e} п.п. Значит, R и κ влияют на ошибку "
               "только через τ."]

    report += ["", "## 4. Ошибка как функция τ", "",
               "R²_τ — доля дисперсии lg ε, объяснённая кривой ε(τ). Поправки — коэффициенты "
               "регрессии остатка (в декадах на кодированную единицу фактора).", "",
               "| метод | ошибка | R²_τ | σ остатка, дек | " + " | ".join(f"попр. {f.key}" for f in FACTORS) + " |",
               "|---|---|---|---|" + "---|" * len(FACTORS)]
    for label, samples in pooled.items():
        for key in ("eps_q", "eps_f"):
            d = tau_dominance(samples, key)
            report.append(f"| {label} | {key} | {d['R2_tau']:.3f} | {d['residual_std_dex']:.3f} | "
                          + " | ".join(f"{d[f'corr_{f.key}_dex']:+.3f}" for f in FACTORS) + " |")
    report += ["", "Медианная ошибка по интервалам τ, %:", "",
               "| τ | " + " | ".join(f"{label} ε_q | {label} ε_F" for label in pooled) + " |",
               "|---|" + "---|---|" * len(pooled)]
    edges = [1e-4, 1e-3, 1e-2, 0.1, 0.3, 1, 3, TAU_MAX]
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells = []
        for samples in pooled.values():
            mask = (samples["tau"] >= lo) & (samples["tau"] < hi)
            cells += [f"{np.median(samples['eps_q'][mask]):.3g}" if mask.any() else "—",
                      f"{np.median(samples['eps_f'][mask]):.3g}" if mask.any() else "—"]
        report.append(f"| [{lo:g}, {hi:g}) | " + " | ".join(cells) + " |")

    print("4. Исследование шага радиальной сетки…", flush=True)
    center = runs[-1]
    step_rows = []
    for cells in STEP_STUDY_CELLS:
        for label, approx in (("базовый ШШ", base_ss(center, flow_cells=cells)),
                              ("модифицированный ШШ", modified_ss(center, flow_cells=max(cells, 2)))):
            eps_q, eps_f = sample_errors(exact[center], approx)
            keep = np.broadcast_to(exact[center].tau_radial[:, None] <= TAU_MAX, eps_q.shape)
            step_rows.append((label, cells, float(np.median(eps_q[keep])),
                              float(np.median(eps_f[keep]))))
    plot_step_study(OUTPUT_DIR / "05_step_convergence.png", step_rows)
    report += ["", "## 5. Радиальный шаг (центр плана)", "",
               "| N ячеек | " + " | ".join(f"{m} ε_q | {m} ε_F" for m in ("баз.", "мод.")) + " |",
               "|---|---|---|---|---|"]
    for cells in STEP_STUDY_CELLS:
        b = next(r for r in step_rows if r[0] == "базовый ШШ" and r[1] == cells)
        m = next(r for r in step_rows if r[0] != "базовый ШШ" and r[1] == cells)
        report.append(f"| {cells} | {b[2]:.3g} | {b[3]:.3g} | {m[2]:.3g} | {m[3]:.3g} |")

    (OUTPUT_DIR / "summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Готово: {OUTPUT_DIR}")


if __name__ == "__main__":
    import sys

    surfaces_only() if "--surfaces" in sys.argv else main()
