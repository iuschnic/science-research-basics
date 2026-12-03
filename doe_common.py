"""Общая часть ПФЭ 2⁴ (pfe.py) и ДФЭ 2⁴⁻¹ (dfe.py).

Факторы T0, Tw, R, n варьируются симметрично относительно значений main.py.
В каждом опыте спектр дивергенции считается точным методом, базовым и
модифицированным ШШ на r/R = 0; 0,5; 0,9; 1 и частотах ν ≤ 1,5·10¹⁵ Гц.
Отклик y — медиана относительной ошибки ШШ (в %) по точкам всех четырёх
графиков ошибки опыта. Точки отбираются так же, как на этих графиках.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as col

from exact_method import solve_exact
from main import FREQUENCY_SCALE_HZ, OUTPUT_DIR, RADIUS_FRACTIONS, TABLE_PATH
from modified_schuster import solve_modified_schuster_schwarzschild
from opacity_table import OpacityTable, load_opacity_table
from plots import RELATIVE_ERROR_FLOOR, _relative_error_percent
from schuster_schwarzschild import solve_schuster_schwarzschild
from transfer_common import TransferResult

NU_STAR_MAX = 1.5  # обрезка по частотам, ν ≤ 1,5·10¹⁵ Гц
CACHE_DIR = OUTPUT_DIR / "doe_cache"
WORKERS = 2        # больше процессов не хватает памяти на обычном ноутбуке


@dataclass(frozen=True)
class Factor:
    key: str
    unit: str
    low: float
    high: float


FACTORS = (
    Factor("T0", "К", 8_000.0, 14_000.0),
    Factor("Tw", "К", 2_000.0, 4_000.0),
    Factor("R", "м", 0.005, 0.015),
    Factor("n", "", 1.5, 2.5),
)
SOLVERS = {
    "schuster": ("обычный ШШ", solve_schuster_schwarzschild),
    "modified": ("модифицированный ШШ", solve_modified_schuster_schwarzschild),
}


@dataclass(frozen=True)
class Design:
    """План: коды факторов и эффекты, которые по нему оцениваются."""
    key: str
    title: str
    rows: tuple[tuple[int, ...], ...]
    effects: tuple[tuple[int, ...], ...]   # индексы факторов, () — свободный член
    aliases: tuple[str, ...]               # с чем смешан эффект, "" — ни с чем


def _effect_name(effect: tuple[int, ...]) -> str:
    return "·".join(FACTORS[i].key for i in effect) or "b0"


def full_design() -> Design:
    rows = tuple(tuple(reversed(x)) for x in product((-1, 1), repeat=4))
    effects = tuple(e for size in range(5) for e in combinations(range(4), size))
    return Design("pfe", "Полный факторный эксперимент 2⁴", rows, effects, ("",) * len(effects))


def fractional_design() -> Design:
    """Полуреплика с генератором n = T0·Tw·R, определяющий контраст 1 = T0·Tw·R·n."""
    rows = tuple((*reversed(x), int(np.prod(x))) for x in product((-1, 1), repeat=3))
    effects = ((), (0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 2))
    aliases = tuple(_effect_name(tuple(i for i in range(4) if i not in e)) for e in effects)
    return Design("dfe", "Дробный факторный эксперимент 2⁴⁻¹, n = T0·Tw·R", rows, effects,
                  tuple("T0·Tw·R·n" if not e else a for e, a in zip(effects, aliases)))


def natural(coded: tuple[int, ...]) -> tuple[float, ...]:
    return tuple(f.high if x > 0 else f.low for f, x in zip(FACTORS, coded))


def load_case_table(mode: str) -> OpacityTable:
    table = load_opacity_table(TABLE_PATH).clipped(NU_STAR_MAX)
    return table.extended_to(max(f.high for f in FACTORS if f.key == "T0"), mode)


def _options() -> dict:
    return dict(frequency_scale_hz=FREQUENCY_SCALE_HZ, radius_fractions=RADIUS_FRACTIONS)


# ------------------------------------------------------------------ расчёт опытов

def _cache_path(values: tuple[float, ...], mode: str) -> Path:
    # Продолжение k влияет только на опыты, где T0 выше таблицы.
    tag = mode if values[0] > 13_000 else "table"
    key = json.dumps([values, tag, NU_STAR_MAX, RADIUS_FRACTIONS])
    return CACHE_DIR / f"exact_{hashlib.md5(key.encode()).hexdigest()[:12]}.npz"


def _compute_exact(task: tuple[tuple[float, ...], str]) -> Path:
    values, mode = task
    T0, Tw, R, n = values
    result = solve_exact(load_case_table(mode), T0, Tw, R, n, **_options())
    path = _cache_path(values, mode)
    partial = path.with_suffix(".tmp.npz")
    np.savez(partial, **vars(result))
    partial.replace(path)  # прерванный расчёт не оставит битый кэш
    return path


def exact_results(design: Design, mode: str) -> list[TransferResult]:
    """Точные решения всех опытов. Кэш общий: опыты ДФЭ входят в ПФЭ."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(natural(row), mode) for row in design.rows]
    missing = [t for t in tasks if not _cache_path(*t).exists()]
    if missing:
        print(f"Точный метод: {len(missing)} опытов…", flush=True)
        with ProcessPoolExecutor(max_workers=min(WORKERS, len(missing))) as pool:
            for done, _ in enumerate(pool.map(_compute_exact, missing), 1):
                print(f"  {done}/{len(missing)}", flush=True)
    results = []
    for task in tasks:
        with np.load(_cache_path(*task)) as data:
            results.append(TransferResult(**{k: data[k] for k in data.files}))
    return results


def approximate_results(design: Design, solver: str, mode: str) -> list[TransferResult]:
    table, solve = load_case_table(mode), SOLVERS[solver][1]
    return [solve(table, *natural(row), **_options()) for row in design.rows]


def errors_percent(exact: TransferResult, approx: TransferResult) -> NDArray:
    """Относительные ошибки [радиус, полоса, отсчёт] — те же, что на графиках ошибки."""
    return np.stack([_relative_error_percent(q, a)
                     for q, a in zip(exact.div_flux, approx.div_flux)])


# ------------------------------------------------------------------ Excel

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
RESPONSE_FILL = PatternFill("solid", fgColor="E2EFDA")


def _head(ws, row: int, first: int, titles: list[str]) -> None:
    for j, title in enumerate(titles, first):
        cell = ws.cell(row, j, title)
        cell.font = Font(name=FONT, bold=True, size=10)
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")


def _put(ws, row: int, column: int, value, fmt: str | None = None, color: str = "000000"):
    cell = ws.cell(row, column, value)
    cell.font = Font(name=FONT, size=10, color=color)
    if fmt:
        cell.number_format = fmt
    return cell


def _write_spectra(wb: Workbook, exact: list[TransferResult],
                   approx: list[TransferResult]) -> list[tuple[int, int]]:
    """Спектры всех опытов подряд; возвращает диапазон строк каждого опыта."""
    ws = wb.create_sheet("Спектры")
    titles = ["Опыт", "ν*", "τ полосы"]
    for f in RADIUS_FRACTIONS:
        titles += [f"q точн., r/R={f:g}", f"q ШШ, r/R={f:g}",
                   f"Δ = q ШШ − q точн., r/R={f:g}", f"ε, %, r/R={f:g}"]
    _head(ws, 1, 1, titles)
    ws.freeze_panes = "D2"
    blocks, row = [], 2
    for run, (e, a) in enumerate(zip(exact, approx), 1):
        start = row
        for band, nus in enumerate(e.nu_star):
            for j, nu in enumerate(nus):
                ws.cell(row, 1, run)
                ws.cell(row, 2, float(nu)).number_format = "0.00000"
                ws.cell(row, 3, float(e.tau_radial[band])).number_format = "0.00E+00"
                for i in range(len(RADIUS_FRACTIONS)):
                    c = 4 + 4 * i
                    q, s, d = f"{col(c)}{row}", f"{col(c + 1)}{row}", f"{col(c + 2)}{row}"
                    # Порог отбора: лист «Медианы», строка опыта, столбец радиуса.
                    limit = f"Медианы!${col(6 + i)}${run + 3}"
                    ws.cell(row, c, float(e.div_flux[i, band, j])).number_format = "0.000E+00"
                    ws.cell(row, c + 1, float(a.div_flux[i, band, j])).number_format = "0.000E+00"
                    ws.cell(row, c + 2, f"={s}-{q}").number_format = "0.000E+00"
                    ws.cell(row, c + 3, f'=IF(ABS({q})>{limit},100*ABS({d})/ABS({q}),"")'
                            ).number_format = "0.0000"
                row += 1
        blocks.append((start, row - 1))
    for j in range(1, 4 + 4 * len(RADIUS_FRACTIONS)):
        ws.column_dimensions[col(j)].width = 14
    ws.row_dimensions[1].height = 42
    return blocks


def _write_medians(ws, blocks: list[tuple[int, int]]) -> None:
    """Медианы по каждому графику и пороги отбора точек."""
    k = len(RADIUS_FRACTIONS)
    _put(ws, 1, 1, "Порог отбора точек (как на графиках ошибки):")
    _put(ws, 1, 6, RELATIVE_ERROR_FLOOR, "0.0E+00", "0000FF")
    _put(ws, 1, 7, "× max|q точн.| опыта на том же радиусе")
    _head(ws, 3, 1, ["Опыт"] + [f"max|q точн.|, r/R={f:g}" for f in RADIUS_FRACTIONS]
          + [f"порог |q|, r/R={f:g}" for f in RADIUS_FRACTIONS]
          + [f"учтено точек, r/R={f:g}" for f in RADIUS_FRACTIONS]
          + [f"медиана ε, %, r/R={f:g}" for f in RADIUS_FRACTIONS])
    for run, (a, b) in enumerate(blocks, 1):
        row = run + 3
        _put(ws, row, 1, run)
        for i in range(k):
            q = f"Спектры!${col(4 + 4 * i)}${a}:${col(4 + 4 * i)}${b}"
            eps = f"Спектры!${col(7 + 4 * i)}${a}:${col(7 + 4 * i)}${b}"
            _put(ws, row, 2 + i, f"=MAX(MAX({q}),-MIN({q}))", "0.000E+00")
            _put(ws, row, 2 + k + i, f"=$F$1*{col(2 + i)}{row}", "0.000E+00")
            _put(ws, row, 2 + 2 * k + i, f"=COUNT({eps})", "0")
            _put(ws, row, 2 + 3 * k + i, f"=MEDIAN({eps})", "0.0000")
    for j in range(1, 2 + 4 * k):
        ws.column_dimensions[col(j)].width = 13
    ws.row_dimensions[3].height = 42


def _write_plan(ws, design: Design, blocks: list[tuple[int, int]], label: str) -> tuple[int, int, int]:
    """Уровни факторов, матрица плана, отклик. Возвращает (первая, последняя строка, столбец y)."""
    _put(ws, 1, 1, f"{design.title}. Отклик — ошибка: {label} относительно точного метода").font = \
        Font(name=FONT, bold=True, size=12)
    _head(ws, 3, 1, ["Фактор", "нижний (−1)", "верхний (+1)", "центр (0)", "полуразмах"])
    for i, f in enumerate(FACTORS):
        row = 4 + i
        _put(ws, row, 1, f"{f.key}, {f.unit}" if f.unit else f.key)
        _put(ws, row, 2, f.low, "General", "0000FF")
        _put(ws, row, 3, f.high, "General", "0000FF")
        _put(ws, row, 4, f"=(B{row}+C{row})/2")
        _put(ws, row, 5, f"=(C{row}-B{row})/2")

    k = len(RADIUS_FRACTIONS)
    interactions = [e for e in design.effects if len(e) > 1]
    titles = ["Опыт", "x0"] + [f"x {f.key}" for f in FACTORS]
    titles += [f"x {_effect_name(e)}" for e in interactions]
    first_natural = len(titles) + 1
    titles += [f"{f.key}, {f.unit}" if f.unit else f.key for f in FACTORS]
    first_radius = len(titles) + 1
    titles += [f"медиана ε, %, r/R={f:g}" for f in RADIUS_FRACTIONS]
    y_col = len(titles) + 1
    titles += ["y: медиана ε по 4 графикам, %"]
    head = 10
    _head(ws, head, 1, titles)
    for run, coded in enumerate(design.rows, 1):
        row = head + run
        _put(ws, row, 1, run)
        _put(ws, row, 2, 1)
        for i, x in enumerate(coded):
            generated = design.key == "dfe" and i == 3
            _put(ws, row, 3 + i, f"=C{row}*D{row}*E{row}" if generated else x)
        for j, e in enumerate(interactions):
            _put(ws, row, 7 + j, "=" + "*".join(f"{col(3 + i)}{row}" for i in e))
        for i in range(4):
            _put(ws, row, first_natural + i, f"=$D${4 + i}+{col(3 + i)}{row}*$E${4 + i}", "General")
        a, b = blocks[run - 1]
        for i in range(k):
            _put(ws, row, first_radius + i, f"=Медианы!{col(2 + 3 * k + i)}{run + 3}", "0.0000")
        ranges = ",".join(f"Спектры!${col(7 + 4 * i)}${a}:${col(7 + 4 * i)}${b}" for i in range(k))
        cell = _put(ws, row, y_col, f"=MEDIAN({ranges})", "0.0000")
        cell.fill = RESPONSE_FILL
        cell.font = Font(name=FONT, size=10, bold=True)
    for j in range(1, y_col + 1):
        ws.column_dimensions[col(j)].width = 12
    ws.column_dimensions[col(y_col)].width = 18
    ws.row_dimensions[head].height = 42
    return head + 1, head + len(design.rows), y_col


def _write_regression(ws, design: Design, first: int, last: int, y_col: int) -> None:
    """Коэффициенты b = Σx·y/N, вклад в разброс и проверка моделей."""
    y = f"План!${col(y_col)}${first}:${col(y_col)}${last}"
    _head(ws, 1, 1, ["Эффект", "Смешан с", "b, % на единицу кода", "|b|", "Доля разброса, %"])
    interactions = [e for e in design.effects if len(e) > 1]

    def x_column(effect: tuple[int, ...]) -> str:
        if not effect:
            return col(2)
        return col(3 + effect[0]) if len(effect) == 1 else col(7 + interactions.index(effect))

    n_eff = len(design.effects)
    for j, (effect, alias) in enumerate(zip(design.effects, design.aliases)):
        row, c = 2 + j, x_column(effect)
        _put(ws, row, 1, _effect_name(effect))
        _put(ws, row, 2, alias or "—")
        _put(ws, row, 3, f"=SUMPRODUCT(План!${c}${first}:${c}${last},{y})/COUNT({y})", "+0.0000;-0.0000;0.0000")
        if effect:
            _put(ws, row, 4, f"=ABS(C{row})", "0.0000")
            _put(ws, row, 5, f"=IF(SUMSQ($C$3:$C${1 + n_eff})=0,0,100*C{row}^2/SUMSQ($C$3:$C${1 + n_eff}))", "0.0")

    top = n_eff + 4
    _put(ws, top, 1, "Проверка моделей по опытам").font = Font(name=FONT, bold=True, size=11)
    _head(ws, top + 1, 1, ["Опыт", "y", "ŷ: линейная", "y − ŷ линейная",
                           "ŷ: + парные", "y − ŷ с парными"])
    linear = [j for j, e in enumerate(design.effects) if len(e) <= 1]
    paired = [j for j, e in enumerate(design.effects) if len(e) <= 2]
    f0, l0 = top + 2, top + 1 + len(design.rows)

    def model(indices: list[int], plan_row: int) -> str:
        return "=" + "+".join(f"$C${2 + j}*План!{x_column(design.effects[j])}{plan_row}" for j in indices)

    for run in range(len(design.rows)):
        row, plan_row = f0 + run, first + run
        _put(ws, row, 1, run + 1)
        _put(ws, row, 2, f"=План!{col(y_col)}{plan_row}", "0.0000")
        _put(ws, row, 3, model(linear, plan_row), "0.0000")
        _put(ws, row, 4, f"=B{row}-C{row}", "0.0000")
        _put(ws, row, 5, model(paired, plan_row), "0.0000")
        _put(ws, row, 6, f"=B{row}-E{row}", "0.0000")
    _put(ws, l0 + 1, 1, "R²").font = Font(name=FONT, bold=True, size=10)
    for res, target in (("D", 3), ("F", 5)):
        _put(ws, l0 + 1, target, f"=1-SUMSQ({res}{f0}:{res}{l0})/DEVSQ(B{f0}:B{l0})", "0.0000")
    if design.key == "dfe":
        _put(ws, l0 + 2, 1, "Модель с парными насыщена: 8 коэффициентов на 8 опытов, "
                            "поэтому её R² = 1 по построению и о качестве не говорит.")
    for j, width in enumerate((18, 14, 18, 16, 16, 16), 1):
        ws.column_dimensions[col(j)].width = width
    ws.row_dimensions[1].height = 30
    ws.row_dimensions[top + 1].height = 30


def _write_notes(ws, design: Design, label: str, mode: str) -> None:
    extension = ("линейное продолжение последнего отрезка таблицы (12 000–13 000 К)"
                 if mode == "linear" else "k(T) = k(13 000 К)")
    notes = [
        f"{design.title}. Сравниваются точный метод и {label}.",
        "Уровни факторов заданы в постановке эксперимента, центр плана совпадает со значениями main.py.",
        f"Частоты: ν* = ν/10¹⁵ Гц от 0,02 до {NU_STAR_MAX:g}. Полоса 1,4–1,6 укорочена до 1,4–1,5.",
        "Радиусы наблюдения: r/R = " + "; ".join(f"{f:g}" for f in RADIUS_FRACTIONS) + ".",
        "Δ = q ШШ − q точн., Вт/(м³·Гц); ε = 100·|Δ|/|q точн.|, %.",
        "Отклик y — медиана ε по точкам всех четырёх радиусов вместе (9 отсчётов на полосу, "
        "все точки с равным весом, как на графиках).",
        "Точки с |q точн.| ≤ порога исключены, как на графиках ошибки (лист «Медианы»).",
        f"Допущение: таблица k(T) кончается на 13 000 К, а T0 доходит до 14 000 К. Выше 13 000 К — {extension}.",
        "Опыты — детерминированный расчёт без повторов, дисперсии воспроизводимости нет. "
        "Поэтому значимость по Стьюденту и адекватность по Фишеру не проверяются, "
        "эффекты сравниваются по величине b и доле разброса.",
        "Синий шрифт — исходные данные, чёрный — формулы.",
    ]
    if design.key == "dfe":
        notes.insert(1, "Генератор n = T0·Tw·R, определяющий контраст 1 = T0·Tw·R·n. Главные эффекты смешаны "
                        "с тройными взаимодействиями, парные — между собой.")
    for i, text in enumerate(notes, 1):
        cell = _put(ws, i, 1, text)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 110


def save_workbook(path: Path, design: Design, label: str, mode: str,
                  exact: list[TransferResult], approx: list[TransferResult]) -> None:
    wb = Workbook()
    plan = wb.active
    plan.title = "План"
    regression = wb.create_sheet("Регрессия")
    medians = wb.create_sheet("Медианы")
    blocks = _write_spectra(wb, exact, approx)
    _write_medians(medians, blocks)
    first, last, y_col = _write_plan(plan, design, blocks, label)
    _write_regression(regression, design, first, last, y_col)
    _write_notes(wb.create_sheet("Описание"), design, label, mode)
    try:
        wb.save(path)
    except PermissionError:
        raise SystemExit(f"Не удалось записать {path}: закройте файл в Excel и повторите запуск.")


def run(design: Design) -> None:
    parser = argparse.ArgumentParser(description=design.title)
    parser.add_argument("--extrapolation", choices=("linear", "constant"), default="linear",
                        help="k(T) выше 13 000 К: продолжить по прямой или оставить постоянным")
    mode = parser.parse_args().extrapolation
    exact = exact_results(design, mode)
    for solver, (label, _) in SOLVERS.items():
        print(f"Расчёт: {label}…", flush=True)
        approx = approximate_results(design, solver, mode)
        path = OUTPUT_DIR / f"{design.key}_{solver}.xlsx"
        save_workbook(path, design, label, mode, exact, approx)
        for i, (row, e, a) in enumerate(zip(design.rows, exact, approx), 1):
            y = np.nanmedian(errors_percent(e, a))
            print(f"  {i:2d} {''.join('+' if x > 0 else '-' for x in row)}  y = {y:.4f} %")
        print(f"  {path}", flush=True)
