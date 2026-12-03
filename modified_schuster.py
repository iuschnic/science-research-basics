"""Модифицированное двухпоточное приближение Шустера — Шварцшильда.

Отличия от базового варианта (schuster_schwarzschild.py):

* множитель оптического шага b: в уравнении переноса полупотоков
  оптический шаг ячейки равен Δτ = b·k·Δr вместо 2·k·Δr;
* вес замыкания w: касательный член f = (w·F⁺ + (1 − w)·F⁻)/r
  вместо f = F⁻/r (базовый вариант — w = 0).

В переменных S = F⁺ + F⁻ и N = F⁺ − F⁻ система принимает вид

    (1/r)·d(rN)/dr = k·(4πB − 2S),
    dS/dr          = −β·N,   β = b·k + (1 − 2w)/r,
    N(0) = 0,      S(R) = N(R)   (F⁻(R) = 0).

При w = 0, b = 2 это в точности базовый ШШ. Исключая N, получаем одно
уравнение второго порядка для S, которое решается методом прогонки на
радиальной сетке (консервативная разностная схема).
"""

import numpy as np
from numpy.typing import NDArray

from opacity_table import OpacityTable
from transfer_common import TransferResult, planck, prepare_case

# Значения выбраны калибровкой в experiment.py (см. EXPERIMENT.md).
# b = 3/2 даёт точный диффузионный предел в оптически толстой среде:
# N → −(2π/b)·dB/dr / k = −(4π/3k)·dB/dr.
DEFAULT_STEP_FACTOR = 1.5
DEFAULT_CLOSURE_WEIGHT = 0.125


def _tridiagonal_solve(lower: NDArray, diag: NDArray, upper: NDArray,
                       rhs: NDArray) -> NDArray:
    """Метод прогонки по первой оси. Остальные оси — независимые задачи."""
    size = diag.shape[0]
    alpha = np.empty_like(diag)
    beta = np.empty_like(rhs)
    alpha[0] = upper[0] / diag[0]
    beta[0] = rhs[0] / diag[0]
    for i in range(1, size):
        denominator = diag[i] - lower[i] * alpha[i - 1]
        alpha[i] = upper[i] / denominator
        beta[i] = (rhs[i] - lower[i] * beta[i - 1]) / denominator
    solution = np.empty_like(rhs)
    solution[-1] = beta[-1]
    for i in range(size - 2, -1, -1):
        solution[i] = beta[i] - alpha[i] * solution[i + 1]
    return solution


BAND_CHUNK = 16  # полос за один проход прогонки: ограничивает пиковую память


def solve_modified_schuster_schwarzschild(
    table: OpacityTable, T0: float, Tw: float, R: float, n: float, **options,
) -> TransferResult:
    """Двухпоточная задача с множителем шага b и весом замыкания w.

    Полосы независимы, поэтому решаем их порциями по BAND_CHUNK: при 8192
    ячейках вся таблица сразу заняла бы около гигабайта памяти.
    """
    parts = []
    for start in range(0, len(table.bands), BAND_CHUNK):
        chunk = OpacityTable(table.bands[start:start + BAND_CHUNK], table.temperatures_k,
                             table.coefficients_m_inv[:, start:start + BAND_CHUNK])
        parts.append(_solve_bands(chunk, T0, Tw, R, n, **options))
    return TransferResult(
        np.concatenate([p.nu_star for p in parts]),
        np.concatenate([p.tau_radial for p in parts]),
        parts[0].radii_m,
        *(np.concatenate([getattr(p, name) for p in parts], axis=1)
          for name in ("flux_plus", "flux_minus", "div_flux")),
    )


def _solve_bands(
    table: OpacityTable,
    T0: float,
    Tw: float,
    R: float,
    n: float,
    *,
    frequency_scale_hz: float = 1e15,
    radius_fractions: tuple[float, ...] = (0.0, 0.5, 0.9, 1.0),
    radial_steps: int = 4096,
    frequency_samples: int = 9,
    flow_cells: int = 8192,
    step_factor: float = DEFAULT_STEP_FACTOR,
    closure_weight: float = DEFAULT_CLOSURE_WEIGHT,
    surface_clustering: float = 1.5,
) -> TransferResult:
    """Решение для набора полос (см. solve_modified_schuster_schwarzschild)."""
    if flow_cells < 2:
        raise ValueError("Нужно хотя бы две радиальные ячейки.")
    if not step_factor > 0:
        raise ValueError("Множитель оптического шага b должен быть положительным.")
    if not 0 <= closure_weight <= 0.5:
        raise ValueError("Вес замыкания w задаётся в диапазоне [0, 0.5].")
    if not surface_clustering >= 1:
        raise ValueError("Показатель сгущения сетки должен быть ≥ 1.")
    radii, nu_star, tau_radial, temperature = prepare_case(
        table, T0, Tw, R, n, frequency_scale_hz, radius_fractions,
        radial_steps, frequency_samples,
    )
    frequency_hz = nu_star * frequency_scale_hz
    bands = range(len(table.bands))

    def k_at(r: NDArray) -> NDArray:
        t = temperature(r)
        return np.stack([table.interpolate(t, band) for band in bands], axis=-1)[..., None]

    def b_at(r: NDArray) -> NDArray:
        return planck(frequency_hz, temperature(r)[..., None, None])

    # Шаг сетки сгущается к поверхности: r = R(1 − (1 − ξ)^p), ξ равномерна.
    # У холодной границы в толстых полосах S меняется на длине ~1/k, и
    # равномерный шаг его не разрешает. При p = 1.5 последняя ячейка
    # примерно в √flow_cells раз уже средней, у оси шаг в 1.5 раза крупнее.
    xi = np.linspace(0.0, 1.0, flow_cells + 1)
    faces = R * (1 - (1 - xi) ** surface_clustering)
    faces[-1] = R
    centers = (faces[:-1] + faces[1:]) / 2
    k_cell = k_at(centers)                       # [ячейка, полоса, 1]
    b_cell = b_at(centers)                       # [ячейка, полоса, отсчёт]
    volume = ((faces[1:] ** 2 - faces[:-1] ** 2) / 2)[:, None, None]  # ∫ r dr

    # Проводимость внутренних граней: r·N = G·(S_i − S_{i+1}), G = r/(β Δ),
    # где Δ — расстояние между центрами соседних ячеек.
    inner = faces[1:-1]
    spacing = np.diff(centers)[:, None, None]
    beta_inner = step_factor * k_at(inner) + (1 - 2 * closure_weight) / inner[:, None, None]
    conductance = inner[:, None, None] / (np.maximum(beta_inner, 1e-12 / R) * spacing)
    conductance = np.broadcast_to(conductance, (flow_cells - 1, *b_cell.shape[1:]))

    # Внешняя граница: S_R = N_R и N_R = (S_last − S_R)/(β_R·δ), δ = R − r_last.
    beta_surface = step_factor * k_at(np.array(R)) + (1 - 2 * closure_weight) / R
    surface_gain = 1.0 / (1.0 + beta_surface * (R - centers[-1]))  # N_R = S_last·gain

    # Ищем отклонение D = S − 2πB. Тогда q = k(4πB − 2S) = −2kD вычисляется
    # без вычитания близких чисел в оптически толстых полосах.
    c = 2 * np.pi
    diag = np.broadcast_to(2 * k_cell * volume, b_cell.shape).copy()
    diag[:-1] += conductance
    diag[1:] += conductance
    diag[-1] += R * surface_gain
    lower = np.zeros_like(diag)
    upper = np.zeros_like(diag)
    lower[1:] = -conductance
    upper[:-1] = -conductance

    b_jump = b_cell[:-1] - b_cell[1:]            # B_i − B_{i+1}
    rhs = np.zeros_like(diag)
    rhs[:-1] -= c * conductance * b_jump
    rhs[1:] += c * conductance * b_jump
    rhs[-1] -= c * R * surface_gain * b_cell[-1]
    deviation = _tridiagonal_solve(lower, diag, upper, rhs)

    # Значения на гранях: N на внутренних гранях и на поверхности.
    s_cell = c * b_cell + deviation
    net_inner = conductance * (c * b_jump + deviation[:-1] - deviation[1:]) / inner[:, None, None]
    net_surface = s_cell[-1] * surface_gain
    b_surface = b_at(np.array(R))
    deviation_surface = net_surface - c * b_surface

    # Интерполяция в точки наблюдения: D — по центрам ячеек, N — по граням
    # (N(0)=0). При w < 1/2 член (1 − 2w)N/r даёт dS/dr ≠ 0 на оси, поэтому
    # значение на оси экстраполируем линейно по двум первым центрам.
    slope = (deviation[1] - deviation[0]) / (centers[1] - centers[0])
    deviation_axis = deviation[0] - slope * centers[0]
    d_nodes = np.concatenate((deviation_axis[None], deviation, deviation_surface[None]))
    d_radii = np.concatenate(([0.0], centers, [R]))
    n_nodes = np.concatenate((np.zeros_like(net_surface)[None], net_inner, net_surface[None]))

    def interpolate(x_nodes: NDArray, values: NDArray, x: NDArray) -> NDArray:
        flat = values.reshape(len(x_nodes), -1)
        out = np.stack([np.interp(x, x_nodes, column) for column in flat.T], axis=-1)
        return out.reshape(len(x), *values.shape[1:])

    deviation_local = interpolate(d_radii, d_nodes, radii)
    net_local = interpolate(faces, n_nodes, radii)
    sum_local = c * b_at(radii) + deviation_local
    div_flux = -2 * k_at(radii) * deviation_local
    flux_plus = (sum_local + net_local) / 2
    flux_minus = (sum_local - net_local) / 2
    return TransferResult(nu_star, tau_radial, radii, flux_plus, flux_minus, div_flux)
