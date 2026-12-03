"""Дробный факторный эксперимент 2⁴⁻¹ по T0, Tw, R и n = T0·Tw·R (8 опытов).

Результат: output/dfe_schuster.xlsx и output/dfe_modified.xlsx.
Запуск: python dfe.py
"""

from doe_common import fractional_design, run

if __name__ == "__main__":
    run(fractional_design())
