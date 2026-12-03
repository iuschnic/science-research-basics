"""Полный факторный эксперимент 2⁴ по T0, Tw, R, n (16 опытов).

Результат: output/pfe_schuster.xlsx и output/pfe_modified.xlsx.
Запуск: python pfe.py
"""

from doe_common import full_design, run

if __name__ == "__main__":
    run(full_design())
