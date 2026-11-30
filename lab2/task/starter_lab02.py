#!/usr/bin/env python3
"""Стартовый шаблон лабораторной работы 2.

Запуск:
    python starter_lab02.py 7
где 7 — номер варианта.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models import VARIANTS, design_matrix, model_values  # noqa: E402


def load_data(number: int):
    path = Path(__file__).resolve().parent / "data" / f"variant_{number:02d}.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    x = np.asarray(data["x"], dtype=float)
    y = np.asarray(data["y"], dtype=float)
    sigma = np.asarray(data["sigma"], dtype=float)
    if not (x.size == y.size == sigma.size):
        raise ValueError("Размеры массивов не совпадают")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("В данных есть нечисловые значения")
    if not np.all(np.isfinite(sigma)) or not np.all(sigma > 0.0):
        raise ValueError("Требуется sigma_i > 0")
    return x, y, sigma


def solve_linear(x, y, sigma, theta, variant, weighted: bool):
    """Решение линейной подзадачи МНК при фиксированном theta."""
    A = design_matrix(x, theta, variant)
    # TODO: сформировать B и d для обычного или взвешенного МНК.
    # TODO: решить B beta ≈ d функцией np.linalg.lstsq.
    # TODO: проверить полный столбцовый ранг.
    raise NotImplementedError


def profile_value(x, y, sigma, theta, variant, weighted: bool) -> float:
    """Профильный функционал после исключения линейных параметров."""
    # TODO: найти beta(theta), построить остаток и вернуть сумму квадратов.
    raise NotImplementedError


def grid_search(x, y, sigma, variant, weighted: bool, grid_size: int = 201):
    """Поиск минимума профильного функционала на одномерной сетке."""
    theta_grid = np.linspace(variant.theta_min, variant.theta_max, grid_size)
    # TODO: вычислить массив phi_grid и индекс минимума.
    raise NotImplementedError


def metrics(x, y, sigma, theta, beta, variant):
    y_fit = model_values(x, theta, beta, variant)
    r = y - y_fit
    rmse = np.sqrt(np.mean(r**2))
    wrmse = np.sqrt(np.mean((r / sigma) ** 2))
    return y_fit, r, float(rmse), float(wrmse)


def main(number: int):
    variant = VARIANTS[number]
    x, y, sigma = load_data(number)

    # TODO: выполнить grid_search для ordinary и weighted.
    # TODO: найти соответствующие beta.
    # TODO: вычислить метрики.
    # TODO: проверить ортогональность взвешенного остатка:
    #       ||A_w^T r_w||_2.
    # TODO: построить три рисунка:
    #       1) данные и две найденные модели;
    #       2) два профильных функционала (масштабы по оси Y могут различаться);
    #       3) стандартизованные остатки взвешенного решения.

    print(f"Вариант {number}: {variant.branch}")
    print(f"Интервал поиска {variant.theta_name}: "
          f"[{variant.theta_min}, {variant.theta_max}] {variant.theta_unit}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Укажите номер варианта: python starter_lab02.py 7")
    num = int(sys.argv[1])
    if num not in VARIANTS:
        raise SystemExit("Номер варианта должен быть от 1 до 20")
    main(num)
