from pathlib import Path

import numpy as np

from task.models import VARIANTS


VARIANT = VARIANTS[12]
LAB = Path(__file__).resolve().parents[1]


def load_data():
    path = LAB / "task" / "data" / "variant_12.csv"
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    energy, signal, sigma = (data[name] for name in ("x", "y", "sigma"))
    if not energy.size == signal.size == sigma.size == VARIANT.n:
        raise ValueError("Ожидалось 64 измерения")
    if not np.all(np.isfinite([energy, signal, sigma])):
        raise ValueError("В данных есть неконечные значения")
    if np.any(sigma <= 0):
        raise ValueError("Погрешности должны быть положительными")
    if np.any((energy < VARIANT.x_min) | (energy > VARIANT.x_max)):
        raise ValueError("Энергия вне диапазона варианта")
    if np.any(np.diff(energy) <= 0):
        raise ValueError("Энергии должны строго возрастать")
    return energy, signal, sigma
