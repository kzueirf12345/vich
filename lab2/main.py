import numpy as np

from src.data import VARIANT, load_data
from src.least_squares import linear_system, solve_linear
from src.plots import measurements, save


def main():
    energy, signal, sigma = load_data()
    print(f"Число измерений: {energy.size}")
    print(f"E: {energy.min():g}–{energy.max():g} МэВ")
    print(f"σ: {sigma.min():.4f}–{sigma.max():.4f} канала")
    midpoint = (VARIANT.theta_min + VARIANT.theta_max) / 2
    print(f"\nПроверка при Es = {midpoint:g} МэВ")
    for weighted, name in [(False, "Обычный"), (True, "Взвешенный")]:
        args = energy, signal, sigma, midpoint, VARIANT, weighted
        beta = solve_linear(*args)
        matrix, target = linear_system(*args)
        print(f"{name}: b = {beta[0]:.6f}, g = {beta[1]:.6f}, "
              f"ранг = {np.linalg.matrix_rank(matrix)}, "
              f"норма остатка = {np.linalg.norm(target - matrix @ beta):.6f}")
    fig, ax = measurements(energy, signal, sigma)
    ax.legend()
    save(fig, "calibration.pdf")


if __name__ == "__main__":
    main()
