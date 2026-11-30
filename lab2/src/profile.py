import numpy as np

from task.models import model_values
from .least_squares import solve_linear


def profile_value(x, y, sigma, theta, variant, weighted):
    beta = solve_linear(x, y, sigma, theta, variant, weighted)
    residual = y - model_values(x, theta, beta, variant)
    if weighted:
        residual = residual / sigma
    return np.sum(residual**2)


def grid_search(x, y, sigma, variant, weighted):
    grid = np.linspace(variant.theta_min, variant.theta_max, 201)
    values = np.array([profile_value(x, y, sigma, theta, variant, weighted)
                       for theta in grid])
    index = np.argmin(values)
    beta = solve_linear(x, y, sigma, grid[index], variant, weighted)
    return grid, values, index, beta
