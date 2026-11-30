import numpy as np


def metrics(residual, sigma):
    rmse = np.sqrt(np.mean(residual**2))
    wrmse = np.sqrt(np.mean((residual / sigma)**2))
    return rmse, wrmse


def orthogonality(matrix, residual, target, beta):
    error = np.linalg.norm(matrix.T @ residual)
    norm = np.linalg.norm(matrix, ord=2)
    scale = norm * (norm * np.linalg.norm(beta) + np.linalg.norm(target))
    return error, error / scale
