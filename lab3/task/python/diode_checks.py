import numpy as np


def check_scalar_model(model):
    left, right = model.bracket
    voltage = (left + right) / 2
    h = 1e-6 * model.scalar_scale
    numerical = (model.scalar(voltage + h) - model.scalar(voltage - h)) / (2 * h)
    exact = model.scalar_derivative(voltage)
    error = abs(numerical - exact) / abs(exact)
    m1, M2 = model.derivative_bounds
    print(f"Границы отрезка: {left} и {right} В; невязки: "
          f"{model.scalar(left):.8g} и {model.scalar(right):.8g} А.")
    print(f"Границы производных: m₁ = {m1:.8g} А/В, M₂ = {M2:.8g} А/В².")
    print(f"При V = {voltage:g} В: производная {exact:.10g} А/В, "
          f"разностная {numerical:.10g} А/В, относительное расхождение {error:.3g}.")
    assert model.scalar(left) < 0 < model.scalar(right)
    assert error <= 1e-5


def check_jacobian(model, x):
    numerical = np.empty((2, 2))
    for j, h in enumerate(1e-6 * model.variable_scale):
        delta = np.zeros(2)
        delta[j] = h
        numerical[:, j] = (model.F(x + delta) - model.F(x - delta)) / (2 * h)
    exact = model.J(x)
    error = np.linalg.norm(numerical - exact) / np.linalg.norm(exact)
    print(f"Аналитическая матрица Якоби, А/В:\n{exact}")
    print(f"Разностная матрица Якоби, А/В:\n{numerical}")
    print(f"Относительное расхождение матриц: {error:.3g}.")
    assert error <= 1e-5


def check_currents(model, result, reference):
    p = model.p
    voltage = result.x
    error = np.max(abs(voltage - reference) / model.variable_scale)
    print(f"Контрольное решение системы: {reference[0]:.12f}, {reference[1]:.12f} В; "
          f"нормированная невязка {np.max(abs(model.scaled_F(reference))):.3g}.")
    print(f"Нормированное расхождение основного решения: {error:.3g}.")
    assert result.converged and model.admissible(voltage) and error <= 1e-7
    currents = model.physical(voltage)
    supply = (p["U_V"] - voltage) / [p["R1_Ohm"], p["R2_Ohm"]]
    diodes = np.array([currents["I1_A"], currents["I2_A"]])
    coupling = currents["Ic_A"]
    balance = diodes + np.array([coupling, -coupling]) - supply
    print(f"Токи от источника: {supply[0]:.12g}, {supply[1]:.12g} А.")
    print(f"Токи диодов: {diodes[0]:.12g}, {diodes[1]:.12g} А.")
    print(f"Ток от первого узла ко второму: {coupling:.12g} А.")
    print(f"Балансы токов узлов: {balance[0]:.3g}, {balance[1]:.3g} А.")
    assert np.max(abs(balance) / model.residual_scale) <= 1e-10
