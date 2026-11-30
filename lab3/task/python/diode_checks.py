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
