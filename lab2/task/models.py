#!/usr/bin/env python3
"""Публичное описание моделей и вариантов лабораторной работы 2.

Файл не содержит истинных значений оцениваемых параметров.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Variant:
    number: int
    branch: str
    x_min: float
    x_max: float
    n: int
    theta_min: float
    theta_max: float
    known: dict[str, float]
    x_label: str
    y_label: str
    theta_name: str
    theta_unit: str
    beta_names: tuple[str, ...]


def _variants() -> dict[int, Variant]:
    items = [
        Variant(1,"relaxation",0,6,64,.30,6,{},"t, с","T, °C","tau","с",("T_inf","B")),
        Variant(2,"relaxation",0,4,64,.20,4,{},"t, с","T, °C","tau","с",("T_inf","B")),
        Variant(3,"relaxation",0,10,128,.50,10,{},"t, с","T, °C","tau","с",("T_inf","B")),
        Variant(4,"relaxation",0,2,96,.10,2,{},"t, с","T, °C","tau","с",("T_inf","B")),
        Variant(5,"relaxation",0,12,80,.60,12,{},"t, с","T, °C","tau","с",("T_inf","B")),
        Variant(6,"spectral",480,520,160,486,514,{"Gamma":4.0},"nu, ТГц","I, отсчёты","nu0","ТГц",("b0","b1","A")),
        Variant(7,"spectral",630,670,160,636,664,{"Gamma":2.2},"nu, ТГц","I, отсчёты","nu0","ТГц",("b0","b1","A")),
        Variant(8,"spectral",390,430,160,396,424,{"Gamma":8.0},"nu, ТГц","I, отсчёты","nu0","ТГц",("b0","b1","A")),
        Variant(9,"spectral",700,760,128,708,752,{"Gamma":3.5},"nu, ТГц","I, отсчёты","nu0","ТГц",("b0","b1","A")),
        Variant(10,"spectral",280,340,160,288,332,{"Gamma":12.0},"nu, ТГц","I, отсчёты","nu0","ТГц",("b0","b1","A")),
        Variant(11,"detector",0,10,64,.5,35,{},"E, МэВ","S, каналы","Es","МэВ",("b","g")),
        Variant(12,"detector",0,6,64,.3,20,{},"E, МэВ","S, каналы","Es","МэВ",("b","g")),
        Variant(13,"detector",0,20,96,1,60,{},"E, МэВ","S, каналы","Es","МэВ",("b","g")),
        Variant(14,"detector",0,4,64,.2,12,{},"E, МэВ","S, каналы","Es","МэВ",("b","g")),
        Variant(15,"detector",0,15,80,.75,50,{},"E, МэВ","S, каналы","Es","МэВ",("b","g")),
        Variant(16,"oscillator",0,4,160,4,14,{"gamma":.55},"t, с","x, мм","omega","рад/с",("c","a","b")),
        Variant(17,"oscillator",0,2.5,160,10,26,{"gamma":1.30},"t, с","x, мм","omega","рад/с",("c","a","b")),
        Variant(18,"oscillator",0,8,192,2,9,{"gamma":.18},"t, с","x, мм","omega","рад/с",("c","a","b")),
        Variant(19,"oscillator",0,3,160,15,35,{"gamma":.80},"t, с","x, мм","omega","рад/с",("c","a","b")),
        Variant(20,"oscillator",0,10,192,.8,4.5,{"gamma":.08},"t, с","x, мм","omega","рад/с",("c","a","b")),
    ]
    return {v.number: v for v in items}


VARIANTS = _variants()


def design_matrix(x: np.ndarray, theta: float, variant: Variant) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if variant.branch == "relaxation":
        return np.column_stack((np.ones_like(x), np.exp(-x / theta)))
    if variant.branch == "spectral":
        gamma = variant.known["Gamma"]
        center = 0.5 * (variant.x_min + variant.x_max)
        half_width = 0.5 * (variant.x_max - variant.x_min)
        zeta = (x - center) / half_width
        lorentz = 1.0 / (1.0 + 4.0 * ((x - theta) / gamma) ** 2)
        return np.column_stack((np.ones_like(x), zeta, lorentz))
    if variant.branch == "detector":
        phi = x * theta / (theta + x)
        return np.column_stack((np.ones_like(x), phi))
    if variant.branch == "oscillator":
        gamma = variant.known["gamma"]
        envelope = np.exp(-gamma * x)
        return np.column_stack((np.ones_like(x), envelope*np.cos(theta*x), envelope*np.sin(theta*x)))
    raise ValueError(f"Неизвестная ветвь: {variant.branch}")


def model_values(x: np.ndarray, theta: float, beta: np.ndarray, variant: Variant) -> np.ndarray:
    return design_matrix(x, theta, variant) @ np.asarray(beta, dtype=float)
