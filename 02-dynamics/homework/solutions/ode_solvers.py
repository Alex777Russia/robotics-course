"""Численные интеграторы ОДУ: Эйлер, полунеявный Эйлер, RK4. Задача 1.2."""
from typing import Callable, Dict, Any

from lib.phys.ode_solvers import (
    EulerMethod,
    ODESolverBase,
    SemiImplicitEulerMethod,
)

# Тип состояния: {'x': координаты, 'p': импульсы}
State = Dict[str, Any]


def _weighted_sum(base: State, increments, weights, dt: float) -> State:
    """
    Возвращает взвешенную сумму приращений состояния.

        result = base + dt * Σ(wᵢ * kᵢ)

    Args:
        base: Базовое состояние {'x': ..., 'p': ...}
        increments: Список словарей {'x_dot': ..., 'p_dot': ...}
        weights: Список весов для каждого приращения
        dt: Шаг по времени
    """
    x_acc = sum(w * k['x_dot'] for w, k in zip(weights, increments))
    p_acc = sum(w * k['p_dot'] for w, k in zip(weights, increments))
    return {
        'x': base['x'] + dt * x_acc,
        'p': base['p'] + dt * p_acc,
    }


def _shift(base: State, derivative: State, scale: float) -> State:
    """
    Сдвигает состояние вдоль производной на величину scale.

        result = base + scale * derivative
    """
    return {
        'x': base['x'] + scale * derivative['x_dot'],
        'p': base['p'] + scale * derivative['p_dot'],
    }


class RungeKutta4Stage:
    """
    Хранит одну стадию RK4: промежуточное состояние и его производную.

    Используется для разбиения метода на читаемые этапы.
    """

    def __init__(self, state: State, deriv: State):
        self.state = state
        self.deriv = deriv


class RK4Method(ODESolverBase):
    """
    Классический метод Рунге-Кутты 4-го порядка.

    Схема интегрирования для ẏ = f(y):

        s₁ = f(yₙ)
        s₂ = f(yₙ + ½Δt·s₁)
        s₃ = f(yₙ + ½Δt·s₂)
        s₄ = f(yₙ +  Δt·s₃)

        yₙ₊₁ = yₙ + (Δt/6)(s₁ + 2s₂ + 2s₃ + s₄)

    Порядок точности: O(Δt⁴) глобально, O(Δt⁵) локально.
    По сравнению с методом Эйлера существенно снижает энергетический дрейф.
    """

    # Коэффициенты весов финальной комбинации (правило Симпсона)
    _WEIGHTS = (1.0 / 6.0, 2.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0)

    def _build_stages(self, y0: State, dt: float, f: Callable) -> list:
        """
        Вычисляет четыре стадии RK4.

        Returns:
            Список из четырёх RungeKutta4Stage
        """
        # Стадия 1: производная в начальной точке
        d1 = f(y0)
        stage1 = RungeKutta4Stage(y0, d1)

        # Стадия 2: производная в середине, используя наклон из стадии 1
        y1 = _shift(y0, d1, dt / 2.0)
        d2 = f(y1)
        stage2 = RungeKutta4Stage(y1, d2)

        # Стадия 3: производная в середине, используя наклон из стадии 2
        y2 = _shift(y0, d2, dt / 2.0)
        d3 = f(y2)
        stage3 = RungeKutta4Stage(y2, d3)

        # Стадия 4: производная в конце, используя наклон из стадии 3
        y3 = _shift(y0, d3, dt)
        d4 = f(y3)
        stage4 = RungeKutta4Stage(y3, d4)

        return [stage1, stage2, stage3, stage4]

    def _combine_stages(self, y0: State, stages: list, dt: float) -> State:
        """
        Собирает финальный результат из четырёх стадий по формуле RK4.

            yₙ₊₁ = yₙ + (Δt/6)(s₁ + 2s₂ + 2s₃ + s₄)
        """
        derivs = [s.deriv for s in stages]
        return _weighted_sum(y0, derivs, self._WEIGHTS, dt)

    def ode(self, x_0: State, t_0: float, t_1: float, dx_dt_func: Callable) -> State:
        """
        Один шаг интегрирования RK4.

        Args:
            x_0: Начальное состояние {'x': координаты, 'p': импульсы}
            t_0: Начальное время
            t_1: Конечное время
            dx_dt_func: Функция производных f(state) → {'x_dot': ..., 'p_dot': ...}

        Returns:
            Новое состояние в момент t_1
        """
        dt = t_1 - t_0
        stages = self._build_stages(x_0, dt, dx_dt_func)
        return self._combine_stages(x_0, stages, dt)


__all__ = ["EulerMethod", "SemiImplicitEulerMethod", "ODESolverBase", "RK4Method"]
